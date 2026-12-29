"""Measure the value of a per-well annotation roster on the frozen CNN candidate pool.

On the VM: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -u experiments/setmodels/policy.py
Results stay in $ROGII_DATA/eval/stage_policy. No test images, labels or submissions are used.
Four equal columns of the original scan are coarse track proxies. Every ranking sees candidates
outside the zone. The hidden zone is used for evaluation and counterfactual labels only.
"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
import rescore as R

M = R.M
DATA = Path(R.DATA)
ROOT = DATA / "eval/v4-pool4c-cnn"
OUT = DATA / "eval/stage_policy"
K = ["id", "curve", "ya"]
W = M.WINDOW
MIX = {"RGB": .569, "1": .192, "P": .184, "RGBA": .051}
J = {}


def matrices(buf):
    out = []
    i = 0
    while i < len(buf):
        ng, npred = map(int, buf[i:i + 2])
        i += 3
        out.append(buf[i:i + ng * npred].reshape(npred, ng))
        i += ng * npred
    return out


def full_matrices(gt, pred, zone):
    # The native API normally throws away its F matrices after it computes Hungarian matches.
    decode = M._decode_windows
    M._decode_windows = matrices
    try:
        out = M._native_well(gt, pred, zone, W)
        if out is None:
            out = M._native_windows(R.parse(gt), R.parse(pred), zone, W)
        assert out is not None, "native pool scoring failed"
        return out
    finally:
        M._decode_windows = decode


def portions(x):
    return np.clip(np.floor(4 * np.asarray(x)), 0, 3).astype(int)


def make_well(wid):
    gt, cell, z = J["rows"][wid]
    zone = np.asarray(json.loads(z), float)
    F = full_matrices(gt, cell, zone)
    well = J["windows"][wid]
    ys, ngs, nps = well.ya.to_numpy(), well.n_g.to_numpy(), well.n_p.to_numpy()
    assert len(F) == len(ys)
    gp = M._Parts(R.parse(gt))
    width = J["width"][wid]
    result = {}
    for ya, ng, npred, a in zip(ys, ngs, nps, F):
        assert a.shape == (npred, ng)
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], ya)
        zc[:, 3] = np.minimum(zc[:, 3], ya + W)
        zc = zc[zc[:, 3] > zc[:, 1]]
        g = gp.window(zc)
        assert len(g) == ng
        counts = np.bincount(portions([v.pts[:, 0].mean() / width for v in g]), minlength=4)
        result[int(ya)] = a, counts
    return wid, result


def residual_at_other_depths(df, groups):
    """Other windows' labelled mean(q - qhat), excluding this window and both neighbours.

    Average within source window first so a duplicated candidate cannot provide four depth votes.
    Zero residual is the prior. Four remote windows receive the same weight as the prior.
    """
    d = df.copy()
    d["res"] = d.q.clip(upper=1) - d.qh
    keys = ["id", *groups]
    w = d.groupby(keys + ["ya"]).res.mean().dropna()
    t = w.groupby(keys).agg(["sum", "count"])
    total = d[keys].join(t, on=keys)
    s = total["sum"].fillna(0).to_numpy(copy=True)
    n = total["count"].fillna(0).to_numpy(copy=True)
    for delta in [-W, 0, W]:
        idx = pd.MultiIndex.from_arrays([d[k] for k in keys] + [d.ya + delta], names=keys + ["ya"])
        parts = w.reindex(idx).to_numpy()
        s -= np.nan_to_num(parts)
        n -= np.isfinite(parts)
    assert n.min() >= 0
    return s / (4 + n)


def estimate_counts(df, truths, modes):
    """A deployable count estimate trained on other wells; no q-hat or q labels used as inputs."""
    cols = ["id", "ya", "track"]
    d = df.copy()
    d["highprob"] = (d.p_mean >= 180).astype(int)
    grouped = d.groupby(cols).agg(n=("curve", "size"), strength=("p_mean", "mean"),
                                  highprob=("highprob", "sum"), rows=("rows", "mean"),
                                  xpos=("x_rel", "mean"), spread=("x_std", "mean"),
                                  colored=("c_col", "mean"), lens=("curve_len", "mean"),
                                  hi=("p_mean", "max"), styles=("style", "nunique"))
    frame = grouped.reset_index()
    frame["mode"] = frame.id.map(modes).map({"RGB": 0, "1": 1, "P": 2, "RGBA": 3}).fillna(4)
    for c in ["n", "strength", "highprob", "colored", "rows"]:
        frame[c + "_welltrack"] = frame.groupby(["id", "track"])[c].transform("median")
    # Targets exist for scored windows, including occupied bins with zero annotated curves.
    # All candidate-derived features above also saw the unscored windows.
    frame = frame.join(truths.rename("target"), on=cols, how="inner")
    features = [c for c in frame if c not in ["id", "ya", "target"]]
    pred = np.zeros(len(frame))
    weights = 1 / frame.groupby("id").target.transform("size")
    for tr, va in GroupKFold(5).split(frame, groups=frame.id):
        model = HistGradientBoostingRegressor(max_iter=130, max_leaf_nodes=15, min_samples_leaf=30,
                                              l2_regularization=3, random_state=57)
        model.fit(frame.iloc[tr][features], frame.target.iloc[tr],
                  sample_weight=(weights.iloc[tr] / weights.iloc[tr].mean()))
        pred[va] = model.predict(frame.iloc[va][features])
    result = frame[cols].assign(pred=np.maximum(0, pred)).set_index(cols).pred
    return result.to_dict()


def ranking(q, curves, probs, limit):
    order = np.argsort(-q, kind="stable")
    keep = []
    chosen = set()
    for i in order:
        if q[i] < limit:
            break
        c = int(curves[i])
        if chosen.isdisjoint(probs.get(c, ())):
            keep.append(i)
            chosen.add(c)
    return np.array(keep, dtype=int)


def fsum(F, which):
    if not len(which):
        return 0.
    a = F[which]
    r, c = linear_sum_assignment(-a)
    return a[r, c].sum()


def prefix_bound(F, groups):
    """Best fixed-rank prefixes in each group. Upper relaxation lets groups reuse a GT.

    Dinkelbach finds the best ratio of the independent sums; the returned feasible score
    reassigns all selected prefixes jointly. Equal upper and feasible proves an exact optimum.
    """
    ng = F.shape[1]
    increments = [np.array([fsum(F, g[:k]) for k in range(len(g) + 1)]) for g in groups]
    ks = [np.arange(len(f)) for f in increments]
    s = 0.
    for _ in range(100):
        take = [int(np.argmax(2 * f - s * k)) for f, k in zip(increments, ks)]
        den = ng + sum(take)
        new = 2 * sum(f[t] for f, t in zip(increments, take)) / den
        if abs(new - s) < 1e-10:
            break
        s = new
    which = np.concatenate([g[:t] for g, t in zip(groups, take)]) if groups else []
    feasible = 2 * fsum(F, which) / den
    return feasible, min(1., new)


def audit(wid):
    data = J["features"][wid]
    labels = J["labels"].get(wid, {})
    dup = J["dup"].get(wid, {})
    bywindow = {int(y): f for y, f in data.groupby("ya")}
    output, qzero = [], {}
    for ya, (F, truecounts) in J["matrix"][wid].items():
        f = bywindow.get(ya)
        result = dict(id=wid, ya=ya)
        r = labels.get(ya)
        qcur = np.array([], int) if r is None else r.curve.to_numpy()
        assert F.shape[0] == len(qcur)
        ng = F.shape[1]
        if len(qcur):
            # qlab computes some sub-threshold pairs. The compiled metric censors *all* of them.
            q = np.where(r.q.to_numpy() >= .5, r.q.to_numpy(), 0.)
            assert np.allclose(F.max(axis=1), q, atol=.003), "pool row index disagrees with metric"
        if f is None:
            assert len(qcur) == 0
            output.append(result)
            continue
        curves = f.curve.to_numpy()
        local = {int(c): k for k, c in enumerate(qcur)}
        fm = np.array([local.get(int(c), -1) for c in curves])
        hidden = np.setdiff1d(np.arange(len(qcur)), fm[fm >= 0])
        # Pieces lacking 10 feature points are always kept by the pipeline.
        def val(idx):
            labs = fm[idx]
            i = np.concatenate((hidden, labs[labs >= 0]))
            return 2 * fsum(F, i) / (ng + len(i))
        qh = f.qh.to_numpy()
        track = f.track.to_numpy()
        probs = dup.get(ya, {})
        ordered = ranking(qh, curves, probs, -np.inf)
        base = ordered[qh[ordered] >= .55]
        if r is not None and len(base):
            rawq = f.curve.map(r.set_index("curve").q).to_numpy()
            bad = base[rawq[base] == 0.]
            if len(bad):
                qzero[ya] = [(int(curves[k]), qh[k]) for k in bad]
        result["base"] = val(base)
        result["true_window_count"] = val(ordered[:ng])
        parts = [ordered[track[ordered] == t] for t in range(4)]
        result["true_track_count"] = val(np.concatenate([p[:n] for p, n in zip(parts, truecounts)]))
        n0 = np.bincount(track[base], minlength=4)
        cp = J["count"]
        learned = np.array([cp.get((wid, ya, t), n0[t]) for t in range(4)])
        for key, n in [("learned_count", learned), ("learned_half", (learned + n0) / 2)]:
            take = np.maximum(0, np.rint(n).astype(int))
            result[key] = val(np.concatenate([p[:k] for p, k in zip(parts, take)]))
        # Prefix bounds include only scored members. Prefixes in this subsequence give exactly
        # the same available scored subsets as prefixes of the complete (test-visible) order.
        # Scored pieces lacking features would require an always-kept term in the bound.
        assert len(hidden) == 0
        a = fm[ordered]
        a = a[a >= 0]
        result["best_window_prefix"], _ = prefix_bound(F, [a])
        pp = [fm[p][fm[p] >= 0] for p in parts]
        result["track_prefix_feasible"], result["track_prefix_upper"] = prefix_bound(F, pp)
        styles = f["style"].to_numpy()
        combo = 10 * track + styles
        pc = [fm[ordered[combo[ordered] == c]] for c in np.unique(combo[ordered])]
        pc = [p[p >= 0] for p in pc]
        result["style_prefix_feasible"], result["style_prefix_upper"] = prefix_bound(F, pc)
        for key in ["distant_track_style", "distant_curve", "distant_both"]:
            chosen = ranking(np.asarray(f[key]), curves, probs, .55)
            result[key] = val(chosen)
        output.append(result)
    return output, qzero_geometry(wid, qzero)


def qzero_geometry(wid, items):
    """Distance audit for kept qlab.q==0 pieces. Unlike F, this directly measures nearby GT ink."""
    if not items:
        return []
    gt, cell, z = J["rows"][wid]
    zone = np.asarray(json.loads(z), float)
    g = M._Parts(R.parse(gt))
    c = R.parse(cell)
    ids = {i for rows in items.values() for i, _ in rows}
    pred = {i: M._Sampled(*R.dense(c[i])) for i in ids}
    out = []
    for ya, rows in items.items():
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], ya)
        zc[:, 3] = np.minimum(zc[:, 3], ya + W)
        zc = zc[zc[:, 3] > zc[:, 1]]
        curves = g.window(zc)
        tree = cKDTree(np.concatenate([a.pts for a in curves]))
        for i, qh in rows:
            pts = M._clip_window(pred[i], zc)
            assert len(pts) >= 50
            # Sample evenly along the metric's arc length for a bounded number of proximity queries.
            sample = pts[np.linspace(0, len(pts) - 1, min(256, len(pts))).astype(int)]
            near = np.isfinite(tree.query(sample, distance_upper_bound=M.TAU + 1e-9)[0]).mean()
            best = max(np.isfinite(a.tree.query(sample, distance_upper_bound=M.TAU + 1e-9)[0]).mean()
                       for a in curves)
            out.append((wid, ya, i, qh, near, best))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    a = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cn = ["id", "curve", "ya", "c_r", "c_g", "c_b", "c_col", "x_rel", "p_mean",
          "rows", "x_std", "curve_len"]
    df = pd.read_parquet(ROOT / "pieces_b12.parquet", columns=cn)
    df["qh"] = pd.read_parquet(ROOT / "selector_oof.parquet", columns=["q"]).q.to_numpy()
    ql = pd.read_parquet(ROOT / "qlab_b12.parquet", columns=K + ["q"]).sort_values(K)
    df = df.merge(ql, on=K, how="left", validate="one_to_one")
    hsv = cv2.cvtColor(df[["c_r", "c_g", "c_b"]].to_numpy(np.uint8).reshape(-1, 1, 3), cv2.COLOR_RGB2HSV)
    df["track"] = portions(df.x_rel)
    df["style"] = np.where(df.c_col >= .15, 1 + ((hsv[:, 0, 0].astype(int) + 11) % 180) // 23, 0)
    df["q"] = df.q.where((df.q >= .5) | df.q.isna(), 0)
    x = residual_at_other_depths(df, ["curve"])
    z = residual_at_other_depths(df, ["track", "style"])
    df["distant_curve"] = df.qh + x
    df["distant_track_style"] = df.qh + z
    df["distant_both"] = df.qh + x + .5 * z
    print("features ready", len(df), flush=True)
    windows = pd.read_parquet(ROOT.parent / "v4-pool4c/levers_windows.parquet",
                              columns=["id", "ya", "n_g", "n_p"]).sort_values(["id", "ya"])
    sol, sub = R.b12_inputs(ROOT.name)
    crop = pd.read_csv(DATA / "kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")
    J["width"] = crop.W.to_dict()
    J["windows"] = dict(iter(windows.groupby("id")))
    J["rows"] = {w: (g, sub[w], z) for w, g, z in zip(sol.id, sol.curves, sol.zone)}
    from pickle import dump, load
    cache = OUT / "pool_matrices.pkl"
    if cache.exists():
        with cache.open("rb") as stream:
            J["matrix"] = load(stream)
    else:
        with Pool(a.workers) as p:
            J["matrix"] = dict(p.imap_unordered(make_well, sol.id, chunksize=1))
        with cache.with_suffix(".tmp").open("wb") as stream:
            dump(J["matrix"], stream)
        cache.with_suffix(".tmp").replace(cache)
    print("scoring matrices ready", len(J["matrix"]), flush=True)
    truths = pd.Series({(w, ya, k): n for w, d in J["matrix"].items() for ya, (_, cnt) in d.items()
                        for k, n in enumerate(cnt)})
    truths.index.names = ["id", "ya", "track"]
    J["count"] = estimate_counts(df, truths, crop["mode"])
    J["features"] = dict(iter(df.groupby("id")))
    J["labels"] = {w: dict(iter(f.sort_values("curve").groupby("ya"))) for w, f in ql.groupby("id")}
    pairs = pd.read_parquet(ROOT / "dup_pairs.parquet", columns=["id", "ya", "i", "j", "p"])
    J["dup"] = {}
    for w, ya, i, j in pairs.loc[pairs.p >= .6, ["id", "ya", "i", "j"]].itertuples(index=False, name=None):
        J["dup"].setdefault(w, {}).setdefault(ya, {}).setdefault(i, set()).add(j)
    print("policy decisions ready", flush=True)
    rows, qzeros = [], []
    with Pool(a.workers) as p:
        for scores, qzero in p.imap_unordered(audit, sol.id, chunksize=1):
            rows.extend(scores)
            qzeros.extend(qzero)
    geometry = pd.DataFrame(qzeros, columns=K[:1] + ["ya", "curve", "qh", "near_any", "near_best"])
    geometry.to_parquet(OUT / "qzero.parquet", index=False)
    for desc, sample in [("all", geometry), ("qh>=.8", geometry[geometry.qh >= .8])]:
        print("kept q=0", desc, len(sample), "p(<=5% close to any GT)", (sample.near_any <= .05).mean(),
              "p(>=80% close to one GT)", (sample.near_best >= .8).mean())
    results = pd.DataFrame(rows).fillna(0)
    results.to_parquet(OUT / "windows.parquet", index=False)
    per = results.drop(columns="ya").groupby("id").mean()
    assert len(per) == len(sol) and len(results) == len(windows)
    per["mode"] = crop["mode"].reindex(per.index)
    per.to_parquet(OUT / "wells.parquet")
    g = per.groupby("mode").mean()
    print("well means and test-mode weights\n", pd.concat(
        [per.drop(columns="mode").mean().rename("b12"),
         (g.reindex(MIX).mul(pd.Series(MIX), axis=0).sum() / sum(MIX.values())).rename("weighted"), g.T], axis=1
    ).round(5).to_string())
    print("modes", per["mode"].value_counts().to_dict())
    native = json.loads((ROOT.parent / "v4-pool4c-cnn-sel/selector.json").read_text())["score"]
    print("frozen baseline vs serialized exact", per.base.mean(), native, flush=True)
    assert abs(per.base.mean() - native) < .002


if __name__ == "__main__":
    main()
