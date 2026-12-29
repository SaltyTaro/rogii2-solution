"""Score opportunities to add a trajectory to the frozen refined output on b12.

Run on the VM with OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python experiments/setmodels/residual.py.
Uses the native metric F matrices. Training targets are marginal changes in the
Hungarian numerator, including reassignment. No validation GT is used as a feature.
"""
import argparse
import json
import os
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from domain import optimum
from policy import R, full_matrices

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import slotpack as SP  # noqa: E402


DATA = Path(os.environ.get("ROGII_DATA", "/data/rogii"))
EVAL = DATA / "eval"
POOL_NAME = os.environ.get("SETSEL_POOL", "v4-pool4c-cnn")     # pool + selector features
SEL_NAME = os.environ.get("SETSEL_SEL", "v4-pool4c-cnn-sel")    # its selector output on b12 (selector.py cv --write)
REF_NAME = os.environ.get("SETSEL_REF", "cnnsel-ref6")          # that output refined (refine.py): the incumbent
TAG = os.environ.get("SETSEL_TAG", "")                           # outputs in eval/stage_residual<TAG>, stage_withdraw<TAG>
THR = float(os.environ.get("SETSEL_THR", "0.55"))               # the selector's rule (selector.json: thr, ov with dup=1)
DTHR = float(os.environ.get("SETSEL_DTHR", "0.6"))
OUT = EVAL / f"stage_residual{TAG}"
POOL = EVAL / POOL_NAME
KEY = ["id", "ya", "curve"]
MIX = pd.Series({"RGB": .569, "1": .192, "P": .184, "RGBA": .051})
JOB = {}


def gbm_kw(seed):
    """The set-aware models' GBM settings (residual, withdraw, setsel_test); SETSEL_GBM="max_iter=400,..." overrides."""
    kw = dict(max_iter=160, max_leaf_nodes=23, learning_rate=.07, random_state=seed, early_stopping=False)
    for s in os.environ.get("SETSEL_GBM", "").split(","):
        if s:
            k, v = s.split("=")
            kw[k] = (int if k in ("max_iter", "max_leaf_nodes", "min_samples_leaf", "max_depth") else float)(v)
    return kw


def not_dropped(ids):
    """SEL_DROP (pipeline/selector.py dropped()): wells with broken labels stay out of the set-aware fits as well.
    Their pieces are still predicted and scored."""
    v = os.environ.get("SEL_DROP", "")
    d = set() if not v else set(open(v).read().split()) if os.path.exists(v) else set(v.split(","))
    return ~pd.Series(np.asarray(ids)).isin(d).to_numpy()


def numerator(f):
    rows, cols = linear_sum_assignment(f, maximize=True)
    return f[rows, cols].sum()


def clone_ceiling(f):
    # One optional copy per GT suffices: in the optimal assignment it may use the
    # best existing path for that GT independently of its use by other slots.
    if not len(f):
        return 0.
    return optimum(np.vstack((f, np.diag(f.max(axis=0)))), len(f))


def matrix_well(wid):
    gt, zone, active, pool = JOB["source"][wid]
    selected = full_matrices(gt, active, zone)
    raw = full_matrices(gt, pool, zone)
    starts = JOB["starts"][wid]
    assert len(selected) == len(raw) == len(starts)
    return wid, dict(zip(starts, zip(selected, raw)))


def inputs():
    sol = pd.read_csv(DATA / "train_curves_b12.csv", dtype={"id": str}).set_index("id")
    def curves(root):
        return pd.read_csv(root / "submission.csv.zip", dtype={"id": str}).set_index("id").curves
    selected, pool = curves(EVAL / REF_NAME), curves(POOL)
    # b12's scored windows (those with a GT curve in the zone): from the GT alone, so the same for every pool
    starts = pd.read_parquet(EVAL / "v4-pool4c/levers_windows.parquet", columns=["id", "ya"])
    JOB["starts"] = starts.sort_values("ya").groupby("id").ya.apply(list)
    JOB["source"] = {w: (r.curves, np.asarray(json.loads(r.zone), float), selected[w], pool[w])
                     for w, r in sol.iterrows()}


def make_targets():
    labels = pd.read_parquet(POOL / "qlab_b12.parquet").sort_values("curve")
    lookup = dict(iter(labels.groupby(["id", "ya"])))
    windows, targets = [], []
    for wid, well in JOB["matrices"].items():
        for ya, (fixed, raw) in well.items():
            ng, nfixed = fixed.shape[1], len(fixed)
            assert raw.shape[1] == ng
            den = nfixed + ng
            total = numerator(fixed)
            # Removing GT column j frees it for the proposed new path.
            prices = [total - numerator(np.delete(fixed, j, axis=1)) for j in range(ng)]
            delta = np.maximum(0, (raw - prices).max(axis=1))
            label = lookup.get((wid, ya))
            ids = np.array([], int) if label is None else label.curve.to_numpy()
            assert len(ids) == len(raw)
            if len(ids):
                assert np.allclose(raw.max(axis=1), np.where(label.q >= .5, label.q, 0), atol=.003)
            targets.extend(zip([wid] * len(ids), [ya] * len(ids), ids, delta))
            union = np.vstack((fixed, raw))
            baseline = 2 * total / den
            best_one = delta.max(initial=0)
            windows.append(dict(id=wid, ya=ya, ng=ng, nfixed=nfixed, base=baseline,
                                one=max(baseline, 2 * (total + best_one) / (den + 1)),
                                add=optimum(union, nfixed), choose=optimum(union, 0),
                                clones=clone_ceiling(fixed)))
    return pd.DataFrame(windows), pd.DataFrame(targets, columns=KEY + ["delta"])


def survivor_features(df):
    edges = pd.read_parquet(POOL / "dup_pairs.parquet")
    suppressed_by = {}
    for w, y, i, j in edges.loc[edges.p >= DTHR, ["id", "ya", "i", "j"]].itertuples(index=False, name=None):
        suppressed_by.setdefault((w, y), {}).setdefault(i, set()).add(j)
    keep = pd.Series(False, index=df.index)
    for k, group in df.sort_values("qh", ascending=False, kind="stable").groupby(["id", "ya"], sort=False):
        live = set()
        blocked = suppressed_by.get(k, {})
        for row, curve, q in group[["curve", "qh"]].itertuples():
            if q < THR:
                break
            if live.isdisjoint(blocked.get(curve, ())):
                keep.at[row] = True
                live.add(curve)
    df["kept"] = keep
    df["nkept"] = df.groupby(["id", "ya"]).kept.transform("sum")
    df["track_survival"] = df.groupby(["id", "curve"]).kept.transform("mean")
    ref = df.loc[keep, KEY + ["qh", "src"]].rename(columns={"curve": "j", "qh": "ref_q", "src": "ref_src"})
    rel = edges.merge(ref, on=["id", "ya", "j"])
    back = edges[["id", "ya", "i", "j", "s"]].rename(columns={"i": "j", "j": "i", "s": "back"})
    rel = rel.merge(back, on=["id", "ya", "i", "j"], how="left").rename(columns={"i": "curve"})
    rel["mutual"] = np.minimum(rel.s, rel.back.fillna(0))
    rel["wide_cover"] = rel.s >= .5
    rel["suppressor"] = rel.p >= .6
    summary = rel.groupby(KEY).agg(near_count=("s", "size"), max_cover=("s", "max"), max_back=("back", "max"),
                                   max_mutual=("mutual", "max"), max_dup=("p", "max"), sum_cover=("s", "sum"),
                                   n_cover=("wide_cover", "sum"), n_suppress=("suppressor", "sum"))
    nearest = rel.sort_values("s", ascending=False).drop_duplicates(KEY).set_index(KEY)
    summary = summary.join(nearest[["back", "p", "ref_q", "ref_src"]])
    return df.join(summary, on=KEY), suppressed_by


def additional_curves(group, blocked):
    chosen = []
    for cid, pred in group[["curve", "pred"]].itertuples(index=False, name=None):
        if pred < .4:
            break
        if set(chosen).isdisjoint(blocked.get(cid, ())):
            chosen.append(cid)
    return chosen


def learn(targets, windows):
    df = pd.read_parquet(POOL / "pieces_b12.parquet").reset_index(drop=True)
    df["qh"] = pd.read_parquet(POOL / "selector_oof.parquet").q.to_numpy()
    df, suppressed = survivor_features(df)
    # The original qhat/CNN/duplicate inputs are cached first-stage held-out predictions.
    df = df.merge(targets, on=KEY, how="left", validate="one_to_one")
    training = df.delta.notna() & ~df.kept & not_dropped(df.id)
    cols = [c for c in df if c not in {*KEY, "label", "delta", "kept", "q", "paired"}]
    weights = windows.assign(nwin=windows.groupby("id").ya.transform("size")).set_index(["id", "ya"]).nwin
    length_weight = df.join(weights, on=["id", "ya"]).nwin.fillna(1)
    df["pred"] = np.nan
    scores = []
    for tr, va in GroupKFold(5).split(df, groups=df.id):
        tr = tr[training.to_numpy()[tr]]
        va = va[~df.kept.to_numpy()[va]]
        model = HistGradientBoostingRegressor(**gbm_kw(11))
        wt = 1 / length_weight.to_numpy()[tr]
        model.fit(df.loc[tr, cols], df.delta.to_numpy()[tr], sample_weight=wt / wt.mean())
        df.loc[va, "pred"] = model.predict(df.loc[va, cols])
        scores.extend(va)
    assert len(scores) == int((~df.kept).sum())
    pred_groups = df[~df.kept].sort_values("pred", ascending=False).groupby(["id", "ya"])
    # Select across all windows first, including unscored ones. Scoring only clips the result.
    chosen = {key: additional_curves(group, suppressed.get(key, {})) for key, group in pred_groups}
    lab_groups = targets.groupby(["id", "ya"]).curve.apply(list)
    learned = []
    for w, y, ng, nfix in windows[["id", "ya", "ng", "nfixed"]].itertuples(index=False, name=None):
        pick = chosen.get((w, y), [])
        # Out-of-zone curves stay in the decision set and incur exactly zero score cost.
        fixed, raw = JOB["matrices"][w][y]
        ids = {c: i for i, c in enumerate(lab_groups.get((w, y), []))}
        row = {}
        for name, proposed in (("oof_one", pick[:1]), ("oof_multi", pick)):
            ix = [ids[c] for c in proposed if c in ids]
            total = numerator(np.vstack((fixed, raw[ix])))
            row[name] = 2 * total / (ng + nfix + len(ix))
            row[name + "_n"] = len(ix)
        learned.append(row)
    decisions = [(w, y, c) for (w, y), pick in chosen.items() for c in pick]
    return pd.DataFrame(learned), pd.DataFrame(decisions, columns=KEY)


def serialize_well(wid):
    fixed, raw, original_zone, gt = JOB["output"][wid]
    added = JOB["added"].get(wid)
    if added is None:
        cell = fixed
    else:
        pieces = R.parse(raw)
        extras = []
        for cid, group in added.groupby("curve"):
            parts = pieces[cid]
            start = int(min(p[:, 1].min() for p in parts) // R.W) * R.W
            stop = int(max(p[:, 1].max() for p in parts) // R.W) * R.W
            drop = set(range(start, stop + R.W, R.W)).difference(group.ya)
            extra = R.cut(parts, drop)
            if extra:
                extras.append(extra)
        if not SP.PACK:
            extras = extras[: max(0, R.M.MAX_CURVES - len(json.loads(fixed)))]
        cell = json.dumps(json.loads(fixed) + json.loads(R.to_cell(extras)), separators=(",", ":"))
        if SP.PACK:   # ROGII_PACK (default): no cap on additions, a cell over 300 curves is slot-packed instead
            cell = SP.fit_cell(cell)
    R.M._parse_curves(cell, R.M.ParticipantVisibleError, "OOF output")
    scores = R.M._native_well(gt, cell, R.M._parse_zone(original_zone), R.W)
    assert scores is not None
    return wid, cell, np.mean([s[0] for s in scores[0]])


def serialize(decisions, windows, workers):
    decisions.to_parquet(OUT / "oof_additions.parquet", index=False)
    fixed = pd.read_csv(EVAL / REF_NAME / "submission.csv.zip", dtype={"id": str}).set_index("id")
    raw = pd.read_csv(POOL / "submission.csv.zip", dtype={"id": str}).set_index("id")
    sol = pd.read_csv(DATA / "train_curves_b12.csv", dtype={"id": str}).set_index("id")
    JOB["output"] = {w: (fixed.curves[w], raw.curves[w], r.zone, r.curves) for w, r in sol.iterrows()}
    JOB["added"] = dict(iter(decisions.groupby("id")))
    with Pool(workers) as pool:
        result = list(pool.imap_unordered(serialize_well, sol.index))
    out = pd.DataFrame(result, columns=["id", "curves", "score"]).sort_values("id")
    out[["id", "curves"]].to_csv(OUT / "submission.csv.zip", index=False,
                                  compression={"method": "zip", "archive_name": "submission.csv"})
    score = out.set_index("id").score
    per = windows.groupby("id").base.mean().to_frame().join(score.rename("serialized"))
    crops = pd.read_csv(DATA / "kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")
    per["mode"] = crops["mode"]
    per.to_parquet(OUT / "serialized_wells.parquet")
    group = per.groupby("mode")[["base", "serialized"]].mean()
    mix = MIX / MIX.sum()
    print("serialized b12", per[["base", "serialized"]].mean().round(6).to_dict())
    print("serialized test mix", group.mul(mix, axis=0).sum().round(6).to_dict())
    print("serialized vs matrix max well difference", float((score - windows.groupby("id").oof_multi.mean()).abs().max()))


def report(w):
    crop = pd.read_csv(DATA / "kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")
    metrics = [c for c in w if c not in ("id", "ya", "ng", "nfixed") and not c.endswith("_n")]
    per = w.groupby("id")[metrics].mean()
    per["mode"] = crop["mode"]
    group = per.groupby("mode")[metrics].mean()
    mix = MIX.reindex(group.index).fillna(0)
    print("b12", per[metrics].mean().round(6).to_dict())
    print("test mix", group.mul(mix / mix.sum(), axis=0).sum().round(6).to_dict())
    print(group.round(5).to_string())
    print("paired interval for mode-weighted gains")
    rng = np.random.default_rng(61)
    boot = np.zeros((2000, len(metrics)))
    for mode, weight in (mix / mix.sum()).items():
        a = per.loc[per["mode"] == mode, metrics]
        changes = a.subtract(a.base, axis=0).to_numpy()
        boot += weight * changes[rng.integers(len(a), size=(len(boot), len(a)))].mean(axis=1)
    print(pd.DataFrame(np.quantile(boot, [.025, .975], axis=0), columns=metrics).round(5).to_string(index=False))
    assert len(per) == 415 and (REF_NAME != "cnnsel-ref6" or abs(per.base.mean() - .818348) < 2e-5)
    w.to_parquet(OUT / "windows.parquet", index=False)
    per.to_parquet(OUT / "wells.parquet")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--oracle-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    cache = OUT / "matrices.pkl"
    if cache.exists():
        with cache.open("rb") as f:
            JOB["matrices"] = pickle.load(f)
    else:
        inputs()
        with Pool(args.workers) as pool:
            JOB["matrices"] = dict(pool.imap_unordered(matrix_well, JOB["source"]))
        with cache.with_suffix(".tmp").open("wb") as f:
            pickle.dump(JOB["matrices"], f)
        cache.with_suffix(".tmp").replace(cache)
    windows, targets = make_targets()
    report(windows)
    if not args.oracle_only:
        learned, decisions = learn(targets, windows)
        windows = pd.concat((windows, learned), axis=1)
        report(windows)
        serialize(decisions, windows, args.workers)


if __name__ == "__main__":
    main()
