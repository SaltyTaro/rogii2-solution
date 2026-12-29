"""Selector stage 2: context features from the stage-1 scores, then the same NMS (run on the VM).

  python experiments/stage2.py cv NAME [--extra FILE.parquet ...] [--no-context] [--thr ...] [--dthr ...]
  python experiments/stage2.py apply NAME TESTNAME --thr T --dthr D [--extra-train F] [--extra-test F] --out OUT

Stage 1 is selector.py's q-hat (OOF, cached by `selector.py cv NAME` in selector_oof.parquet) and its pairwise
P(duplicate) (selector_dup_oof.parquet). Stage 2 adds, for every piece (curve x window):
  curve    the same curve's q-hat in the windows above and below (+-1, +-2), and over all its windows (mean, max, min,
           std, share >= 0.55, length-weighted mean, this piece's rank)
  window   the window's q-hat sum, count >= 0.55, this piece's rank and gap to the window's best
  overlap  pieces covering >= half of it: count, best and summed q-hat; the strongest duplicate (P(dup) of a piece
           with a higher q-hat) and its q-hat
  well     mean q-hat of the well
and any --extra per-piece features (id, curve, ya, ...; e.g. the strip CNN's OOF score). Target q, GBM regressor,
OOF grouped by well (same folds as stage 1). Ranking / threshold by the stage-2 q-hat; NMS on stage 1's P(dup).
"""
import argparse
import os
import pickle
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import selector as S  # noqa: E402

R = S.R
JOB = {}
HI = 0.55


def dup_pairs(df, pr, pdup_path, cache):
    """Ordered pairs (id, ya, i, j, p) with P(duplicate); cached."""
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    x = S.pair_frame(df, pr)
    p = pd.read_parquet(pdup_path).p.values
    assert len(p) == len(x), "stale P(dup) file"
    out = pd.DataFrame({"id": x.id.values, "ya": x.ya.values.astype(np.int64), "i": x.i.values.astype(np.int64),
                        "j": x.j.values.astype(np.int64), "p": p, "s": x.s.values})
    out.to_parquet(cache)
    return out


def context(df, qh, pr, dp):
    """Context features (frame aligned with df)."""
    d = df[["id", "curve", "ya", "n"]].copy()
    d["qh"] = qh
    gc = d.groupby(["id", "curve"]).qh
    f = pd.DataFrame(index=d.index)
    f["c_qmean"] = gc.transform("mean")
    f["c_qmax"] = gc.transform("max")
    f["c_qmin"] = gc.transform("min")
    f["c_qstd"] = gc.transform("std").fillna(0)
    f["c_nwin"] = gc.transform("size")
    f["c_hi"] = (d.qh >= HI).groupby([d.id, d.curve]).transform("mean")
    f["c_qw"] = (d.qh * d.n).groupby([d.id, d.curve]).transform("sum") / d.n.groupby([d.id, d.curve]).transform("sum")
    f["c_rank"] = gc.rank(ascending=False, pct=True)
    f["c_dev"] = d.qh - f.c_qmean
    key = d.set_index(["id", "curve", "ya"]).qh
    for k in (-2, -1, 1, 2):
        f[f"nb{k:+d}"] = key.reindex(pd.MultiIndex.from_arrays([d.id, d.curve, d.ya + k * S.W])).values
    f["nb_mean"] = f[["nb-1", "nb+1"]].mean(1)
    gw = d.groupby(["id", "ya"]).qh
    f["w_qsum"] = gw.transform("sum")
    f["w_nhi"] = (d.qh >= HI).groupby([d.id, d.ya]).transform("sum")
    f["w_rank"] = gw.rank(ascending=False)
    f["w_gap"] = gw.transform("max") - d.qh
    f["well_qmean"] = d.groupby("id").qh.transform("mean")
    # overlaps: pieces j covering >= half of i (pr: s = share of i near j)
    qj = d[["id", "curve", "ya", "qh"]].rename(columns={"curve": "j", "qh": "qh_j"})
    x = pr[pr.s >= 0.5].merge(qj, on=["id", "ya", "j"])
    a = x.groupby(["id", "ya", "i"]).agg(ov_n=("j", "size"), ov_qmax=("qh_j", "max"), ov_qsum=("qh_j", "sum"))
    idx = pd.MultiIndex.from_arrays([d.id, d.ya, d.curve])
    f = f.join(a.reindex(idx).set_axis(d.index))
    # strongest duplicate with a higher q-hat
    y = dp.merge(qj, on=["id", "ya", "j"]).merge(d[["id", "curve", "ya", "qh"]].rename(columns={"curve": "i"}),
                                                 on=["id", "ya", "i"])
    y = y[y.qh_j > y.qh]
    y = y.sort_values("p", ascending=False).drop_duplicates(["id", "ya", "i"])
    b = y.set_index(["id", "ya", "i"])[["p", "qh_j"]].rename(columns={"p": "sup_p", "qh_j": "sup_q"})
    f = f.join(b.reindex(idx).set_axis(d.index))
    f["sup_p"] = f.sup_p.fillna(0)
    n_sup = dp[dp.p >= 0.6].merge(qj, on=["id", "ya", "j"]).merge(
        d[["id", "curve", "ya", "qh"]].rename(columns={"curve": "i"}), on=["id", "ya", "i"])
    n_sup = n_sup[n_sup.qh_j > n_sup.qh].groupby(["id", "ya", "i"]).size()
    f["n_sup"] = n_sup.reindex(idx).fillna(0).values
    for c in ("ov_n", "ov_qsum"):
        f[c] = f[c].fillna(0)
    return f


def load(name, extras):
    sets, df, ql, pr, tag = S.load_sets([name])
    root = sets[0]["root"]
    sc = pd.read_parquet(f"{root}/selector_oof{tag}.parquet")
    df["qh"] = sc["q"].values
    dp = dup_pairs(df, pr, f"{root}/selector_dup_oof{tag}.parquet", f"{root}/dup_pairs.parquet")
    for e in extras:
        ex = pd.read_parquet(e)
        df = df.merge(ex, on=["id", "curve", "ya"], how="left")
    return sets, df, pr, dp, root


def dmap(dp):
    out = {}
    for wid, ya, i, j, v in zip(dp.id.values, dp.ya.values, dp.i.values, dp.j.values, dp.p.values):
        out.setdefault((wid, int(ya)), {}).setdefault(int(i), {})[int(j)] = float(v)
    return out


def _eval(args):
    key, thr, dthr = args
    df, t0 = JOB["df"], JOB["t0"]
    kp = S.nms(df, JOB["scores"][key], thr, dthr, JOB["pdup"])
    new = S.drop(t0["sub"], df[["id", "curve", "ya"]].assign(keep=kp))
    return args, S.score1(new, t0["sol"])


def cmd_cv(a):
    sets, df, pr, dp, root = load(a.name, a.extra)
    base_cols = [c for c in R.feats(df) if c not in ("q", "paired", "set", "qh") and c not in
                 sum([list(pd.read_parquet(e).columns) for e in a.extra], [])]
    extra_cols = [c for e in a.extra for c in pd.read_parquet(e).columns if c not in ("id", "curve", "ya")]
    T, lab = S.targets(df)
    y, reg = T["q"]
    feats = df[base_cols + extra_cols].copy()
    if not a.no_context:
        feats = pd.concat([feats, context(df, df.qh.values, pr, dp)], axis=1)
    cols = list(feats.columns)
    X = feats.assign(id=df.id.values)
    print(f"stage 2: {len(cols)} features ({len(base_cols)} base, {len(extra_cols)} extra, "
          f"{0 if a.no_context else len(cols) - len(base_cols) - len(extra_cols)} context)", flush=True)
    q2 = S.oof(X, cols, y, lab, reg)
    from sklearn.metrics import roc_auc_score
    good = (df.q.fillna(0).values >= 0.5).astype(int)
    print(f"OOF AUC vs good: stage1 {roc_auc_score(good[lab], df.qh.values[lab]):.4f}  "
          f"stage2 {roc_auc_score(good[lab], q2[lab]):.4f}", flush=True)
    tagx = a.tag or ("ctx" if not a.no_context else "noctx") + ("+" + "+".join(os.path.basename(e).split(".")[0] for e in a.extra) if a.extra else "")
    pd.DataFrame({"id": df.id, "curve": df.curve, "ya": df.ya, "q2": q2}).to_parquet(f"{root}/stage2_oof_{tagx}.parquet")
    JOB.update(df=df[["id", "curve", "ya"]], t0=sets[0], scores={"s1": df.qh.values, "s2": q2}, pdup=dmap(dp))
    grid = [(k, t, d) for k in ("s1", "s2") for t in a.thr for d in a.dthr]
    with Pool(min(48, len(grid))) as pool:
        res = pool.map(_eval, grid, chunksize=1)
    r = pd.DataFrame([dict(key=k, thr=t, dthr=d, score=s) for (k, t, d), s in res]).sort_values("score", ascending=False)
    print(r.to_string(index=False))
    r.to_csv(f"{root}/stage2_cv_{tagx}.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("cv")
    c.add_argument("name")
    c.add_argument("--extra", nargs="*", default=[])
    c.add_argument("--no-context", action="store_true")
    c.add_argument("--thr", type=float, nargs="*", default=[0.45, 0.5, 0.55, 0.6])
    c.add_argument("--dthr", type=float, nargs="*", default=[0.6, 0.7])
    c.add_argument("--tag")
    a = ap.parse_args()
    if a.cmd == "cv":
        cmd_cv(a)


if __name__ == "__main__":
    main()
