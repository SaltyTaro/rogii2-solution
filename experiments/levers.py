"""Where does a b12 eval lose score? Oracle counterfactuals on the metric's own windows (run on the VM).

  python experiments/levers.py NAME [--batch b12]

Per window (zone-clipped, 1,600 rows, as the metric): Hungarian pairs with their precision / recall, missed, spurious.
Counterfactual well scores (mean over windows, then over wells, as the metric):
  actual        the real score (sanity check against eval_b12)
  F=1           every counted pair has F = 1 (perfect geometry, same pairs)
  no_spur       spurious = 0
  no_miss       every missed GT curve becomes a pair at the window's mean pair F (or 0.9 if the window has no pair)
  no_spur+F=1, all  (all = no spurious, no missed, F = 1 -> 1.0)
Where the F of pairs is lost: a pred point farther than TAU from its paired GT curve is
  lateral  GT has points within 2 rows of it (offset / wrong branch / horizontal jump)
  gap      GT has no point in that row but has points above and below (a null gap of the GT curve, bridged by us)
  beyond   beyond the GT curve's ends in this window (we run longer)
and a GT point farther than TAU from its paired pred curve likewise (gap = a hole in our piece, beyond = we stop early).
Breakdowns by scan mode, windows per well and curves per well. Writes $ROGII_DATA/eval/<name>/levers.csv (per well).
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

DATA = os.environ.get("ROGII_DATA", "/data/rogii")
sys.path.insert(0, DATA)
import metric as M  # noqa: E402

JOB = {}
KINDS = ("lateral", "gap", "beyond")


def parse(cell):
    out = []
    for c in json.loads(cell) if isinstance(cell, str) else []:
        parts, cur = [], []
        for p in c + [None]:
            if p is None:
                if len(cur) > 1:
                    parts.append(np.asarray(cur, float))
                cur = []
            else:
                cur.append(p)
        if parts:
            out.append(parts)
    return out


def classify(a, b, far):
    """Points a[far] (not within TAU of curve b): lateral / gap / beyond, by b's rows."""
    out = dict.fromkeys(KINDS, 0)
    if not far.any():
        return out
    ys = np.sort(b.pts[:, 1])
    y = a.pts[far, 1]
    k = np.searchsorted(ys, y)
    lo = ys[np.clip(k - 1, 0, len(ys) - 1)]
    hi = ys[np.clip(k, 0, len(ys) - 1)]
    near_row = (np.abs(y - lo) <= 2) | (np.abs(y - hi) <= 2)
    inside = (y > ys[0]) & (y < ys[-1])
    out["lateral"] = int(near_row.sum())
    out["gap"] = int((~near_row & inside).sum())
    out["beyond"] = int((~near_row & ~inside).sum())
    return out


def window_stats(G, P):
    n_g, n_p = len(G), len(P)
    r = dict(n_g=n_g, n_p=n_p, pairs=0, sumF=0.0, sumP=0.0, sumR=0.0, gl=sum(len(g.pts) for g in G),
             best_any=0, pl_pair=0, gl_pair=0)
    for s in ("p_", "g_"):
        for k in KINDS:
            r[s + k] = 0
    if not P:
        r.update(missed=n_g, spurious=0)
        return r
    F = np.zeros((n_p, n_g))
    PR = np.zeros((n_p, n_g))
    RC = np.zeros((n_p, n_g))
    for i, p in enumerate(P):
        for j, g in enumerate(G):
            # bbox reject as the metric does
            if (p.bbox[2] < g.bbox[0] - M.TAU or p.bbox[0] > g.bbox[2] + M.TAU
                    or p.bbox[3] < g.bbox[1] - M.TAU or p.bbox[1] > g.bbox[3] + M.TAU):
                continue
            dp, _ = g.tree.query(p.pts, distance_upper_bound=M.TAU + 1e-9)
            pr = np.isfinite(dp).mean()
            if pr == 0:
                continue
            dg, _ = p.tree.query(g.pts, distance_upper_bound=M.TAU + 1e-9)
            rc = np.isfinite(dg).mean()
            f = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
            PR[i, j], RC[i, j] = pr, rc
            F[i, j] = f if f >= M.PAIR_F_MIN else 0.0
    rr, cc = linear_sum_assignment(-F)
    ok = F[rr, cc] >= M.PAIR_F_MIN
    r["best_any"] = int((F.max(axis=0) >= M.PAIR_F_MIN).sum())   # GT curves that SOME piece could pair
    for i, j in zip(rr[ok], cc[ok]):
        p, g = P[i], G[j]
        r["pairs"] += 1
        r["sumF"] += F[i, j]
        r["sumP"] += PR[i, j]
        r["sumR"] += RC[i, j]
        r["pl_pair"] += len(p.pts)
        r["gl_pair"] += len(g.pts)
        dp, _ = g.tree.query(p.pts, distance_upper_bound=M.TAU + 1e-9)
        for k, v in classify(p, g, ~np.isfinite(dp)).items():
            r["p_" + k] += v
        dg, _ = p.tree.query(g.pts, distance_upper_bound=M.TAU + 1e-9)
        for k, v in classify(g, p, ~np.isfinite(dg)).items():
            r["g_" + k] += v
    r["missed"] = n_g - r["pairs"]
    r["spurious"] = n_p - r["pairs"]
    return r


def well(i):
    wid, gt, pred, zone = JOB["rows"][i]
    zone = np.asarray(json.loads(zone), float).reshape(-1, 4)
    pg = parse(gt)
    G_all, P_all = M._Parts(pg), M._Parts(parse(pred))
    res = []
    for ya in np.arange(np.floor(zone[:, 1].min() / M.WINDOW) * M.WINDOW, zone[:, 3].max(), M.WINDOW):
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], ya)
        zc[:, 3] = np.minimum(zc[:, 3], ya + M.WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        G = G_all.window(zc)
        if not G:
            continue
        w = window_stats(G, P_all.window(zc) if P_all.curves else [])
        w["id"], w["ya"] = wid, int(ya)
        res.append(w)
    return res


def scores(w):
    """Per-window counterfactual scores (vectorised over the window table)."""
    P, Mi, Sp, sF = w.pairs, w.missed, w.spurious, w.sumF
    mF = np.where(P > 0, sF / np.maximum(P, 1), 0.9)
    den = lambda p, m, s: np.maximum(p + 0.5 * m + 0.5 * s, 1e-9)  # noqa: E731
    return pd.DataFrame({
        "actual": sF / den(P, Mi, Sp),
        "F=1": P / den(P, Mi, Sp),
        "no_spur": sF / den(P, Mi, 0),
        "no_miss": (sF + Mi * mF) / den(P + Mi, 0, Sp),
        "no_spur+F=1": P / den(P, Mi, 0),
        "no_miss+no_spur": (sF + Mi * mF) / den(P + Mi, 0, 0),
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--batch", default="b12")
    a = ap.parse_args()
    sol = pd.read_csv(f"{DATA}/train_curves_{a.batch}.csv", dtype={"id": str})
    sub = pd.read_csv(f"{DATA}/eval/{a.name}/submission.csv.zip", dtype={"id": str}).set_index("id").curves
    JOB["rows"] = [(w, g, sub.get(w, "[]"), z) for w, g, z in zip(sol.id, sol.curves, sol.zone)]
    with Pool(62) as pool:
        res = pool.map(well, range(len(JOB["rows"])), chunksize=1)
    w = pd.DataFrame([x for r in res for x in r])
    s = scores(w)
    w = pd.concat([w, s], axis=1)
    w.to_parquet(f"{DATA}/eval/{a.name}/levers_windows.parquet")
    per = w.groupby("id")[list(s.columns)].mean()
    cnt = w.groupby("id").agg(windows=("ya", "size"), pairs=("pairs", "mean"), missed=("missed", "mean"),
                              spurious=("spurious", "mean"), n_g=("n_g", "mean"), n_p=("n_p", "mean"),
                              sumF=("sumF", "sum"), sumP=("sumP", "sum"), sumR=("sumR", "sum"), npair=("pairs", "sum"))
    per = per.join(cnt)
    crops = pd.read_csv(f"{DATA}/kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")
    per["mode"] = crops["mode"].reindex(per.index).values
    ngt = sol.set_index("id").curves.map(lambda c: len(json.loads(c)))
    per["n_gt"] = ngt.reindex(per.index).values
    per.to_csv(f"{DATA}/eval/{a.name}/levers.csv")

    cols = list(s.columns)
    print(f"== {a.name}: {len(per)} wells, {len(w)} windows")
    print("well-mean scores:", per[cols].mean().round(4).to_dict())
    tm = {"RGB": 0.569, "1": 0.192, "P": 0.184, "RGBA": 0.051}
    g = per.groupby("mode")[cols].mean()
    print("test-mode weighted:", (g.mul(pd.Series(tm), axis=0).sum() / sum(tm[m] for m in g.index if m in tm)).round(4).to_dict())
    print("\nby mode:\n", pd.concat([per.groupby("mode").size().rename("wells"), g.round(3)], axis=1).to_string())
    per["wbin"] = pd.cut(per.windows, [0, 2, 5, 10, 30, 10000], labels=["1-2", "3-5", "6-10", "11-30", "31+"])
    print("\nby windows per well:\n", pd.concat([per.groupby("wbin", observed=True).size().rename("wells"),
                                                 per.groupby("wbin", observed=True)[cols + ["n_g"]].mean().round(3)], axis=1).to_string())
    per["gbin"] = pd.cut(per.n_gt, [0, 1, 2, 4, 8, 16, 1000], labels=["1", "2", "3-4", "5-8", "9-16", "17+"])
    print("\nby curves per well:\n", pd.concat([per.groupby("gbin", observed=True).size().rename("wells"),
                                                per.groupby("gbin", observed=True)[cols].mean().round(3)], axis=1).to_string())
    tot = w[["pairs", "sumF", "sumP", "sumR", "pl_pair", "gl_pair"] + [f"p_{k}" for k in KINDS] + [f"g_{k}" for k in KINDS]].sum()
    print(f"\npairs {int(tot.pairs)}: mean F {tot.sumF / tot.pairs:.4f}, precision {tot.sumP / tot.pairs:.4f}, recall {tot.sumR / tot.pairs:.4f}")
    print("pred points of pairs off their GT (share of all pred points of pairs):",
          {k: round(tot[f"p_{k}"] / tot.pl_pair, 4) for k in KINDS})
    print("GT points of pairs off their pred:", {k: round(tot[f"g_{k}"] / tot.gl_pair, 4) for k in KINDS})
    fp = w[w.pairs > 0]
    print("windows with a pair: mean pair F quantiles", (fp.sumF / fp.pairs).quantile([.1, .25, .5, .75]).round(3).to_dict())


if __name__ == "__main__":
    main()
