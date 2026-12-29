"""Spike-aware re-routing of finished curves (run on the VM): follow horizontal strokes instead of cutting across them.

  python experiments/refine.py NAME --map gt|DIR [--thr 160] [--wide 10] [--h 2] [--out NAME2] [--batch b12]
  python experiments/refine.py NAME --map DIR --split test --src SUBNAME --out SUBNAME2      (test submission)

The linker emits one point per row (the centre of the row's run), so a horizontal stroke (a spike, a step) becomes
a single point and the metric, which resamples by arc length, loses the whole stroke: on b12 33 % of annotated points
lie on near-horizontal stretches and 13 % (GT masks) to 18 % (model maps) of those are lost. Here every curve is
densified to one point per row; where the map's run under that point is at least `wide` px wide (after cutting it
at the midpoint to any other curve passing through the same run), the point is replaced by the run's two ends
(inset by h px), entered from the side nearer the previous point. Then RDP (0.8 px) as in link.py.
"""
import argparse
import glob
import json
import os
import sys
import zipfile
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from numba import njit

DATA = os.environ.get("ROGII_DATA", "/data/rogii")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DATA)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
from levers import parse  # noqa: E402
from link import rdp_mask, to_json_curves  # noqa: E402

TRAIN = f"{DATA}/kaggle_ds/train-zone"
A = None
ZIPS = {}


@njit(cache=True)
def refine_part(B, xs, ys, occ_ptr, occ_x, wide, h, y_off, same, snap, smin, smax):
    H, W = B.shape
    n = len(ys)
    ox = np.empty(2 * n, np.float64)
    oy = np.empty(2 * n, np.float64)
    m = 0
    prev = xs[0]
    for k in range(n):
        y = int(ys[k])
        xf = xs[k]
        x = int(np.rint(xf))
        if y < 0 or y >= H or x < 0 or x >= W:
            ox[m], oy[m] = xf, ys[k]
            m += 1
            prev = xf
            continue
        x0 = -1
        for d in range(4):
            if x - d >= 0 and B[y, x - d]:
                x0 = x - d
                break
            if x + d < W and B[y, x + d]:
                x0 = x + d
                break
        if x0 < 0:
            ox[m], oy[m] = xf, ys[k]
            m += 1
            prev = xf
            continue
        s = x0
        while s - 1 >= 0 and B[y, s - 1]:
            s -= 1
        e = x0
        while e + 1 < W and B[y, e + 1]:
            e += 1
        r = y + y_off
        if 0 <= r < len(occ_ptr) - 1:
            for j in range(occ_ptr[r], occ_ptr[r + 1]):
                xo = occ_x[j]
                if abs(xo - xf) <= same:
                    continue
                if xf < xo <= e:
                    e = min(e, int(np.floor(0.5 * (xf + xo))))
                elif s <= xo < xf:
                    s = max(s, int(np.ceil(0.5 * (xf + xo))))
        if e - s + 1 < wide:
            if snap and smin <= e - s + 1 < smax:   # a run of a stroke's width: the point moves to its centre
                xf = 0.5 * (s + e)
            ox[m], oy[m] = xf, ys[k]
            m += 1
            prev = xf
            continue
        a, b = s + h, e - h
        if abs(prev - a) <= abs(prev - b):
            ox[m], oy[m] = a, ys[k]
            ox[m + 1], oy[m + 1] = b, ys[k]
            prev = b
        else:
            ox[m], oy[m] = b, ys[k]
            ox[m + 1], oy[m + 1] = a, ys[k]
            prev = a
        m += 2
    return ox[:m], oy[:m]


def densify(part):
    """(n, 2) polyline, y increasing -> one point per integer row (x interpolated)."""
    x, y = part[:, 0].astype(float), part[:, 1].astype(float)
    if np.any(np.diff(y) <= 0):         # not y-monotone (should not happen for tracker output): keep as is
        o = np.argsort(y, kind="stable")
        x, y = x[o], y[o]
        y, idx = np.unique(y, return_index=True)
        x = x[idx]
    yy = np.arange(np.ceil(y[0]), np.floor(y[-1]) + 1)
    return np.interp(yy, y, x), yy


def load_map(wid):
    if A.map == "gt":
        return cv2.imread(f"{TRAIN}/train_masks_{A.batch}/{wid}.png", cv2.IMREAD_UNCHANGED) > 0
    for zp in ZIPS:
        z = ZIPS[zp] or zipfile.ZipFile(zp)
        ZIPS[zp] = z
        if f"{wid}.png" in z.NameToInfo:
            return cv2.imdecode(np.frombuffer(z.read(f"{wid}.png"), np.uint8), cv2.IMREAD_UNCHANGED) >= A.thr
    return None


def work(task):
    wid, cell, x0, y0, occ_cell = task
    curves = parse(cell)
    if not curves:
        return wid, cell
    B = load_map(wid)
    if B is None:
        return wid, cell
    B = np.ascontiguousarray(B, dtype=np.uint8)
    off = np.array([x0, y0])
    dens = [[densify(q - off) for q in c] for c in curves]
    occ = dens + ([[densify(q - off) for q in c] for c in parse(occ_cell)] if occ_cell else [])
    ally = np.concatenate([yy for c in occ for _, yy in c]).astype(np.int64)
    allx = np.concatenate([xx for c in occ for xx, _ in c])
    o = np.lexsort((allx, ally))
    ally, allx = ally[o], allx[o]
    y_off = -int(ally.min())
    occ_ptr = np.searchsorted(ally, np.arange(ally.min(), ally.max() + 2)).astype(np.int64)
    out = []
    for c in dens:
        parts = []
        for xx, yy in c:
            if len(yy) < 2:
                continue
            rx, ry = refine_part(B, xx, yy, occ_ptr, allx, A.wide, A.h, y_off, A.same, bool(A.snap), A.snapmin, A.snapmax)
            keep = rdp_mask(rx, ry, 0.8)
            parts.append(np.stack([np.rint(rx[keep]), ry[keep]], 1).astype(np.int64))
        if parts:
            out.append(parts)
    return wid, json.dumps(to_json_curves(out, int(x0), int(y0)), separators=(",", ":"))


def main():
    global A
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--map", required=True)
    p.add_argument("--thr", type=int, default=160)
    p.add_argument("--wide", type=int, default=10)
    p.add_argument("--h", type=float, default=2.0)
    p.add_argument("--batch", default="b12")
    p.add_argument("--split", default="")
    p.add_argument("--out")
    p.add_argument("--same", type=float, default=3.0, help="other curves within this many px are the same curve")
    p.add_argument("--snap", type=int, default=0, help="1: points on runs narrower than --wide move to the run's centre")
    p.add_argument("--snapmin", type=int, default=0, help="--snap only on runs at least this wide ...")
    p.add_argument("--snapmax", type=int, default=10 ** 9, help="... and narrower than this")
    p.add_argument("--occ", help="eval/subs NAME whose curves (e.g. the candidate pool) also cut the runs")
    A = p.parse_args()
    test = A.split == "test"
    src = f"{DATA}/{'subs' if test else 'eval'}/{A.name}/submission.csv.zip"
    sub = pd.read_csv(src, dtype={"id": str})
    if A.map != "gt":
        pat = f"{A.map}/probs_{'test' if test else A.batch}_*.zip"
        ZIPS.update({z: None for z in sorted(glob.glob(pat))})
        assert ZIPS, pat
    occ = {}
    if A.occ:
        occ = pd.read_csv(f"{DATA}/{'subs' if test else 'eval'}/{A.occ}/submission.csv.zip",
                          dtype={"id": str}).set_index("id").curves.to_dict()
    if test:
        tasks = [(w, c, 0, 0, occ.get(w)) for w, c in zip(sub.id, sub.curves)]
    else:
        crops = pd.read_csv(f"{TRAIN}/crops.csv", dtype={"id": str}).set_index("id")
        tasks = [(w, c, int(crops.loc[w, "x0"]), int(crops.loc[w, "y0"]), occ.get(w)) for w, c in zip(sub.id, sub.curves)]
    refine_part(np.zeros((3, 3), np.uint8), np.zeros(2), np.arange(2.0), np.zeros(4, np.int64), np.zeros(1), 10, 2.0, 0, 3.0, False, 0, 10 ** 9)
    with Pool(62) as pool:
        res = dict(pool.map(work, tasks, chunksize=1))
    new = pd.DataFrame({"id": sub.id, "curves": [res[w] for w in sub.id]})
    name = A.out or f"{A.name}-ref{A.wide}"
    out = f"{DATA}/{'subs' if test else 'eval'}/{name}"
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(f"{out}/submission.csv.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission.csv", new.to_csv(index=False))
    json.dump(vars(A) | {"source": src}, open(f"{out}/refine.json", "w"), indent=1)
    if test:
        print(f"{name}: written {out}")
        return
    import metric
    sol = pd.read_csv(f"{DATA}/train_curves_{A.batch}.csv", dtype={"id": str})
    sol["Usage"] = "Public"
    crops = pd.read_csv(f"{TRAIN}/crops.csv", dtype={"id": str}).set_index("id")
    before = metric.score_per_well(sol, sub, "id")
    after = metric.score_per_well(sol, new, "id")
    d = pd.DataFrame({"before": before, "after": after}).dropna()
    d["mode"] = crops["mode"].reindex(d.index).values
    tm = {"RGB": 0.569, "1": 0.192, "P": 0.184, "RGBA": 0.051}
    g = d.groupby("mode")[["before", "after"]].mean()
    tw = (g.mul(pd.Series(tm), axis=0).sum() / sum(tm[m] for m in g.index if m in tm))   # mode L: no test weight
    print(f"{name} (wide {A.wide}, h {A.h}, map {A.map}): b12 {d.before.mean():.4f} -> {d.after.mean():.4f}  "
          f"test-mode weighted {tw.before:.4f} -> {tw.after:.4f}  wells better/worse {(d.after > d.before + 1e-6).sum()}/"
          f"{(d.after < d.before - 1e-6).sum()}")
    print(g.round(4).T.to_string())


if __name__ == "__main__":
    main()
