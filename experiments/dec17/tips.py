"""Horizontal turning points. Count only the outermost point of a nearby group."""

import argparse
import json
import time

import numpy as np
from numba import njit
import pandas as pd

import bundle
import wells as w

JOB = {}


@njit(cache=True)
def peaks(pts, lim, radius=4.0, prominence=6.0):
    out = np.zeros(len(pts), np.int8)
    for a, b in zip(lim[:-1], lim[1:]):
        for i in range(a + 1, b - 1):
            x, y = pts[i]
            d = x - pts[i - 1, 0]
            if d == 0.0:
                continue
            sign = 1 if d > 0 else -1
            if (pts[i + 1, 0] - x) * sign > 0:
                continue
            if y % 1600 < 5.0 or y % 1600 > 1595.0:
                continue
            good = True
            for step in (-1, 1):
                drop = 0.0
                k = i + step
                while a <= k < b:
                    v = (x - pts[k, 0]) * sign
                    dy = abs(pts[k, 1] - y)
                    if dy > radius:
                        if v > 0 and dy <= 2 * radius:
                            drop = max(drop, v * radius / dy)
                        break
                    if v < -1e-5 or (v <= 0.0 and step == -1):
                        good = False
                        break
                    drop = max(drop, v)
                    k += step
                if drop < prominence:
                    good = False
                if not good:
                    break
            if good:
                out[i] = sign
    return out


def single(key):
    sol, pred = JOB["truth"], JOB["pred"][key]
    gt = w.metric._parse_curves(sol.at[key, "curves"], ValueError, "truth")
    zone = np.asarray(json.loads(sol.at[key, "zone"]), float)
    c = w.parse(pred)
    pts, sizes, sid = w.metric._flat(c)
    lim = np.r_[0, np.cumsum(sizes)]
    d = {"id": key, "base": w.measure(gt, c, zone)}
    turn = peaks(pts, lim)
    idx = np.flatnonzero(turn)
    n = len(idx)
    d["tips"] = n
    d["verts"] = len(pts)
    for amp in JOB["amps"]:
        dst = pts.copy()
        dst[idx, 0] += amp * turn[idx]
        y = bundle.split(dst, lim, sid, len(c))
        d[f"tip{amp}"] = w.measure(gt, y, zone) if n else d["base"]
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--save", required=True)
    p.add_argument("--amps", type=float, nargs="+", default=[-1.0, 1.0, 2.0, 3.0])
    p.add_argument("--jobs", type=int, default=24)
    a = p.parse_args()
    start = time.time()
    sol = w.truth()
    ids = w.roster(sol.index)
    ids = ids[~ids.reserved]
    pred = dict(w.read_zip(a.name))
    JOB.update(truth=sol, pred=pred, amps=a.amps)
    keys = sorted(ids.index, key=lambda k: -len(pred[k]))
    single(keys[-1])
    with w.fork().Pool(a.jobs) as pool:
        stats = pool.map(single, keys, chunksize=1)
    frame = ids.join(pd.DataFrame(stats).set_index("id"))
    print(frame.groupby("mode")[["tips", "verts"]].sum())
    w.report(frame, [f"tip{amp}" for amp in a.amps])
    frame.to_csv(a.save)
    print(f"Done in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
