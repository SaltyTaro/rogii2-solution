"""Estimate a smoother x coordinate when several traces are close together.

Only the x coordinates of existing interior vertices can change. The profile is
computed before any edits, so the result is independent of the order of edits.
"""

import argparse
import json
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d

import wells as w


@njit(cache=True)
def raster(points, limits, owners, height, count):
    # x at each whole row. Reject horizontal and multi-valued stretches.
    x = np.full((count, height), np.nan, np.float32)
    for part in range(len(owners)):
        slot = owners[part]
        a, b = limits[part], limits[part + 1]
        for i in range(a, b - 1):
            x0, y0 = points[i]
            x1, y1 = points[i + 1]
            u, v = max(0, int(np.ceil(y0))), min(height, int(np.ceil(y1)))
            if v <= u:
                continue
            m = (x1 - x0) / (y1 - y0)
            for y in range(u, v):
                if np.isnan(x[slot, y]) and abs(m) <= 4:
                    x[slot, y] = x0 + m * (y - y0)
                else:
                    x[slot, y] = np.inf
    return x


@njit(cache=True)
def nearby(x):
    # Compare only active curves, as most slots are empty on most rows.
    n, height = x.shape
    out = np.zeros_like(x)
    active = np.empty(n, np.int32)
    val = np.empty(n, np.float32)
    for y in range(height):
        k = 0
        for s in range(n):
            z = x[s, y]
            if np.isfinite(z):
                active[k] = s
                val[k] = z
                k += 1
        for i in range(k):
            left = 0.0
            right = 0.0
            for j in range(k):
                d = val[j] - val[i]
                r = abs(d)
                if r >= 11 or r <= 0.5:
                    continue
                prob = min(1.0, (r - 0.5) / 4.0, (11.0 - r) / 4.0)
                if d < 0:
                    left = max(left, prob)
                else:
                    right = max(right, prob)
            out[active[i], y] = right - left
    return out


def info(curves):
    pts, sizes, sid = w.metric._flat(curves)
    lim = np.r_[0, np.cumsum(sizes)]
    height = int(np.ceil(pts[:, 1].max())) + 2
    x = raster(pts, lim, sid, height, len(curves))
    return pts, lim, sid, x


def split(pts, lim, sid, n):
    out = [[] for _ in range(n)]
    for a, b, i in zip(lim[:-1], lim[1:], sid):
        out[i].append(pts[a:b])
    return out


def offsets(pts, lim, sid, x):
    y = np.clip(np.rint(pts[:, 1]).astype(int), 0, x.shape[1] - 1)
    slot = np.repeat(sid, np.diff(lim))
    f = nearby(x)
    dx, dy = np.abs(np.diff(pts, axis=0)).T
    gentle = (dy > 0) & (dx <= 2 * dy)
    ok = np.r_[False, gentle] & np.r_[gentle, False]
    ok[lim[:-1]] = False
    ok[lim[1:] - 1] = False
    ok &= np.abs(x[slot, y] - pts[:, 0]) <= 2.0
    for start in range(0, len(x), 12):
        f[start : start + 12] = gaussian_filter1d(f[start : start + 12], 3, axis=1)
    return f[slot, y] * ok


def calibrated(pts, lim, sid, delta, amp, n):
    q = pts.copy()
    mask = delta != 0
    q[mask, 0] = np.round(q[mask, 0] + amp * delta[mask], 2)
    return split(q, lim, sid, n)


JOB = {}


def run_one(key):
    sol, cell, amps = JOB["truth"], JOB["pred"][key], JOB["amps"]
    gt = w.metric._parse_curves(sol.at[key, "curves"], ValueError, "truth")
    z = np.array(json.loads(sol.at[key, "zone"]))
    c = w.parse(cell)
    base = w.measure(gt, c, z)
    d = {"id": key, "base": base}
    if len(c) > 1:
        pts, lim, sid, x = info(c)
        delta = offsets(pts, lim, sid, x)
        d["edited"] = int((np.abs(delta) > 0.005).sum())
    else:
        d["edited"] = 0
    for amp in amps:
        d[f"x{amp}"] = (
            w.measure(gt, calibrated(pts, lim, sid, delta, amp, len(c)), z) if d["edited"] else base
        )
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--save", required=True)
    p.add_argument("--amps", type=float, nargs="+", default=[0.8, 1.6, 2.4])
    p.add_argument("--jobs", type=int, default=32)
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    sol = w.truth()
    roster = w.roster(sol.index)
    if not a.all:
        roster = roster[~roster.reserved]
    pred = dict(w.read_zip(a.name))
    JOB.update(truth=sol, pred=pred, amps=a.amps)
    keys = sorted(roster.index, key=lambda k: -len(pred[k]))
    run_one(keys[-1])
    with w.fork().Pool(a.jobs) as pool:
        stats = pool.map(run_one, keys, chunksize=1)
    import pandas as pd

    df = roster.join(pd.DataFrame(stats).set_index("id"))
    w.report(df, [f"x{amp}" for amp in a.amps])
    df.to_csv(a.save)


if __name__ == "__main__":
    main()
