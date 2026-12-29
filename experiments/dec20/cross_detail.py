"""Match a proposed scale change to the pen entering and leaving each division."""

import argparse
from pathlib import Path
import time

import numpy as np
from numba import njit
import pandas as pd

import archive
import strips as st
import wells as w
import zonecut

JOB = {}
LIM = tuple(
    "dist along above below prior after trend tilt points at outside near past".split()
)
BOTH = tuple(
    "length span turn outer approach wleft wright width center spread depth coverage partial movement amplitude travel inside cold strength on strong lineink crook probability lineavg".split()
)


@njit(cache=True)
def around(p, edge, depth, sign):
    f = np.zeros(len(LIM))
    f[:6] = 200.0
    f[1] = 1000.0
    a = np.searchsorted(p[:, 1], depth - 50.0, side="left")
    b = np.searchsorted(p[:, 1], depth + 50.0, side="right")
    for j in range(a, b):
        dx = (p[j, 0] - edge) * sign
        dy = p[j, 1] - depth
        q = np.hypot(dx, dy)
        f[0] = min(f[0], q)
        if abs(dy) < 6.0:
            f[1] = min(f[1], abs(dx))
        if abs(dy) < 4.0 and abs(dx) < 11.0:
            f[9] += 1.0
        if abs(dx) < 18.0:
            f[8] += 1
            if dx < 0.0:
                f[10] += 1.0
            if abs(dy) < 16.0:
                f[11] += 1.0
        if dx < -4.0:
            f[12] += 1.0
        if dy < 0:
            f[2] = min(f[2], q)
            if dy < -5.0:
                f[4] = min(f[4], q)
        else:
            f[3] = min(f[3], q)
            if dy > 5.0:
                f[5] = min(f[5], q)
    f[6] = f[2] - f[3]
    f[7] = f[4] - f[5]
    return f


@njit(cache=True)
def stats(p, rows, pm, cc):
    n = len(rows)
    output = np.zeros((n, len(BOTH) + 2 * len(LIM)), np.float32)
    use = np.zeros(n, np.bool_)
    for j in range(n):
        left_x, r, yl, yr, ya = rows[j]
        width = r - left_x
        if width < 85.0 or yl < ya + 1.0 or yr < ya + 1.0 or max(yl, yr) > ya + 1598.0:
            continue
        q = p[np.searchsorted(p[:, 1], ya) : np.searchsorted(p[:, 1], ya + 1600)]
        if len(q) < 100:
            continue
        f = output[j]
        a = around(q, left_x, yl, 1)
        b = around(q, r, yr, -1)
        distance = min(a[0], b[0])
        if distance > 32.0:
            continue
        avg = (yl + yr) * 0.5
        above = np.searchsorted(q[:, 1], avg - 22.0)
        below = np.searchsorted(q[:, 1], avg + 22.0)
        lo = 0
        hi = 0
        for h in range(above, below):
            if q[h, 0] < left_x - 8:
                lo += 1
            if q[h, 0] > r + 8:
                hi += 1
        f[0] = len(q)
        f[1] = q[-1, 1] - q[0, 1]
        for h in range(above + 1, below):
            f[2] += abs(q[h, 0] - q[h - 1, 0])
        f[3] = min(1.0, (lo + hi) / max(1, below - above))
        f[4] = min(a[1], b[1])
        f[5] = left_x - np.min(q[:, 0])
        f[6] = np.max(q[:, 0]) - r
        f[7] = width
        f[8] = (np.mean(q[:, 0]) - left_x) / width
        f[9] = np.std(q[:, 0]) / width
        f[10] = min(avg - ya, ya + 1600 - avg)
        at = 0
        size = int(width)
        occupied = np.zeros(size, np.int32)
        for h in range(max(0, above), min(below, len(q))):
            u, v = q[h, 0] - left_x, q[h, 1] - yl
            if -3.0 <= u <= width + 3.0:
                diff = abs(v - u / width * (yr - yl))
                if diff < 4.0:
                    for x in range(max(0, int(u - 3)), min(size, int(u + 4))):
                        occupied[x] = 2
                elif diff < 10.0 and u > 0 and int(u) < size:
                    occupied[int(u)] = max(occupied[int(u)], 1)
            if 12.0 < u < width - 12.0 and abs(q[h, 1] - avg) < 5:
                at += 1
        f[11] = (occupied == 2).mean()
        f[12] = (occupied > 0).mean()
        f[13] = at
        if f[11] > 0.56:
            continue
        f[14] = (np.max(q[:, 0]) - np.min(q[:, 0])) / width
        f[15] = min(avg - q[0, 1], q[-1, 1] - avg)
        f[16] = np.mean((q[:, 0] >= left_x - 20) & (q[:, 0] <= r + 20))
        if f[16] < 0.77:
            continue
        mass = 0
        for m in range(4, size - 3, 3):
            u = max(0, min(pm.shape[1] - 1, int(round(left_x + m))))
            v = max(0, min(pm.shape[0] - 1, int(round(yl + (yr - yl) * m / width))))
            z = pm[v, u] / 255.0
            f[17] += z < 0.15
            f[18] += z
            f[19] += z > 0.55
            f[20] += z > 0.85
            f[21] += np.max(pm[max(0, v - 2) : min(v + 3, len(pm)), u]) / 255.0
            f[22] += np.max(pm[max(0, v - 6) : min(v + 7, len(pm)), u]) / 255.0
            f[23] += cc[min(len(cc) - 1, v // 16), min(cc.shape[1] - 1, u // 4)] / 255.0
            f[24] += z * (occupied[m] != 2)
            mass += 1
        f[17:25] /= max(1, mass)
        f[len(BOTH) : len(BOTH) + len(LIM)] = a
        f[len(BOTH) + len(LIM) :] = b
        use[j] = True
    return output, use


def current_lines(curves, grp):
    # Never add another proposed line on a closely matching existing jump.
    events = []
    for slot, line in enumerate(curves):
        for i, p in enumerate(line):
            if len(p) > 9:
                continue
            dx, dy = p[-1] - p[0]
            if abs(dx) < 76.0 or abs(dy) > 18.0:
                continue
            a, b = (p[0], p[-1]) if dx > 0 else (p[-1], p[0])
            events.append(((a[1] + b[1]) * 0.5, slot, a[0], b[0]))
    valid = np.ones(len(grp), bool)
    prior = np.full(len(grp), 1.0e4)
    if events:
        raw = np.array(sorted(events))
        for i, (t, s, left_x, r) in enumerate(grp):
            a, b = np.searchsorted(raw[:, 0], [t - 240.0, t + 240.0])
            for v, u, x, z in raw[a:b]:
                if abs(x - left_x) + abs(z - r) > 0.22 * (r - left_x):
                    continue
                if abs(v - t) < (7.0 if u == s else 4.5):
                    valid[i] = False
                    break
                if u == s:
                    prior[i] = min(prior[i], abs(v - t))
    return valid, prior


def features(key):
    a = JOB["a"]
    curves = archive.load(a.source, key)
    obj = w.metric._Parts(curves)
    m = zonecut.Zone(key, "v1", "test" if a.test else "b12")
    pm = st.PixelMap(key, st.JOB["files"]["probs"], (0, 0)).m
    d = JOB["data"][key].copy().reset_index(drop=True)
    valid, prev = current_lines(curves, d[["y", "slot", "l", "r"]].to_numpy())
    d["prevlink"] = prev
    d = d[valid].reset_index(drop=True)
    mat = np.zeros((len(d), len(BOTH) + 2 * len(LIM)), np.float32)
    keep = np.zeros(len(d), bool)
    ar = d[["l", "r", "yl", "yr", "ya"]].to_numpy()
    for slot, ix in d.groupby("slot").indices.items():
        if slot >= len(obj.curves):
            continue
        c = obj.curves[slot]
        mat[ix], keep[ix] = stats(c.pts[c.order], ar[ix], pm, m.c)
    if not keep.any():
        return pd.DataFrame()
    names = ["path_" + t for t in BOTH] + [
        side + f for side in ("xL_", "xR_") for f in LIM
    ]
    result = pd.concat(
        [d.loc[keep], pd.DataFrame(mat[keep], columns=names, index=d.index[keep])],
        axis=1,
    )
    result["wide"] = m.W
    result["height"] = m.H
    result["mode"] = {"1": 0, "P": 1, "L": 1, "RGB": 2, "RGBA": 3}[st.JOB["modes"][key]]
    return result.reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("source", "events", "out"):
        p.add_argument(label, type=Path)
    p.add_argument("--test", action="store_true")
    p.add_argument("--jobs", type=int, default=21)
    a = p.parse_args()
    t = time.monotonic()
    st.init("test" if a.test else "train")
    d = pd.read_parquet(a.events)
    groups = dict(list(d.groupby("id")))
    JOB.update(a=a, data=groups)
    keys = sorted(groups, key=lambda k: -len(groups[k]))
    features(keys[len(keys) // 3])
    with w.fork().Pool(a.jobs) as pool:
        result = pd.concat(pool.map(features, keys, chunksize=1), ignore_index=True)
    result["event"] = np.arange(len(result))
    result.to_parquet(a.out, index=False)
    print(
        f"{len(result)} lines on {result.id.nunique()} wells, {time.monotonic() - t:.1f}s"
    )
    print(pd.crosstab(pd.cut(result.joint, [0, 0.2, 0.4, 0.6, 0.8, 1.0]), result.prior))


if __name__ == "__main__":
    main()
