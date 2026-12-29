"""Depth calibration on nearly horizontal segments with subpixel coverage targets.

Each row describes the local sweep at one interior vertex. Short returns on
the same curve and competing ink rows are included on both sides. Inference
receives the submitted vertices, the probability map and the scan.
"""

import argparse
import json
from pathlib import Path
import time

import cv2
from numba import njit
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

import contours as c
import strips as st
import wells as w

SEQ = 384
R, N = 6, 13
G, RAD, C = 32, 9, 16
SPAN = 2 * RAD + 1
WIDTH = G + C * SPAN
LABELS = 2 * N + 2
JOB = {}


def selected(pts, lim):
    indices = c.selected(pts, lim)
    # Keep an arc if either adjacent stroke is steep or it lies in a
    # nearly horizontal run. Bound each calculation to its own part.
    z = np.searchsorted(lim, indices, side="right") - 1
    lo = np.maximum(lim[z], indices - 3)
    hi = np.minimum(lim[z + 1] - 1, indices + 3)
    x, y = pts.T
    length = np.r_[0.0, np.cumsum(abs(np.diff(x)))]
    duration = 0.75 + y[hi] - y[lo]
    speed = (length[hi] - length[lo]) / np.where(duration == 0, 1.0e-12, duration)
    good = speed >= 1.9
    for s in (-1, 1):
        dx, dy = np.abs(pts[indices + s] - pts[indices]).T
        good |= (dx >= 2.0) & (dx > 1.7 * dy)
    return indices[good]


@njit(cache=True)
def profiles(pts, lim, ix, pix, pm, mode):
    out = np.zeros((len(ix), WIDTH), np.uint8)
    h, width = pm.shape
    part = 0
    for k, i in enumerate(ix):
        while lim[part + 1] <= i:
            part += 1
        x, y = pts[i]
        mx, my = int(round(x)), int(round(y))
        row = out[k]
        row[0], row[1] = 255, mode
        row[2] = st.cap(128 + 240 * (x - mx))
        row[3] = st.cap(128 + 240 * (y - my))
        for j, s in enumerate((-32, -15, -7, -4, -2, -1, 1, 2, 4, 7, 15, 32)):
            u = max(lim[part], min(lim[part + 1] - 1, i + s))
            row[4 + j] = st.cap(128 + 9 * (pts[u, 0] - x) / abs(s) ** 0.54)
            row[16 + j] = st.cap(128 + 24 * (pts[u, 1] - y) / abs(s) ** 0.68)
        row[28] = st.cap((i - lim[part]) * 8.0)
        row[29] = st.cap((lim[part + 1] - i - 1) * 8.0)
        row[30] = st.cap((y - pts[lim[part], 1]) * 3.0)
        row[31] = st.cap((pts[lim[part + 1] - 1, 1] - y) * 3.0)
        for v in range(SPAN):
            t = my + v - RAD
            if t < 0 or t >= h:
                continue
            for j, s in enumerate((-13, -6, -2, 0, 2, 6, 13)):
                u = mx + s
                if u < 0 or u >= width:
                    continue
                row[G + j * SPAN + v] = pix[t, u]
                row[G + (7 + j) * SPAN + v] = pm[t, u]
        # Previous and next crossings of the current column are different
        # support for a given translation. Encode them separately.
        for step in (-1, 1):
            j = i
            dest = G + (14 if step < 0 else 15) * SPAN
            for _ in range(110):
                q = j + step
                if q < lim[part] or q >= lim[part + 1]:
                    break
                if abs(pts[j, 1] - y) > RAD + 1.0:
                    break
                x0, x1 = pts[j, 0], pts[q, 0]
                if j != i and min(x0, x1) <= x + 0.45 and max(x0, x1) >= x - 0.45:
                    f = 0.0 if x0 == x1 else max(0.0, min(1.0, (x - x0) / (x1 - x0)))
                    r = pts[j, 1] + f * (pts[q, 1] - pts[j, 1]) + RAD - my
                    for t in range(max(0, int(r) - 1), min(SPAN, int(r) + 3)):
                        row[dest + t] = max(
                            row[dest + t], st.cap(255 - 150 * abs(t - r))
                        )
                j = q
    return out


@njit(cache=True)
def count(acc, a, b, owners, side):
    # Each sample shares its owner with the nearest vertex. The union of
    # translation intervals gives exact coverage under rigid depth shifts.
    left = 0
    sign = 1.0 if side == 0 else -1.0
    for i in range(len(a)):
        ax, ay = a[i]
        while left < len(b) and b[left, 1] < ay - 7.000001:
            left += 1
        nearest = 50.0
        row = owners[i] if side == 0 else -1
        mask = 0
        for j in range(left, len(b)):
            dy = b[j, 1] - ay
            if dy > 7.000001:
                break
            dx = b[j, 0] - ax
            if abs(dx) > 4.000000001:
                continue
            d2 = dx * dx + dy * dy
            if side and d2 < nearest:
                nearest = d2
                row = owners[j]
            span = np.sqrt(max(0.0, 16.000000008 - dx * dx))
            u = max(0, int(np.ceil(2 * (sign * dy - span))) + R)
            v = min(N - 1, int(np.floor(2 * (sign * dy + span))) + R)
            if v >= u:
                mask |= (1 << (v + 1)) - (1 << u)
        if row < 0:
            continue
        acc[row, 2 * N + side] += 1
        for j in range(N):
            acc[row, side * N + j] += (mask >> j) & 1


def targets(key, curves, pts, ix, ids):
    truth = JOB["truth"]
    a = w.metric._Parts(curves)
    b = w.metric._Parts(
        w.metric._parse_curves(truth.at[key, "curves"], ValueError, key)
    )
    zones = dict(st.mu.zone_windows(np.array(json.loads(truth.at[key, "zone"]), float)))
    match = JOB["pairs"].get(key, {})
    begin = pts[ix, 1].astype(int) // w.W * w.W
    code = begin * 1000 + ids
    order = code.argsort(kind="stable")
    acc = np.zeros((len(ix), LABELS), np.int32)
    for rows in np.split(order, np.flatnonzero(np.diff(code[order])) + 1):
        if not len(rows):
            continue
        ya, slot = begin[rows[0]], ids[rows[0]]
        other = match.get((ya, slot), -1)
        if other < 0:
            continue
        z = zones[ya]
        p = w.metric._clip_window(a.curves[slot], z)
        g = w.metric._clip_window(b.curves[other], z)
        p = p[np.argsort(p[:, 1], kind="stable")]
        g = g[np.argsort(g[:, 1], kind="stable")]
        tree = cKDTree(pts[ix[rows]], balanced_tree=False, compact_nodes=False)
        d, u = tree.query(p, distance_upper_bound=9.0)
        loc = np.where(np.isfinite(d), rows[u.clip(max=len(rows) - 1)], -1)
        count(acc, p, g, loc, 0)
        count(acc, g, p, loc, 1)
    out = np.zeros_like(acc, dtype=np.uint8)
    for side in (0, 1):
        den = acc[:, 2 * N + side]
        out[:, 2 * N + side] = den.clip(0, 255)
        block = slice(side * N, (side + 1) * N)
        out[:, block] = np.rint(255.0 * acc[:, block] / np.maximum(1, den[:, None]))
    return out


def make(key):
    dest = JOB["args"].out / key
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "index.npy").exists():
        return len(np.load(dest / "index.npy"))
    curves = w.parse(JOB["pred"][key])
    pts, lengths, sid = w.metric._flat(curves)
    lim = np.r_[0, np.cumsum(lengths)]
    ix = selected(pts, lim)
    if key in JOB["train"]:
        owners = np.repeat(sid, lengths)[ix]
        np.save(dest / "target.npy", c.pad(targets(key, curves, pts, ix, owners)))
    mode = {"1": 0, "L": 85, "P": 85, "RGB": 170, "RGBA": 255}[st.JOB["modes"][key]]
    pm = st.PixelMap(key, st.JOB["files"]["probs"], (0, 0)).m
    with Image.open(st.JOB["paths"][key]) as im:
        pixels = np.asarray(im.convert("L"))
    if pixels.shape != pm.shape:
        raise ValueError(key)
    np.save(dest / "input.npy", c.pad(profiles(pts, lim, ix, pixels, pm, mode)))
    np.save(dest / "index.npy", ix)
    return len(ix)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=14)
    p.add_argument("--test", action="store_true")
    p.add_argument("--features-only", action="store_true")
    p.add_argument("--audit", default="d18_pens")
    a = p.parse_args()
    t = time.monotonic()
    cv2.setNumThreads(0)
    st.init("test" if a.test else "train")
    pred = dict(w.read_zip(a.name, a.test))
    JOB.update(args=a, pred=pred, train=set())
    if not a.test and not a.features_only:
        frame = w.roster(pd.Index(list(pred)))
        ids = set(frame.index[~frame.reserved])
        df = pd.read_parquet(w.DATA / "audit" / a.audit / "pred.parquet")
        pairs = {
            k: dict(zip(zip(g.ya, g.pi), g.gi)) for k, g in df.groupby("id") if k in ids
        }
        JOB.update(train=ids, pairs=pairs, truth=w.truth().loc[sorted(ids)])
    keys = sorted(pred, key=lambda k: -len(pred[k]))
    first = next((k for k in reversed(keys) if k in JOB["train"]), keys[-1])
    total = make(first)
    keys.remove(first)
    print(f"First well in {time.monotonic() - t:.1f}s")
    with w.fork().Pool(a.jobs) as pool:
        for j, n in enumerate(pool.imap_unordered(make, keys, chunksize=1), 2):
            total += n
            if j % 50 == 0:
                print(f"{j} wells {total} vertices in {time.monotonic() - t:.1f}s")
    print(f"Finished {total} vertices in {time.monotonic() - t:.1f}s")


if __name__ == "__main__":
    main()
