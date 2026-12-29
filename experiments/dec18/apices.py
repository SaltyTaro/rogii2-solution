"""Images and coverage changes at sharp local extrema.

The recall target measures the range of an additional stroke needed to
reach a sample not already covered by the current trace. A nearby return
stroke can cover it even if the local tip seems to fall short.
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

import contours
import peak_apply
import strips as st
import tips
import wells as w

H, WIDTH, C = 19, 64, 6
X0, Y0 = 21, H // 2
LEFT, RIGHT = -12, 32
N = RIGHT - LEFT
JOB = {}


@njit(cache=True)
def support(ground, pred):
    """Leftmost and rightmost support of each label point within tolerance."""
    out = np.empty((len(ground), 2), np.float64)
    start = 0
    for i in range(len(ground)):
        x, y = ground[i]
        while start < len(pred) and pred[start, 1] < y - 4.000001:
            start += 1
        a, b = 1.0e8, -1.0e8
        for j in range(start, len(pred)):
            yy = pred[j, 1] - y
            if yy > 4.000001:
                break
            u = pred[j, 0]
            if (u - x) ** 2 + yy**2 <= 16.00000001:
                a = min(a, u)
                b = max(b, u)
        out[i, 0], out[i, 1] = a, b
    return out


@njit(cache=True)
def labels_at(points, side, ground, reach):
    # All x locations point outward. Each unit interval provides
    # hit probability, number of newly covered samples per two arms,
    # total intersecting intervals and an auxiliary proximity signal.
    y = np.zeros((len(points), 4, N), np.float32)
    start = 0
    for i in range(len(points)):
        x0, y0 = points[i]
        s = side[i]
        while start < len(ground) and ground[start, 1] < y0 - 5:
            start += 1
        for j in range(start, len(ground)):
            dy = ground[j, 1] - y0
            if dy > 5:
                break
            dx = s * (ground[j, 0] - x0)
            if dx < LEFT - 5 or dx > RIGHT + 5:
                continue
            if abs(dy) <= 4.0:
                # A new sample at u hits the given annotation iff
                # dx - half <= u <= dx + half.
                half = np.sqrt(max(0.0, 16.0 - dy * dy))
                t = dx - half
                covered = reach[j, 0] <= reach[j, 1]
                k = int(np.floor(t)) - LEFT
                if 0 <= k < N:
                    y[i, 2, k] = min(1.0, y[i, 2, k] + 0.50)
                    if t > 0 and not covered:
                        y[i, 1, k] = min(1.0, y[i, 1, k] + 0.5)
                    if t <= 0 and covered:
                        # A retreat may lose this point only after all
                        # existing support has also been withdrawn.
                        r = reach[j, 0] - x0 if s > 0 else x0 - reach[j, 1]
                        stop = min(t, r)
                        h = int(np.floor(stop)) - LEFT
                        if 0 <= h < N and r <= 1.0:
                            y[i, 1, h] = min(1.0, y[i, 1, h] + 0.5)
            k = int(np.floor(dx)) - LEFT
            for u in range(max(0, k - 5), min(N, k + 6)):
                dist = np.sqrt((dx - (u + LEFT + 0.5)) ** 2 + dy**2)
                y[i, 0, u] = max(y[i, 0, u], min(1.0, 4.36 - dist))
                y[i, 3, u] = max(y[i, 3, u], np.exp(-0.5 * (dist / 1.6) ** 2))
    return y


def targets(key, curves, points, slot, side):
    sol = JOB["truth"]
    zones = dict(st.mu.zone_windows(np.array(json.loads(sol.at[key, "zone"]), float)))
    gt = w.metric._Parts(w.metric._parse_curves(sol.at[key, "curves"], ValueError, key))
    pred = w.metric._Parts(curves)
    anchors = JOB["pairs"].get(key, {})
    y = np.full((len(points), 4, N), 255, np.uint8)
    starts = (points[:, 1] // w.W).astype(np.int64) * w.W
    pid = starts * 1000 + slot
    order = pid.argsort(kind="stable")
    for rows in np.split(order, np.flatnonzero(np.diff(pid[order])) + 1):
        if not len(rows):
            continue
        j = rows[0]
        ya, k = starts[j], slot[j]
        partner = anchors.get((ya, k), -1)
        if partner < 0:
            continue
        zz = zones[ya]
        # Do not learn spurious endpoints from the evaluation crop.
        inside = np.zeros(len(rows), bool)
        x0, y0 = points[rows].T
        for a, b, c, d in zz:
            inside |= (x0 >= a + 14) & (x0 <= c - 14) & (y0 >= b + 6) & (y0 < d - 6)
        rows = rows[inside]
        if not len(rows):
            continue
        rows = rows[np.argsort(points[rows, 1], kind="stable")]
        p = w.metric._clip_window(pred.curves[k], zz)
        q = w.metric._clip_window(gt.curves[partner], zz)
        p = p[np.argsort(p[:, 1])]
        q = q[np.argsort(q[:, 1])]
        near = support(q, p)
        y[rows] = np.rint(254 * labels_at(points[rows], side[rows], q, near))
    return y


@njit(cache=True)
def crops(p, lim, idx, sign, image, prob, count):
    data = np.zeros((len(idx), H, WIDTH, C), np.uint8)
    part = 0
    for k, i in enumerate(idx):
        while lim[part + 1] <= i:
            part += 1
        x, y = p[i]
        s = sign[k]
        cx, cy = int(round(x)), int(round(y))
        for row in range(H):
            b = max(0, min(len(image) - 1, cy + row - Y0))
            for col in range(WIDTH):
                a = max(0, min(image.shape[1] - 1, cx + (col - X0) * s))
                for c in range(3):
                    data[k, row, col, c] = image[b, a, c]
                data[k, row, col, 3] = prob[b, a]
                data[k, row, col, 4] = count[b, a]
        # Rasterize only this part. Adjacent turns can cover the same
        # part of a steep stroke even when the image itself is ambiguous.
        for step in (-1, 1):
            j = i
            for _ in range(168):
                other = j + step
                if other < lim[part] or other >= lim[part + 1]:
                    break
                ax, ay = (p[j, 0] - cx) * s + X0, p[j, 1] - cy + Y0
                bx, by = (p[other, 0] - cx) * s + X0, p[other, 1] - cy + Y0
                j = other
                if ay < -2 or ay > H + 1:
                    break
                if min(ax, bx) > WIDTH or max(ax, bx) < -1.0:
                    continue
                dx, dy = bx - ax, by - ay
                n = max(1, int(np.ceil(max(abs(dx), abs(dy)) * 1.3)))
                for z in range(n + 1):
                    a = ax + dx * z / n
                    b = ay + dy * z / n
                    left, top = int(np.floor(a)), int(np.floor(b))
                    for v in range(max(0, top), min(H, top + 2)):
                        for u in range(max(0, left), min(WIDTH, left + 2)):
                            intensity = int(
                                255.0 * (1.0 - abs(a - u)) * (1.0 - abs(b - v))
                            )
                            data[k, v, u, 5] = max(data[k, v, u, 5], intensity)
    return data


def selected(p, lim):
    keep = contours.selected(p, lim)
    side = tips.peaks(p, lim, 4.0, 6.0)
    ix = keep[side[keep] != 0]
    return ix, side[ix]


def make(key):
    a = JOB["args"]
    folder = a.dest / key
    folder.mkdir(parents=True, exist_ok=True)
    index = folder / "meta.npy"
    if index.exists():
        return len(np.load(index))
    curves = w.parse(JOB["pred"][key])
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, np.cumsum(n)]
    ix, sign = selected(p, lim)
    if key in JOB["train"]:
        slots = s[np.searchsorted(lim, ix, side="right") - 1]
        y = targets(key, curves, p[ix], slots, sign)
        np.save(folder / "labels.npy", y)
    data = np.empty((0, H, WIDTH, C), np.uint8)
    active = np.zeros(len(ix), bool)
    if len(ix):
        files = st.JOB["files"]
        pm, cnt = [st.PixelMap(key, files[k], (0, 0)).m for k in ("probs", "cnt")]
        with Image.open(st.JOB["paths"][key]) as f:
            pixels = np.array(f.convert("RGB"))
        if pm.shape != pixels.shape[:2] or pm.shape != cnt.shape:
            raise ValueError(f"Map size mismatch for {key}")
        active = peak_apply.reliable(p, lim, ix, key, a.test)
        data = crops(p, lim, ix, sign, pixels, pm, cnt)
    np.save(folder / "pixels.npy", data)
    np.save(index, np.column_stack((ix, sign, active)).astype(np.int32))
    return len(ix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("dest", type=Path)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--shard", type=int, nargs=2, default=(0, 1))
    a = parser.parse_args()
    if a.pairs and a.test:
        parser.error("Labels are restricted to validation data")
    i, n = a.shard
    if not 0 <= i < n or (n != 1 and not a.test):
        parser.error("Sharding is for test inference")
    start = time.monotonic()
    cv2.setNumThreads(0)
    st.init("test" if a.test else "train")
    pred = dict(w.read_zip(a.name, a.test))
    pred = {k: pred[k] for k in sorted(pred)[i::n]}
    JOB.update(pred=pred, args=a, train=set())
    if a.pairs:
        roster = w.roster(pd.Index(pred))
        train = sorted(roster.index[~roster.reserved])
        pairs = pd.read_parquet(a.pairs / "pred.parquet")
        names = {
            k: dict(zip(zip(g.ya, g.pi), g.gi))
            for k, g in pairs.groupby("id")
            if k in train
        }
        JOB.update(pairs=names, truth=w.truth().loc[train], train=set(train))
    keys = sorted(pred, key=lambda k: -len(pred[k]))
    key = next((k for k in reversed(keys) if k in JOB["train"]), keys[-1])
    count = make(key)
    keys.remove(key)
    print(f"First well {key} in {time.monotonic() - start:.1f}s")
    with w.fork().Pool(a.jobs) as pool:
        for j, size in enumerate(pool.imap_unordered(make, keys, chunksize=1), 2):
            count += size
            if j % 100 == 0:
                print(f"{j} wells {count} turns in {time.monotonic() - start:.1f}s")
    print(
        f"Finished {len(pred)} wells and {count} turns in {time.monotonic() - start:.1f}s"
    )


if __name__ == "__main__":
    main()
