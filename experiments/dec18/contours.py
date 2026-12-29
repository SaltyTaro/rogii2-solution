"""Image cross sections and two-way coverage at the vertices of existing paths.

For a translation d, precision queries P+d against G. Recall queries G-d
against P. For a constant translation the two fields give exact coverage of
the frozen samples. Each local measurement belongs to its closest vertex.
Only this target calculation reads the labelled curves.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
from numba import njit
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dec17"))
import wells as w
import strips as st

R, SEARCH = 9, 6
SPAN, N = 2 * R + 1, 2 * SEARCH + 1
G, C = 24, 7
WIDTH = G + 2 * C * SPAN
LABELS = 4 * N + 2
SEQ = 384
JOB = {}


@njit(cache=True)
def crossings(q, other, sign):
    """The union of integer shifts that put each sample within four pixels.

    Both point sets are sorted by y. Each neighbour contributes at most
    one interval per axis. Using bits keeps the cost independent of overlap.
    """
    n = len(q)
    masks = np.zeros((n, 2), np.int32)
    near = np.full(n, -1, np.int32)
    start = 0
    for i in range(n):
        x, y = q[i]
        while start < len(other) and other[start, 1] < y - 4.001 - SEARCH:
            start += 1
        best = 250.0
        for j in range(start, len(other)):
            dy = other[j, 1] - y
            if dy > 4.001 + SEARCH:
                break
            dx = other[j, 0] - x
            if abs(dx) > 4.001 + SEARCH:
                continue
            r = dx * dx + dy * dy
            if r < best:
                best = r
                near[i] = j
            for k in range(2):
                along, across = (dx, dy) if k == 0 else (dy, dx)
                if abs(across) > 4.000000001:
                    continue
                half = np.sqrt(max(0.0, 16.000000008 - across * across))
                left = max(0, int(np.ceil(sign * along - half)) + SEARCH)
                right = min(N - 1, int(np.floor(sign * along + half)) + SEARCH)
                if left <= right:
                    masks[i, k] |= (1 << (right + 1)) - (1 << left)
    return masks, near


@njit(cache=True)
def tally(acc, p, g, owner):
    for side in range(2):
        if side == 0:
            masks, adjacent = crossings(p, g, 1)
        else:
            masks, adjacent = crossings(g, p, -1)
        for j in range(len(masks)):
            # A missed GT sample farther away than the range of the
            # search contributes no change to any of these moves.
            if side == 1 and adjacent[j] < 0:
                continue
            row = owner[j] if side == 0 else owner[adjacent[j]]
            acc[row, -2 + side] += 1
            for axis in range(2):
                bits = masks[j, axis]
                for u in range(N):
                    acc[row, (2 * side + axis) * N + u] += (bits >> u) & 1


def training_labels(key, curves, points, owners, ix):
    gt = JOB["truth"]
    parts = w.metric._Parts(
        w.metric._parse_curves(gt.at[key, "curves"], ValueError, key)
    )
    pred = w.metric._Parts(curves)
    zones = dict(st.mu.zone_windows(np.asarray(json.loads(gt.at[key, "zone"]), float)))
    pair = JOB["pairs"].get(key, {})
    y = points[ix, 1]
    start = (y // w.W).astype(np.int64) * w.W
    code = start * 1000 + owners
    order = np.argsort(code, kind="stable")
    acc = np.zeros((len(ix), LABELS), np.int32)
    for rows in np.split(order, np.flatnonzero(np.diff(code[order])) + 1):
        if not len(rows):
            continue
        a = rows[0]
        ya, slot = start[a], owners[a]
        gid = pair.get((ya, slot), -1)
        if gid < 0:
            continue
        z = zones[ya]
        p = w.metric._clip_window(pred.curves[slot], z)
        g = w.metric._clip_window(parts.curves[gid], z)
        if not len(g) or not len(p):
            raise ValueError(f"Incorrect match for {key} at {ya}")
        p = p[np.argsort(p[:, 1], kind="stable")]
        g = g[np.argsort(g[:, 1], kind="stable")]
        idx = cKDTree(points[ix[rows]], balanced_tree=False, compact_nodes=False).query(
            p
        )[1]
        tally(acc, p, g, rows[idx])
    result = np.zeros_like(acc, dtype=np.uint8)
    for side in range(2):
        den = np.maximum(1, acc[:, -2 + side])
        a = slice(2 * side * N, (2 * side + 2) * N)
        result[:, a] = np.rint(acc[:, a] * (255.0 / den)[:, None])
    result[:, -2:] = np.minimum(255, acc[:, -2:])
    return result


@njit(cache=True)
def fields(points, lim, ix, pm, rgb, mode):
    out = np.zeros((len(ix), WIDTH), np.uint8)
    h, width = pm.shape
    part = 0
    for k, i in enumerate(ix):
        x, y = points[i]
        a, b = int(round(x)), int(round(y))
        while lim[part + 1] <= i:
            part += 1
        row = out[k]
        row[0] = 255
        row[1] = mode
        row[2] = st.cap(128 + 240 * (x - a))
        row[3] = st.cap(128 + 240 * (y - b))
        for z, jump in enumerate((-11, -5, -2, -1, 1, 2, 5, 11)):
            j = min(lim[part + 1] - 1, max(lim[part], i + jump))
            size = 1.0 / (abs(jump) ** 0.63)
            row[4 + z] = st.cap(128 + 13 * size * (points[j, 0] - x))
            row[12 + z] = st.cap(128 + 13 * size * (points[j, 1] - y))
        row[20] = st.cap(12 * (i - lim[part]))
        row[21] = st.cap(12 * (lim[part + 1] - i - 1))
        row[22] = st.cap(7 * (y - points[lim[part], 1]))
        row[23] = st.cap(7 * (points[lim[part + 1] - 1, 1] - y))
        for axis in range(2):
            for j in range(SPAN):
                xx = a + (j - R if axis == 0 else 0)
                yy = b + (j - R if axis == 1 else 0)
                if not (0 <= yy < h and 0 <= xx < width):
                    continue
                loc = G + axis * C * SPAN + j
                for channel in range(3):
                    row[loc + channel * SPAN] = rgb[yy, xx, channel]
                row[loc + 3 * SPAN] = pm[yy, xx]
                for channel, d in enumerate((-3, 3)):
                    u = min(width - 1, max(0, xx + (d if axis else 0)))
                    v = min(h - 1, max(0, yy + (0 if axis else d)))
                    row[loc + (4 + channel) * SPAN] = pm[v, u]
        # A return stroke on the same trace must be considered when
        # deciding whether the central stroke should move.
        for j in range(max(lim[part], i - 18), min(lim[part + 1] - 1, i + 18)):
            for axis in range(2):
                t = 1 - axis
                first, last = points[j, t], points[j + 1, t]
                ref = points[i, t]
                if min(first, last) > ref + 0.8 or max(first, last) < ref - 0.8:
                    continue
                f = (
                    0.0
                    if first == last
                    else min(1.0, max(0.0, (ref - first) / (last - first)))
                )
                off = points[j, axis] + (points[j + 1, axis] - points[j, axis]) * f
                off += R - (a if axis == 0 else b)
                for u in range(max(0, int(off) - 1), min(SPAN, int(off) + 3)):
                    loc = G + axis * C * SPAN + 6 * SPAN + u
                    row[loc] = max(row[loc], st.cap(255 - 150 * abs(u - off)))
    return out


def selected(points, lim):
    y = points[:, 1]
    size = np.diff(lim)
    a = np.repeat(y[lim[:-1]], size)
    b = np.repeat(y[lim[1:] - 1], size)
    lo = (y // w.W) * w.W
    use = (y >= lo + 7) & (y < lo + w.W - 7)
    use &= np.minimum(b, lo + w.W) - np.maximum(a, lo) > 80
    use[lim[:-1]] = False
    use[lim[1:] - 1] = False
    return np.flatnonzero(use).astype(np.int32)


def make(key, cell, labels=False):
    curves = w.parse(cell)
    points, lengths, sid = w.metric._flat(curves)
    lim = np.r_[0, np.cumsum(lengths)]
    ix = selected(points, lim)
    if labels:
        target = training_labels(key, curves, points, np.repeat(sid, lengths)[ix], ix)
    mode = {"1": 0, "L": 85, "P": 85, "RGB": 170, "RGBA": 255}[st.JOB["modes"][key]]
    pm = st.PixelMap(key, st.JOB["files"]["probs"], (0, 0)).m
    with Image.open(st.JOB["paths"][key]) as scan:
        pixels = np.asarray(scan.convert("RGB"))
    if pixels.shape[:2] != pm.shape:
        raise ValueError(f"Image size mismatch in {key}")
    x = fields(points, lim, ix, pm, pixels, mode)
    return x, (target if labels else None), ix


def pad(x):
    return np.pad(x, ((0, (-len(x)) % SEQ), (0, 0))).reshape(-1, SEQ, x.shape[1])


def extract(key):
    folder = JOB["out"] / key
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "index.npy").is_file():
        return len(np.load(folder / "index.npy"))
    x, target, ix = make(key, JOB["pred"][key], key in JOB["train"])
    if target is not None:
        np.save(folder / "target.npy", pad(target))
    np.save(folder / "input.npy", pad(x))
    np.save(folder / "index.npy", ix)
    return len(ix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("dest", type=Path)
    parser.add_argument("--jobs", type=int, default=21)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--audit", default="d18_base")
    parser.add_argument("--features-only", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    t = time.monotonic()
    cv2.setNumThreads(0)
    st.init("test" if args.test else "train")
    pred = dict(w.read_zip(args.name, args.test))
    JOB.update(out=args.dest, pred=pred, train=set())
    if not args.test and not args.features_only:
        roster = w.roster(pd.Index(list(pred)))
        train = set(roster.index[~roster.reserved])
        audit = pd.read_parquet(w.DATA / "audit" / args.audit / "pred.parquet")
        pairs = {
            k: dict(zip(zip(g.ya, g.pi), g.gi))
            for k, g in audit.groupby("id")
            if k in train
        }
        JOB.update(train=train, truth=w.truth().loc[sorted(train)], pairs=pairs)
    keys = sorted(pred, key=lambda k: -len(pred[k]))[: args.limit]
    first = next((k for k in reversed(keys) if k in JOB["train"]), keys[-1])
    n = extract(first)
    print(f"First {first} {n} vertices in {time.monotonic() - t:.1f}s")
    keys.remove(first)
    with w.fork().Pool(args.jobs) as pool:
        for i, count in enumerate(pool.imap_unordered(extract, keys, chunksize=1)):
            n += count
            if (i + 2) % 50 == 0:
                print(f"{i + 2} wells {n} vertices {time.monotonic() - t:.1f}s")
    print(f"Done {n} vertices in {time.monotonic() - t:.1f}s")


if __name__ == "__main__":
    main()
