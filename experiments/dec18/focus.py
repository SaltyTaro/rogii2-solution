"""Paired coverage and colour context for residual errors after pen assignment."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from numba import njit
import pandas as pd

import bundle
import dense
import groups
import joint
import pen_apply as pa
import ribbons as r
import strips as st
import wells as w


L, R, N = r.L, r.R, r.N
G, C = 40, 13
WIDTH = G + C * N
PALETTE = dense.palette()
JOB = {}


@njit(cache=True)
def hitmask(a, b, z, x, sign, counts):
    # For a 1-pixel sample, each nearby reference sample permits an interval
    # of x translations. Use a bit per translation to form their union.
    left = 0
    for i in range(len(a)):
        ax, ay = a[i]
        t = max(0, min(L - 1, int(0.5 * (ay - z) + 0.5)))
        if not np.isfinite(x[t]):
            continue
        frac = x[t] - round(x[t])
        while left < len(b) and b[left, 1] < ay - 4.000001:
            left += 1
        mask = 0
        for j in range(left, len(b)):
            dy = b[j, 1] - ay
            if dy > 4.000001:
                break
            d = sign * (b[j, 0] - ax) + frac
            if abs(d) > R + 4.01 or abs(dy) > 4.000000001:
                continue
            half = np.sqrt(max(0.0, 16.000000008 - dy * dy))
            u = max(0, int(np.ceil(d - half)) + R)
            v = min(N - 1, int(np.floor(d + half)) + R)
            if u <= v:
                mask |= (1 << (v + 1)) - (1 << u)
        counts[t, N] += 1
        for k in range(N):
            counts[t, k] += (mask >> k) & 1


def fields(ya, x, p, g):
    p = p[np.argsort(p[:, 1])]
    g = g[np.argsort(g[:, 1])]
    out = np.zeros((L, 3 * N + 2), np.uint8)
    for side, (a, b, sign) in enumerate(((p, g, 1), (g, p, -1))):
        counts = np.zeros((L, N + 1), np.int32)
        hitmask(a, b, ya, x, sign, counts)
        out[:, side * N : (side + 1) * N] = np.rint(
            255.0 * counts[:, :N] / np.maximum(1, counts[:, N:])
        )
        out[:, 3 * N + side] = counts[:, N].clip(0, 255)
    dist = r.distances(x, ya, ya, ya + w.W, g).astype(np.float32) / 16
    out[:, 2 * N : 3 * N] = np.rint(255 * np.exp(-0.5 * (dist / 1.6) ** 2))
    return out


def labels(key, meta, x, curves):
    sol = JOB["truth"]
    gt = w.metric._Parts(w.metric._parse_curves(sol.at[key, "curves"], ValueError, key))
    pred = w.metric._Parts(curves)
    zones = dict(st.mu.zone_windows(np.asarray(json.loads(sol.at[key, "zone"]), float)))
    match = JOB["match"][key]
    y = np.zeros((len(meta), L, 3 * N + 2), np.uint8)
    for i, (window, slot) in enumerate(meta):
        ya = window * w.W
        gid = match.get((ya, slot), -1)
        if gid < 0:
            continue
        z = zones[ya]
        p = w.metric._clip_window(pred.curves[slot], z)
        g = w.metric._clip_window(gt.curves[gid], z)
        y[i] = fields(ya, x[i], p, g)
    return y


@njit(cache=True)
def profile(
    x, before, pen, score, channel, base, coarse, other, center, image, canonical
):
    n = len(x)
    out = np.zeros((n, L, WIDTH), np.uint8)
    # Estimate ownership by ink from the most isolated rows of each path.
    hist = np.zeros((n, 125))
    support = np.zeros(125)
    for i in range(n):
        for t in range(L):
            if not np.isfinite(x[i, t]):
                continue
            u = x[i, t] - center[t] + groups.HALF
            nearest = 6.0
            for j in range(n):
                if j != i and np.isfinite(x[j, t]):
                    nearest = min(nearest, abs(x[j, t] - x[i, t]))
            weight = 0.05 + 0.95 * (nearest / 6.0) ** 2
            for k in range(max(0, int(u) - 3), min(groups.WD, int(u) + 5)):
                c = image[t, k, 1]
                v = weight * max(0, 1 - abs(k - u) * 0.33)
                hist[i, c] += v
                support[c] += v
    for i in range(n):
        owner = np.zeros(125)
        for c in range(125):
            if c > 0 and c % 31 == 0:
                continue
            owner[c] = min(1.0, 1.7 * hist[i, c] / (support[c] + 2))
        for t in range(L):
            a = x[i, t]
            if not np.isfinite(a):
                continue
            mid = round(a)
            row = out[i, t]
            row[0] = 255
            row[1] = st.cap(128 + 240 * (a - mid))
            for k, s in enumerate((-14, -5, -2, -1, 1, 2, 5, 14)):
                u = min(L - 1, max(0, t + s))
                d = x[i, u] - a if np.isfinite(x[i, u]) else 0.0
                row[2 + k] = st.cap(128 + 11 * d / abs(s) ** 0.45)
            row[10] = st.cap(128 + 4 * (a - center[t]))
            row[11] = min(255, n * 28)
            row[12] = st.cap(128 + 6 * (pen[i, t] - a))
            row[13] = st.cap(128 + 6 * (base[i, t] - a))
            row[14] = (
                st.cap(128 + 6 * (before[i, t] - a))
                if np.isfinite(before[i, t])
                else 128
            )
            row[15] = st.cap(128 + 6 * (other[i, t] - a))
            row[16] = st.cap(score[i, t] * 255)
            row[17] = st.cap(coarse[i, t] * 255)
            if canonical:
                row[18] = 255
                row[19 + channel[i]] = 255
            for j, code in enumerate((0, 4, 20, 100)):
                row[28 + j] = st.cap(255 * owner[code])
            for k, s in enumerate((-14, -5, -2, -1, 1, 2, 5, 14)):
                u = min(L - 1, max(0, t + s))
                row[32 + k] = st.cap(
                    128 + 11 * (pen[i, u] - pen[i, t]) / abs(s) ** 0.45
                )
            for k in range(N):
                col = mid + k - R
                u = col - center[t] + groups.HALF
                if not 0 <= u < groups.WD:
                    continue
                ca = image[t, u, 1]
                cb = image[t, u, 0]
                cc = image[min(L - 1, t + 1), u, 0]
                z = G + k
                for c in range(3):
                    row[z + c * N] = PALETTE[ca, c]
                    row[z + (3 + c) * N] = (
                        int(PALETTE[cb, c]) + int(PALETTE[cc, c])
                    ) // 2
                row[z + 6 * N] = st.cap(255 * owner[ca])
                row[z + 7 * N] = st.cap(127.5 * (owner[cb] + owner[cc]))
                row[z + 8 * N] = st.cap(
                    255
                    * np.exp(-(((col - pen[i, t]) / 3.8) ** 2))
                    * (0.25 + 0.75 * score[i, t])
                )
                row[z + 9 * N] = st.cap(
                    255
                    * np.exp(-(((col - base[i, t]) / 3.8) ** 2))
                    * (0.25 + 0.75 * coarse[i, t])
                )
                if np.isfinite(before[i, t]):
                    row[z + 10 * N] = st.cap(
                        255 * np.exp(-(((col - before[i, t]) / 3.5) ** 2))
                    )
                row[z + 11 * N] = st.cap(
                    255 * np.exp(-(((col - other[i, t]) / 3.6) ** 2))
                )
            for j in range(n):
                if i == j or not np.isfinite(x[j, t]):
                    continue
                d = x[j, t] - mid + R
                for k in range(max(0, int(d) - 3), min(N, int(d) + 5)):
                    pos = G + 12 * N + k
                    row[pos] = st.cap(
                        row[pos] + 115 * max(0.0, 1.0 - abs(k - d) * 0.32)
                    )
    return out


def make(key):
    a, tag = JOB["args"], JOB["tag"]
    folder = a.dest / key
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "meta.npy").exists():
        return len(np.load(folder / "meta.npy"))
    name = key + ".npz"
    with np.load(a.root / "group" / tag / name) as z:
        slots, ya = z["slots"], z["info"][:, 0].astype(int)
        original = z["prior"]
    with np.load(a.root / "high" / tag / name) as z:
        center = z["center"]
    pixel = np.load(a.root / "high" / tag / (key + ".npy"), mmap_mode="r")
    curves = w.parse(JOB["pred"][key])
    prior = pa.raster_rows(bundle.info(curves)[-1], slots, ya)
    before = pa.raster_rows(bundle.info(w.parse(JOB["before"][key]))[-1], slots, ya)
    canonical = key in JOB["primary"]

    def aligned_ink(model):
        x, q, _ = pa.summaries([model / tag], key)
        x += center[:, None, :]
        return x, q, joint.align(prior, x, q)[1]

    prev, count = r.paths(a.root, tag, key, original, "old")
    old = prev[..., 0] + center[:, None, :]
    identity = np.broadcast_to(np.arange(slots.shape[1]), slots.shape)
    if not canonical or not a.context:
        paired, _ = r.paths(a.root, tag, key, original, "paired")
        aligned = (paired[..., 0] + center[:, None, :], paired[..., 2], identity)
    if canonical:
        x0, c0, v0 = aligned_ink(a.pens)
        x1, c1, v1 = aligned_ink(a.context) if a.context else aligned
    else:
        x0, c0, v0 = aligned
        x1, c1, v1 = old, prev[..., 2], identity
    allowed = ((slots >= 0).sum(1) >= 6) & (count[:, 7:9].sum(1) > 0.20)
    active = allowed[:, None] & (slots >= 0)
    rows, cols = np.nonzero(active)
    if not len(rows):
        return 0
    meta = np.column_stack([ya[rows] // w.W, slots[rows, cols]])
    data = np.empty((len(meta), L, WIDTH), np.uint8)
    for j in np.flatnonzero(allowed):
        loc = np.flatnonzero(rows == j)
        ix = cols[loc]
        u, v = v0[j, ix], v1[j, ix]
        data[loc] = profile(
            prior[j, ix],
            before[j, ix],
            x0[j, u],
            c0[j, u],
            u,
            x1[j, v],
            c1[j, v],
            old[j, ix],
            center[j],
            pixel[j],
            canonical,
        )
    if key in JOB["train"]:
        np.save(folder / "target.npy", labels(key, meta, prior[active], curves))
    np.save(folder / "input.npy", data)
    np.save(folder / "meta.npy", meta)
    return len(meta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--before", default="d18-ribbon")
    p.add_argument("--pens", type=Path)
    p.add_argument("--context", type=Path)
    p.add_argument("--test", action="store_true")
    p.add_argument("--features-only", action="store_true")
    p.add_argument("--audit", default="d18_pens")
    p.add_argument("--jobs", type=int, default=16)
    a = p.parse_args()
    start = time.monotonic()
    if not a.pens:
        a.pens = a.root / "pens1"
    tag = "test" if a.test else "validation"
    family = w.DATA / "dec17/family.csv"
    keys = set(r.eligible(family, tag))
    primary = pa.select(a.root / ("pen" + tag), a.test, 0.91)
    pred = {k: v for k, v in w.read_zip(a.name, a.test) if k in keys}
    before = {k: v for k, v in w.read_zip(a.before, a.test) if k in keys}
    if set(pred) != keys or set(before) != keys:
        raise ValueError("Missing wells")
    JOB.update(pred=pred, before=before, tag=tag, args=a, primary=primary, train=set())
    if not a.test and not a.features_only:
        train = sorted(
            keys
            - set((w.DATA / "rounds/lockbox-v4-pool8.txt").read_text().split())
        )
        audit = pd.read_parquet(w.DATA / "audit" / a.audit / "pred.parquet")
        match = {
            k: dict(zip(zip(g.ya, g.pi), g.gi))
            for k, g in audit.groupby("id")
            if k in train
        }
        JOB.update(train=set(train), truth=w.truth().loc[train], match=match)
    keys = sorted(keys, key=lambda k: -len(pred[k]))
    key = next((k for k in reversed(keys) if k in JOB["train"]), keys[-1])
    total = make(key)
    keys.remove(key)
    print(f"First well {key} in {time.monotonic() - start:.1f}s")
    with w.fork().Pool(a.jobs) as pool:
        for i, size in enumerate(pool.imap_unordered(make, keys, chunksize=1), 2):
            total += size
            if i % 20 == 0:
                print(f"{i} wells {total} profiles in {time.monotonic() - start:.1f}s")
    print(f"Finished {total} profiles in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
