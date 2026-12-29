"""Supervise tapered translations of a small part of a stroke.

A control point influences the adjacent few pixels along the stroke. A
reference sample can be lost only if every covering point is affected.
The label is the number of newly covered and uncovered samples in both
directions for each displacement. No nearest-branch assignment is needed.
"""

import argparse
from pathlib import Path
import time

import numpy as np
from numba import njit
import pandas as pd
from PIL import Image

import arc
import archive
import contours
import history
import normal as nm
import strips as st
import wells as w

STEP = 4.25
RADIUS = 5.75
MAXMOVE = 4.8
N = nm.N
SEARCH = nm.SEARCH
DELTA = MAXMOVE / SEARCH
WIDTH = nm.WIDTH
LABELS = nm.LABELS
SEQ = nm.SEQ
LIMIT = 12.0
JOB = {}


@njit(cache=True)
def support(a, b, r, step):
    # a and b are offsets parallel and perpendicular to the translation.
    if abs(b) > r + 1.0e-8:
        return 0
    delta = np.sqrt(max(0.0, r * r + 1.0e-8 - b * b))
    lo = max(0, int(np.ceil((a - delta) / step)) + SEARCH)
    hi = min(N - 1, int(np.floor((a + delta) / step)) + SEARCH)
    return (1 << (hi + 1)) - (1 << lo) if lo <= hi else 0


@njit(cache=True)
def counterfactual(
    q,
    part,
    pos,
    normal,
    idx,
    old,
    order,
    ys,
    bounds,
    g,
    zones,
    radius=RADIUS,
    maximum=MAXMOVE,
    limit=LIMIT,
    by_depth=False,
):
    n = len(g)
    result = np.zeros((len(idx), LABELS), np.uint8)
    if not n or not len(idx):
        return result
    start = np.searchsorted(ys, g[0, 1] - 4.001)
    end = np.searchsorted(ys, g[-1, 1] + 4.001)
    coverage = np.zeros(n, np.int32)
    cur = 0
    for j in range(start, end):
        x, y = old[order[j]]
        while cur < n and g[cur, 1] < y - 4.00001:
            cur += 1
        for k in range(cur, n):
            b = g[k, 1] - y
            if b > 4.00001:
                break
            a = g[k, 0] - x
            if a * a + b * b <= 16.00000001:
                coverage[k] += 1
    stamp = np.full(n, -1, np.int32)
    touched = np.empty(n, np.int32)
    mask = np.zeros(n, np.int32)
    seen = np.zeros(n, np.int32)
    full = (1 << N) - 1
    saved = np.zeros((4, N), np.int32)
    center = 1 << SEARCH
    for h in range(len(idx)):
        i = idx[h]
        x, y = q[i]
        ok = False
        for z in zones:
            if z[0] + 1 <= x <= z[2] - 1 and z[1] <= y <= z[3]:
                ok = True
                break
        if not ok:
            continue
        k = part[i]
        loc = pos[i]
        base = bounds[k, 0]
        if by_depth:
            depth = old[base : bounds[k, 1], 1]
            lo = np.searchsorted(depth, loc - radius)
            hi = np.searchsorted(depth, loc + radius)
        else:
            lo = max(0, int(np.ceil(loc - radius)))
            hi = min(bounds[k, 1] - base, int(np.ceil(loc + radius)))
        if lo >= hi:
            continue
        vx, vy = normal[i]
        count = 0
        saved[:] = 0
        for j in range(lo, hi):
            distance = old[base + j, 1] if by_depth else j
            weight = 1.0 - abs(distance - loc) / radius
            if weight < 0.015:
                continue
            dx, dy = old[base + j]
            extent = 4.00001 + maximum * weight
            a0 = np.searchsorted(g[:, 1], dy - extent)
            bits = 0
            for t in range(a0, n):
                b = g[t, 1] - dy
                if b > extent:
                    break
                a = g[t, 0] - dx
                if abs(a) > extent:
                    continue
                delta = support(
                    a * vx + b * vy, vx * b - vy * a, 4.0, (maximum / SEARCH) * weight
                )
                if delta == 0:
                    continue
                if stamp[t] != h:
                    stamp[t] = h
                    touched[count] = t
                    count += 1
                    mask[t] = 0
                    seen[t] = 0
                mask[t] |= delta
                seen[t] += int(bool(delta & center))
                bits |= delta
            if bits != 0 and bits != full:
                label = 2 if bits & center else 0
                d = full - bits if label == 2 else bits
                for j0 in range(N):
                    saved[label, j0] += (d >> j0) & 1
        for j in range(count):
            t = touched[j]
            if seen[t] < coverage[t] or mask[t] == full:
                continue
            label = 3 if coverage[t] else 1
            d = full - mask[t] if label == 3 else mask[t]
            for j0 in range(N):
                saved[label, j0] += (d >> j0) & 1
        scale = max(limit, (hi - lo) * 0.46) if by_depth else limit
        for j in range(4):
            for e in range(N):
                result[h, j * N + e] = min(255, round(255.0 * saved[j, e] / scale))
        result[h, -2] = 1
        result[h, -1] = min(255, hi - lo)
    return result


def targets(
    key,
    curves,
    q,
    part,
    slots,
    pos,
    normal,
    radius=RADIUS,
    maximum=MAXMOVE,
    limit=LIMIT,
    by_depth=False,
):
    a = JOB["args"]
    gt, zones = archive.load(a.truth, key, True)
    gp = w.metric._Parts(gt)
    pp = w.metric._Parts(curves)
    rect = dict(st.mu.zone_windows(zones))
    bounds = np.zeros((len(slots), 2), np.int64)
    for h, slot in enumerate(pp.curves):
        if by_depth:
            sortable = np.lexsort((slot.pts[:, 1], slot.part))
            slot.pts = slot.pts[sortable]
            slot.order = np.argsort(slot.pts[:, 1], kind="stable")
            slot.ys = slot.pts[slot.order, 1]
        ix = np.flatnonzero(slots == h)
        sizes = np.bincount(slot.part, minlength=len(ix))
        bounds[ix, 1] = np.cumsum(sizes)
        bounds[ix, 0] = bounds[ix, 1] - sizes
    codes = (q[:, 1] // 1600).astype(np.int64) * 1000 + slots[part]
    order = codes.argsort(kind="stable")
    labels = np.zeros((len(q), LABELS), np.uint8)
    for ix in np.split(order, np.flatnonzero(np.diff(codes[order])) + 1):
        if not len(ix):
            continue
        win, s = divmod(codes[ix[0]], 1000)
        ya = win * w.W
        i = JOB["pairs"][key].get((ya, s), -1)
        if i < 0:
            continue
        g = w.metric._clip_window(gp.curves[i], rect[ya])
        g = g[g[:, 1].argsort(kind="stable")]
        old = pp.curves[s]
        labels[ix] = counterfactual(
            q,
            part,
            pos,
            normal,
            ix,
            old.pts,
            old.order,
            old.ys,
            bounds,
            g,
            rect[ya],
            radius,
            maximum,
            limit,
            by_depth,
        )
    return labels


def make(
    key,
    step=STEP,
    radius=RADIUS,
    maximum=MAXMOVE,
    limit=LIMIT,
    extra=None,
    grid=arc.lattice,
):
    a = JOB["args"]
    dest = a.dest / key
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "index.npy").exists():
        return len(np.load(dest / "index.npy"))
    curves = archive.load(a.source, key)
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    left, alpha, part, edges, dist = grid(p, lim, step)
    q = p[left] + (p[left + 1] - p[left]) * alpha[:, None]
    orient = nm.axes(p, left)
    pm, cc = [st.PixelMap(key, st.JOB["files"][k], (0, 0)).m for k in ("probs", "cnt")]
    with Image.open(st.JOB["paths"][key]) as im:
        pix = np.asarray(im.convert("RGB"))
    owner = history.ownership(p, lim, s, *pm.shape)
    mode = {"1": 0, "P": 85, "L": 85, "RGB": 170, "RGBA": 255}[st.JOB["modes"][key]]
    x = nm.rgb_profile(q, orient, edges, p, left, alpha, s, pix, pm, cc, owner, mode)
    del owner, pm, cc, pix
    if extra is not None:
        x = extra(a, key, x, q, orient)
    np.save(dest / "input.npy", contours.pad(x))
    del x
    if key in JOB["train"]:
        pos = dist[left] + alpha * (dist[left + 1] - dist[left])
        y = targets(key, curves, q, part, s, pos, orient, radius, maximum, limit)
        if (y[:, SEARCH:-2:N] > 0).any():
            raise ValueError("Zero translation changed the trace")
        np.save(dest / "target.npy", contours.pad(y))
    np.save(dest / "index.npy", left)
    return len(left)


def main(build=make, description=__doc__):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--jobs", type=int, default=24)
    split = p.add_mutually_exclusive_group()
    split.add_argument("--truth", type=Path)
    split.add_argument("--validation", action="store_true")
    p.add_argument("--pairs", type=Path)
    p.add_argument("--prior", type=Path)
    p.add_argument("--shard", nargs=2, type=int, default=[0, 1])
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    st.init("train" if a.truth or a.validation else "test")
    j, n = a.shard
    if not 0 <= j < n:
        raise ValueError("Invalid shard")
    keys = archive.ids(a.source)[j::n][: a.limit]
    JOB.update(args=a, train=set())
    if a.truth:
        fit = set(archive.development(a.source))
        pred = pd.read_parquet(a.pairs / "pred.parquet")
        pairs = {
            k: dict(zip(zip(g.ya, g.pi), g.gi))
            for k, g in pred.groupby("id")
            if k in fit
        }
        JOB.update(train=fit, pairs=pairs)
    keys.sort(key=lambda k: -(a.source / (k + ".npz")).stat().st_size)
    f = next((k for k in reversed(keys) if k in JOB["train"]), keys[-1])
    keys.remove(f)
    t = time.monotonic()
    total = build(f)
    print(f"Compiled {f} in {time.monotonic() - t:.1f}s")
    with w.fork().Pool(a.jobs) as pool:
        for i, m in enumerate(pool.imap_unordered(build, keys, chunksize=1), 2):
            total += m
            if i % 80 == 0 or i == len(keys) + 1:
                print(f"{i} wells {total} samples in {time.monotonic() - t:.1f}s")


if __name__ == "__main__":
    main()
