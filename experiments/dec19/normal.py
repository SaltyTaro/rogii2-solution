"""Measure local evidence perpendicular to the path.

Samples are spaced along the stroke. The second coverage label retains
support from a different branch that would stay in place during a local
move. A third label uses a tighter radius to sharpen the localization.
"""

import argparse
from pathlib import Path
import time
import numpy as np
from numba import njit
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

import arc
import archive
import contours
import history
from experiments.dec17 import strips as st
import wells as w

STEP = 5.0
SEARCH = 8
DELTA = 0.75
N = 2 * SEARCH + 1
B = 10
SPAN = 2 * B + 1
C, G = 10, 36
WIDTH = C * SPAN + G
LABELS = N * 4 + 2
SEQ = 384
JOB = {}


@njit(cache=True)
def axes(p, left):
    out = np.zeros((len(left), 2))
    for j, i in enumerate(left):
        dx = p[i + 1, 0] - p[i, 0]
        dy = p[i + 1, 1] - p[i, 1]
        r = np.hypot(dx, dy)
        if r < 1.0e-8:
            raise ValueError("Empty source segment")
        out[j, 0] = dy / r
        out[j, 1] = -dx / r
    return out


@njit(cache=True)
def rgb_profile(
    q, direction, edges, p, left, fraction, slots, pix, prob, cnt, mask, mode
):
    h, wd = prob.shape
    data = np.zeros((len(q), WIDTH), np.uint8)
    for part in range(len(edges) - 1):
        first, end = edges[part], edges[part + 1]
        owner = slots[part] + 1
        for j in range(first, end):
            x, y = q[j]
            vx, vy = direction[j]
            i = left[j]
            r = data[j]
            r[0] = 255
            r[1] = mode
            r[2] = st.cap(127.5 + 250 * (x - round(x)))
            r[3] = st.cap(127.5 + 250 * (y - round(y)))
            r[4] = st.cap(127.5 + 126 * vx)
            r[5] = st.cap(127.5 + 126 * vy)
            r[6] = st.cap(255 * fraction[j])
            r[7] = st.cap(
                50 * np.log1p(np.hypot(p[i + 1, 0] - p[i, 0], p[i + 1, 1] - p[i, 1]))
            )
            for k, t in enumerate((-7, -3, -2, -1, 1, 2, 3, 7)):
                b = min(end - 1, max(first, j + t))
                dx = q[b, 0] - x
                dy = q[b, 1] - y
                r[8 + k] = st.cap(127.5 + 24 * (vx * dx + vy * dy) / abs(t) ** 0.64)
                r[16 + k] = st.cap(127.5 + 24 * (vx * dy - vy * dx) / abs(t))
                r[24 + k] = st.cap(
                    127.5 + 125 * (direction[b, 0] * vx + direction[b, 1] * vy)
                )
            r[32] = st.cap((j - first) * 16)
            r[33] = st.cap((end - j - 1) * 16)
            r[34] = st.cap((y - q[first, 1]) * 4)
            r[35] = st.cap((q[end - 1, 1] - y) * 4)
            for a in range(SPAN):
                k = G + a * C
                ox = max(0.0, min(wd - 1.001, x + vx * (a - B)))
                oy = max(0.0, min(h - 1.001, y + vy * (a - B)))
                cx, cy = int(ox), int(oy)
                red = green = blue = pm = cc = 0.0
                for u in (0, 1):
                    for v in (0, 1):
                        col, row = cx + u, cy + v
                        weight = (1.0 - abs(ox - col)) * (1.0 - abs(oy - row))
                        red += weight * pix[row, col, 0]
                        green += weight * pix[row, col, 1]
                        blue += weight * pix[row, col, 2]
                        pm += weight * prob[row, col]
                        cc += weight * cnt[row, col]
                r[k] = st.cap(red)
                r[k + 1] = st.cap(green)
                r[k + 2] = st.cap(blue)
                r[k + 3] = st.cap(pm)
                r[k + 4] = st.cap(86 * cc)
                dark = 255.0
                for b in (-1, 0, 1):
                    col = min(wd - 1, max(0, round(ox - 2.0 * vy * b)))
                    row = min(h - 1, max(0, round(oy + 2.0 * vx * b)))
                    dark = min(
                        dark, pix[row, col, 0], pix[row, col, 1], pix[row, col, 2]
                    )
                    if b != 0:
                        r[k + (8 if b == -1 else 9)] = prob[row, col]
                    if mask[row, col]:
                        m = k + (6 if mask[row, col] == owner else 7)
                        r[m] = max(r[m], 255 - 80 * abs(b))
                r[k + 5] = int(dark)
    return data


@njit(cache=True)
def interval(a, b, r):
    if abs(b) > r + 1.0e-9:
        return 0
    half = np.sqrt(max(0.0, r * r + 1.0e-8 - b * b))
    lo = max(0, int(np.ceil((a - half) / DELTA)) + SEARCH)
    hi = min(N - 1, int(np.floor((a + half) / DELTA)) + SEARCH)
    return (1 << (hi + 1)) - (1 << lo) if lo <= hi else 0


@njit(cache=True)
def tally(acc, q, other, owner, orient, part, rec):
    start = 0
    for j in range(len(q)):
        x, y = q[j]
        while start < len(other) and other[start, 1] < y - 10.00001:
            start += 1
        if rec:
            best = 100.00001
            dest = -1
            for k in range(start, len(other)):
                dy = other[k, 1] - y
                if dy > 10.00001:
                    break
                dx = other[k, 0] - x
                d = dx * dx + dy * dy
                if d < best:
                    dest = owner[k]
                    best = d
            if dest < 0:
                continue
        else:
            dest = owner[j]
        n, m = orient[dest]
        sign = -1 if rec else 1
        main = aux = 0
        for k in range(start, len(other)):
            dx = other[k, 0] - x
            dy = other[k, 1] - y
            if dy > 10.00001:
                break
            if abs(dx) > 10.00001:
                continue
            a = sign * (n * dx + m * dy)
            b = n * dy - m * dx
            bits = interval(a, b, 4.0)
            main |= bits
            if not rec:
                aux |= interval(a, b, 2.65)
            elif abs(owner[k] - dest) <= 3 and part[owner[k]] == part[dest]:
                aux |= bits
            elif (bits >> SEARCH) & 1:
                aux = (1 << N) - 1
        idx = int(rec)
        acc[dest, -2 + idx] += 1
        for u in range(N):
            acc[dest, idx * N + u] += (main >> u) & 1
            acc[dest, (idx + 2) * N + u] += (aux >> u) & 1


def labels(key, curves, q, owner, orient, part):
    a = JOB["a"]
    truth, zones = archive.load(a.truth, key, True)
    gp = w.metric._Parts(truth)
    pp = w.metric._Parts(curves)
    z = dict(st.mu.zone_windows(zones))
    pairs = JOB["pairs"].get(key, {})
    acc = np.zeros((len(q), LABELS), np.int32)
    code = (q[:, 1] // w.W).astype(np.int64) * 1000 + owner
    order = code.argsort(kind="stable")
    for ix in np.split(order, np.flatnonzero(np.diff(code[order])) + 1):
        if not len(ix):
            continue
        win, slot = divmod(code[ix[0]], 1000)
        ya = win * w.W
        gid = pairs.get((ya, slot), -1)
        if gid < 0:
            continue
        g = w.metric._clip_window(gp.curves[gid], z[ya])
        p = w.metric._clip_window(pp.curves[slot], z[ya])
        g, p = g[g[:, 1].argsort()], p[p[:, 1].argsort()]
        near = ix[cKDTree(q[ix], balanced_tree=False, compact_nodes=False).query(p)[1]]
        tally(acc, p, g, near, orient, part, False)
        tally(acc, g, p, near, orient, part, True)
    y = np.empty_like(acc, dtype=np.uint8)
    for k in range(4):
        sl = slice(k * N, (k + 1) * N)
        den = acc[:, (k % 2) - 2].clip(1)
        y[:, sl] = np.rint(acc[:, sl] * (255.0 / den)[:, None])
    y[:, -2:] = acc[:, -2:].clip(0, 255)
    return y


def make(key):
    a = JOB["a"]
    dest = a.dest / key
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "index.npy").is_file():
        return len(np.load(dest / "index.npy"))
    curves = archive.load(a.source, key)
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    left, alpha, part, edges, _ = arc.lattice(p, lim, STEP)
    q = p[left] + (p[left + 1] - p[left]) * alpha[:, None]
    direction = axes(p, left)
    prob, cnt = [
        st.PixelMap(key, st.JOB["files"][k], (0, 0)).m for k in ("probs", "cnt")
    ]
    with Image.open(st.JOB["paths"][key]) as im:
        pix = np.asarray(im.convert("RGB"))
    mask = history.ownership(p, lim, s, *prob.shape)
    mode = {"1": 0, "P": 85, "L": 85, "RGB": 170, "RGBA": 255}[st.JOB["modes"][key]]
    x = rgb_profile(q, direction, edges, p, left, alpha, s, pix, prob, cnt, mask, mode)
    del mask, prob, cnt, pix
    np.save(dest / "input.npy", contours.pad(x))
    del x
    if key in JOB["train"]:
        y = labels(key, curves, q, s[part], direction, part)
        np.save(dest / "target.npy", contours.pad(y))
    np.save(dest / "index.npy", left)
    return len(q)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--jobs", type=int, default=24)
    split = p.add_mutually_exclusive_group()
    split.add_argument("--truth", type=Path)
    split.add_argument("--validation", action="store_true")
    p.add_argument("--pairs", type=Path)
    p.add_argument("--shard", nargs=2, type=int, default=[0, 1])
    a = p.parse_args()
    st.init("train" if a.truth or a.validation else "test")
    j, n = a.shard
    if not 0 <= j < n:
        raise ValueError("Bad shard")
    keys = archive.ids(a.source)[j::n]
    JOB.update(a=a, train=set())
    if a.truth:
        fit = set(archive.development(a.source))
        pair = pd.read_parquet(a.pairs / "pred.parquet")
        d = {
            k: dict(zip(zip(g.ya, g.pi), g.gi))
            for k, g in pair.groupby("id")
            if k in fit
        }
        JOB.update(train=fit, pairs=d)
    keys.sort(key=lambda k: -(a.source / (k + ".npz")).stat().st_size)
    t = time.monotonic()
    first = next((k for k in reversed(keys) if k in JOB["train"]), keys[-1])
    keys.remove(first)
    total = make(first)
    print(f"Compiled in {time.monotonic() - t:.1f}s")
    with w.fork().Pool(a.jobs) as pool:
        for i, n in enumerate(pool.imap_unordered(make, keys, chunksize=1), 2):
            total += n
            if i % 100 == 0 or i == len(keys) + 1:
                print(f"{i} wells {total} samples in {time.monotonic() - t:.1f}s")


if __name__ == "__main__":
    main()
