"""Observe the path at equal distances along its length, including long straight strokes.

The first two fields in each record identify the original segment and
the distance of the centre from its starting vertex. All displacements
are in physical pixels. No information about the labels enters the grid.
"""

import argparse
from pathlib import Path
import time

from numba import njit
import numpy as np
import pandas as pd
from PIL import Image

import archive
import contours as c
import history
import strips as st
import wells as w

STEP = 8.0
G, C, SPAN = history.G, history.C, history.SPAN
JOB = {}


@njit(cache=True)
def lattice(p, lim, step=STEP):
    lengths = np.zeros(len(p))
    capacity = 0
    for a, b in zip(lim[:-1], lim[1:]):
        for j in range(a + 1, b):
            lengths[j] = lengths[j - 1] + np.hypot(
                p[j, 0] - p[j - 1, 0], p[j, 1] - p[j - 1, 1]
            )
        capacity += 1 + int(lengths[b - 1] / step)
    prev = np.empty(capacity, np.int32)
    alpha = np.empty(capacity, np.float64)
    group = np.empty(capacity, np.int32)
    edges = np.zeros(len(lim), np.int64)
    n = 0
    for part in range(len(lim) - 1):
        a, b = lim[part : part + 2]
        low = p[a, 1]
        high = p[b - 1, 1]
        j = a
        end = lengths[b - 1]
        d = step / 2
        if high - low > 80:
            while d < end:
                while j + 1 < b and lengths[j + 1] <= d:
                    j += 1
                if j + 1 >= b:
                    break
                f = (d - lengths[j]) / (lengths[j + 1] - lengths[j])
                y = p[j, 1] + f * (p[j + 1, 1] - p[j, 1])
                ya = np.floor(y / 1600.0) * 1600
                if (
                    ya + 5 <= y <= ya + 1595
                    and min(high, ya + 1600) - max(low, ya) > 80
                ):
                    prev[n], alpha[n], group[n] = j, f, part
                    n += 1
                d += step
        edges[part + 1] = n
    return prev[:n], alpha[:n], group[:n], edges, lengths


@njit(cache=True)
def profiles(q, edges, p, left, owners, fraction, pix, pm, cnt, mask, mode):
    """Two orthogonal image profiles plus the geometry on either side."""
    data = np.zeros((len(q), history.WIDTH), np.uint8)
    h, wd = pm.shape
    for part in range(len(edges) - 1):
        first, end = edges[part : part + 2]
        uid = owners[part] + 1
        for j in range(first, end):
            x, y = q[j]
            col, row = int(round(x)), int(round(y))
            r = data[j]
            r[0] = 255
            r[1] = mode
            r[2] = st.cap(128 + 240 * (x - col))
            r[3] = st.cap(128 + 240 * (y - row))
            for m, step in enumerate((-12, -5, -2, -1, 1, 2, 5, 12)):
                k = max(first, min(end - 1, j + step))
                scale = 14 / abs(step) ** 0.7
                r[4 + m] = st.cap(128 + scale * (q[k, 0] - x))
                r[12 + m] = st.cap(128 + scale * (q[k, 1] - y))
            r[20] = st.cap(14 * (j - first))
            r[21] = st.cap(14 * (end - j - 1))
            r[22] = st.cap(4 * (y - q[first, 1]))
            r[23] = st.cap(4 * (q[end - 1, 1] - y))
            # Deviations from the surrounding chords, independent of orientation.
            for m, step in enumerate((-5, -2, -1, 0, 1, 2, 5)):
                k = max(first, min(end - 1, j + step))
                a = left[k]
                dx, dy = p[a + 1, 0] - p[a, 0], p[a + 1, 1] - p[a, 1]
                length = np.hypot(dx, dy)
                off = min(fraction[k], 1 - fraction[k])
                r[24 + m] = st.cap(128 + 238 * dx * (0.5 - fraction[k]) / (1 + length))
                r[31 + m] = st.cap(128 + 238 * dy * (0.5 - fraction[k]) / (1 + length))
                if step == 0:
                    r[38] = st.cap(128 + 12 * dx * (0.5 - fraction[k]))
                    r[39] = st.cap(65 * np.log1p(length * off))
            for u in range(2):
                for z in range(SPAN):
                    a = col + (z - c.R if u == 0 else 0)
                    b = row + (z - c.R if u == 1 else 0)
                    if a < 0 or a >= wd or b < 0 or b >= h:
                        continue
                    off = G + u * C * SPAN + z
                    for k in range(3):
                        r[off + k * SPAN] = pix[b, a, k]
                    r[off + 3 * SPAN] = pm[b, a]
                    r[off + 7 * SPAN] = st.cap(cnt[b, a] * 75.0)
                    for d in range(-3, 4):
                        i = max(0, min(wd - 1, a + (d if u else 0)))
                        k = max(0, min(h - 1, b + (d if not u else 0)))
                        if d in (-3, 3):
                            n = int(d > 0)
                            r[off + (4 + n) * SPAN] = pm[k, i]
                            t = (
                                int(pix[k, i, 0])
                                + int(pix[k, i, 1])
                                + int(pix[k, i, 2])
                            )
                            r[off + (9 + n) * SPAN] = t // 3
                        v = mask[k, i]
                        if v:
                            pos = off + (6 if v == uid else 8) * SPAN
                            r[pos] = max(r[pos], 255 - 62 * abs(d))
                    # Alignment with the long segment through this point.
                    if u == 0:
                        ax = p[left[j], 0]
                        bx = p[left[j] + 1, 0]
                        v = a
                    else:
                        ax = p[left[j], 1]
                        bx = p[left[j] + 1, 1]
                        v = b
                    if min(ax, bx) - 0.5 <= v <= max(ax, bx) + 0.5:
                        r[off + 11 * SPAN] = 255
    return data


def make(key):
    a = JOB["args"]
    f = a.dest / key
    f.mkdir(exist_ok=True, parents=True)
    if (f / "index.npy").exists():
        return len(np.load(f / "index.npy", mmap_mode="r"))
    curves = archive.load(a.source, key)
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, np.cumsum(n)]
    left, alpha, part, edges, _ = lattice(p, lim)
    q = p[left] + (p[left + 1] - p[left]) * alpha[:, None]
    mode = {"1": 0, "P": 85, "L": 85, "RGB": 170, "RGBA": 255}[st.JOB["modes"][key]]
    files = st.JOB["files"]
    pm, cnt = [st.PixelMap(key, files[k], (0, 0)).m for k in ("probs", "cnt")]
    with Image.open(st.JOB["paths"][key]) as pic:
        pix = np.asarray(pic.convert("RGB"))
    if pix.shape[:2] != pm.shape or pm.shape != cnt.shape:
        raise ValueError("Mismatched dimensions")
    mask = history.ownership(p, lim, s, *pm.shape)
    x = profiles(q, edges, p, left, s, alpha, pix, pm, cnt, mask, mode)
    del mask, pm, cnt, pix
    if key in JOB["train"]:
        y = c.training_labels(
            key, curves, q, s[part], np.arange(len(q), dtype=np.int32)
        )
        np.save(f / "target.npy", c.pad(y))
    np.save(f / "input.npy", c.pad(x))
    np.save(f / "index.npy", left)
    return len(left)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--jobs", type=int, default=23)
    parser.add_argument("--shard", type=int, nargs=2, default=(0, 1))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--test", action="store_true")
    group.add_argument("--pairs", type=Path)
    a = parser.parse_args()
    start = time.monotonic()
    st.init("test" if a.test else "train")
    JOB.update(args=a, train=set())
    if a.pairs:
        dev = set(archive.development(a.source))
        df = pd.read_parquet(a.pairs / "pred.parquet")
        pairs = {
            k: dict(zip(zip(q.ya, q.pi), q.gi)) for k, q in df.groupby("id") if k in dev
        }
        c.JOB.update(truth=w.truth().loc[sorted(dev)], pairs=pairs)
        JOB.update(train=dev)
    i, n = a.shard
    if not 0 <= i < n:
        parser.error("Bad shard")
    keys = archive.ids(a.source)[i::n]
    keys.sort(key=lambda k: -(a.source / (k + ".npz")).stat().st_size)
    first = next((k for k in reversed(keys) if k in JOB["train"]), keys[-1])
    total = make(first)
    keys.remove(first)
    print(f"First well {first} after {time.monotonic() - start:.1f}s")
    with w.fork().Pool(a.jobs) as pool:
        for j, u in enumerate(pool.imap_unordered(make, keys, chunksize=1), 2):
            total += u
            if j % 50 == 0 or j == len(keys) + 1:
                print(
                    f"{j} wells {total:,} positions in {time.monotonic() - start:.1f}s"
                )


if __name__ == "__main__":
    main()
