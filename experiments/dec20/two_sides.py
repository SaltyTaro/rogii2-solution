"""Recognize a scale transition from both borders and a compressed view of the track.

Training uses real image pixels only. The label supplies the two rows where
a pen crosses the page, the direction of the jump, and a separate signal
when that pen travels outside the printing scale. Candidate paths are never
included in the input channels.
"""

import argparse
import json
from pathlib import Path
import time
from zlib import crc32

import cv2
import numpy as np
from PIL import Image

import rim
import wells as w

JOB = {}
HEIGHT = 256
WIDTH = 96
STEP = 2
TILE = HEIGHT * STEP
LEVEL = 8
Image.MAX_IMAGE_PIXELS = None


def pixels(pix, left, right, start, h=TILE):
    x0, x1 = round(left), round(right)
    box = np.full((h, x1 - x0 + 48, 3), 255, np.uint8)
    lo = max(0, x0 - 24)
    hi = min(pix.shape[1], x1 + 24)
    u = max(0, start)
    v = min(pix.shape[0], start + h)
    if lo < hi and u < v:
        box[u - start : v - start, lo - x0 + 24 : hi - x0 + 24] = pix[u:v, lo:hi]
    data = np.empty((h // 2, WIDTH, 3), np.uint8)
    for i, region in enumerate((box[:, :64], box[:, 24:-24], box[:, -64:])):
        data[:, 32 * i : 32 * i + 32] = cv2.resize(
            region, (32, h // 2), interpolation=cv2.INTER_AREA
        )
    return data


def events(curves, zones):
    zones = np.array(zones).reshape(-1, 4)
    # A local column is shared by all pens on the same scale.
    groups = {}
    for parts in curves:
        q = np.concatenate(parts)
        x, y = q.T
        hits = [
            np.sum((x >= left_x) & (x <= r) & (y >= a) & (y <= b))
            for left_x, a, r, b in zones
        ]
        if max(hits) == 0:
            continue
        left_x, a, r, b = zones[int(np.argmax(hits))]
        left_x += 25.0
        r -= 25.0
        if r - left_x < 82.0 or b - a < 80.0:
            continue
        key = (left_x, r, a, b)
        group = groups.setdefault(key, [[] for _ in range(LEVEL)])
        for p in parts:
            if len(p) < 2:
                continue
            u, v = p.T
            if u.min() > left_x + 35 and u.max() < r - 35:
                continue
            dx, dy = np.diff(u), np.diff(v)
            sign = np.where(abs(dx) > 2.1 * abs(dy), np.sign(dx), 0)
            bounds = np.r_[0, np.flatnonzero(np.diff(sign)) + 1, len(sign)]
            i, j = bounds[:-1], bounds[1:]
            take = (
                (sign[i] != 0)
                & (abs(u[i] - u[j]) > 0.71 * (r - left_x))
                & (abs(v[i] - v[j]) < 13.0)
            )
            take &= (np.minimum(u[i], u[j]) < left_x + 0.21 * (r - left_x)) & (
                np.maximum(u[i], u[j]) > r - 0.21 * (r - left_x)
            )
            for h, k in zip(i[take], j[take]):
                yl, yr = (v[h], v[k]) if u[h] < u[k] else (v[k], v[h])
                group[0].append(yl)
                group[1].append(yr)
                group[2 if u[h] < u[k] else 3].append(0.5 * (yl + yr))
            for side, d in enumerate((left_x - u, u - r)):
                # Measurable continuation beyond the indicated print edge.
                c = np.flatnonzero((d[:-1] > 0) != (d[1:] > 0))
                if len(c):
                    e = np.r_[0, c + 1, len(d)]
                    hi = np.maximum.reduceat(d, e[:-1])
                    ids = c[(hi[:-1] > 3.0) | (hi[1:] > 3.0)]
                    group[4 + side].extend(
                        v[ids] + dy[ids] * d[ids] / (d[ids] - d[ids + 1])
                    )
                # Close approach to a border, whether or not the pen jumps.
                near = np.flatnonzero(abs(d) < 10.0)
                if len(near):
                    group[6 + side].extend(v[near])
    for key, values in groups.items():
        x, y = values[0], values[1]
        for k, times in enumerate(values):
            values[k] = np.sort(np.asarray(times, np.float32))
    return groups


def heatmap(bins, start):
    grid = start + 0.5 + 2 * np.arange(HEIGHT)
    ans = np.zeros((HEIGHT, LEVEL), np.float32)
    for j, y in enumerate(bins):
        if not len(y):
            continue
        idx = np.searchsorted(y, grid)
        dist = np.minimum(
            abs(grid - y[np.maximum(0, idx - 1)]),
            abs(grid - y[np.minimum(idx, len(y) - 1)]),
        )
        sigma = (2.0, 2.0, 2.9, 2.9, 3.2, 3.2, 5.0, 5.0)[j]
        ans[:, j] = np.exp(-0.5 * (dist / sigma) ** 2)
    return np.rint(ans * 255.0).astype(np.uint8)


def samples(groups, rng):
    cand = [[], [], [], []]
    for key, bins in groups.items():
        left_x, r, a, b = key
        if not any(len(s) for s in bins):
            continue
        shift = rng.integers(0, TILE)
        times = np.arange(int(a) - shift, int(b), TILE)
        ix = np.searchsorted(bins[0], times + TILE) - np.searchsorted(bins[0], times)
        over = sum(
            np.searchsorted(y, times + TILE) - np.searchsorted(y, times)
            for y in bins[4:6]
        )
        near = sum(
            np.searchsorted(y, times + TILE) - np.searchsorted(y, times)
            for y in bins[6:]
        )
        for start, n, m, k in zip(times, ix, over, near):
            g = 0 if n > 0 else (1 if m > 0 else (2 if k > 1 else 3))
            if g > 0 and min(start + TILE, b) - max(start, a) < 100:
                continue
            cand[g].append((key, start, n))
    out = []
    for items, maximum in zip(cand, (26, 11, 6, 3)):
        if not items:
            continue
        sel = rng.choice(len(items), size=min(len(items), maximum), replace=False)
        out.extend(items[i] for i in sel)
    return out


def process(task):
    b, key, cell, zone = task
    path = JOB["a"].dest / (key + ".npz")
    if path.is_file():
        with np.load(path) as z:
            meta = z["meta"]
        return len(meta), meta[:, -1].sum()
    rng = np.random.default_rng(crc32(key.encode()) + 20100)
    groups = events(w.metric._parse_curves(cell, ValueError, key), json.loads(zone))
    chosen = samples(groups, rng)
    if not chosen:
        return 0, 0
    data = np.empty((len(chosen), HEIGHT, WIDTH, 3), np.uint8)
    target = np.empty((len(chosen), HEIGHT, LEVEL), np.uint8)
    meta = np.empty((len(chosen), 6))
    with Image.open(w.DATA / ("train_images_b%02d" % b) / (key + ".tif")) as im:
        pix = np.asarray(im.convert("RGB"))
        mode = {"1": 0, "P": 1, "L": 1, "RGB": 2, "RGBA": 3}[im.mode]
    for i, (box, start, ns) in enumerate(chosen):
        left_x, r, top, bot = box
        # Most predicted edges are within two columns of their positions.
        # Include less certain cases without using the pen path as an input.
        sd = rng.choice([1.2, 2.8, 5.5], p=[0.6, 0.25, 0.15])
        dl, dr = np.clip(rng.normal(size=2) * sd, -12, 12)
        data[i] = pixels(pix, left_x + dl, r + dr, start)
        target[i] = heatmap(groups[box], start)
        meta[i] = b, mode, left_x + dl, r + dr, start, ns
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, x=data, y=target, meta=meta)
    path.with_suffix(".tmp").replace(path)
    return len(meta), meta[:, -1].sum()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--jobs", type=int, default=20)
    a = p.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(0)
    JOB.update(a=a)
    start = time.monotonic()
    nt = nj = 0
    with w.fork().Pool(a.jobs) as pool:
        for i, (n, j) in enumerate(
            pool.imap_unordered(process, rim.batches(), chunksize=1), 1
        ):
            nt += n
            nj += j
            if i % 300 == 0 or i == 5498:
                print(
                    f"{i} wells, {nt} tiles, {nj:.0f} lines, {time.monotonic() - start:.1f}s"
                )
    if i != 5498:
        raise ValueError(i)


if __name__ == "__main__":
    main()
