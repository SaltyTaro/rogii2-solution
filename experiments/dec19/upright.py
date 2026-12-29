"""Native-width features and annotation proximity for steep, grid-like traces.

Summarize small columns over 32 consecutive rows. This retains stroke
width, gaps, periodicity and ink changes in long stretches of a track.
"""

import argparse
from pathlib import Path
import time
from zlib import crc32

from numba import njit
import numpy as np
import pandas as pd

import bundle
import panels
import track_data
import wells as w
import wrap
import zonecut

STEP = 32
ROWS = 96
C = 14
JOB = {}


@njit(cache=True)
def context(im, left, start, height, width):
    h = height // STEP
    data = np.zeros((h, width, C), np.uint8)
    peaks = np.zeros((h, width), np.float32)
    for t in range(h):
        y0 = start + t * STEP
        lo = max(0, y0)
        hi = min(len(im), y0 + STEP)
        if hi <= lo:
            continue
        for j in range(max(0, -left), min(width, im.shape[1] - left)):
            x = left + j
            r = g = b = 0
            high = maxrun = run = edges = total = dark = sat = dim = strong = red = (
                blue
            ) = 0
            prev = 0
            for y in range(lo, hi):
                rr = np.int32(im[y, x, 0])
                gg = np.int32(im[y, x, 1])
                bb = np.int32(im[y, x, 2])
                v = 255 - min(rr, gg, bb)
                color = max(rr, gg, bb) - min(rr, gg, bb)
                red += max(0, rr - gg)
                blue += max(0, bb - gg)
                r += 255 - rr
                g += 255 - gg
                b += 255 - bb
                high = max(high, v)
                sat += color
                strong += v > 190
                dim += v > 46
                flag = int(v > 90)
                if flag:
                    run += 1
                    if run > maxrun:
                        maxrun = run
                else:
                    run = 0
                edges += int(flag != prev)
                prev = flag
                total += v
                dark += v * v
            m = total / STEP
            peaks[t, j] = m
            data[t, j, 0] = r // STEP
            data[t, j, 1] = g // STEP
            data[t, j, 2] = b // STEP
            data[t, j, 3] = sat // STEP
            data[t, j, 4] = high
            data[t, j, 5] = int(np.sqrt(max(0.0, dark / STEP - m * m)) * 2)
            data[t, j, 6] = int(255 * maxrun / STEP)
            data[t, j, 7] = int(255 * edges / STEP)
            data[t, j, 8] = int(255 * dim / STEP)
            data[t, j, 9] = int(255 * strong / STEP)
            data[t, j, 10] = red // STEP
            data[t, j, 11] = blue // STEP
        # Opposite peaks of the same grid at equal distances give a useful
        # indication of what is background even on monochrome scans.
        for j in range(4, width - 4):
            if peaks[t, j] < 15:
                continue
            num = 0
            val = 0.0
            a, b = j - 8, j + 8
            while a > 0 and b < width - 1 and j - a < 151:
                va, vb = peaks[t, a], peaks[t, b]
                if va < 21 or va < peaks[t, a - 1] or va <= peaks[t, a + 1]:
                    a -= 1
                    continue
                if vb < 21 or vb < peaks[t, b + 1] or vb <= peaks[t, b - 1]:
                    b += 1
                    continue
                d = j - a - (b - j)
                if abs(d) <= 1:
                    num += 1
                    delta = max(
                        abs(va - vb), abs(va - peaks[t, j]), abs(vb - peaks[t, j])
                    )
                    val += 1.0 / (1.0 + (delta / 45.0) ** 2)
                    a -= 1
                    b += 1
                elif d < 0:
                    a -= 1
                else:
                    b += 1
            data[t, j, 12] = min(255, 45 * num)
            data[t, j, 13] = min(255, int(64 * val))
    return data


@njit(cache=True)
def labels(grid, left, start, height, width, y0, y1):
    # For a vertical line through this cell, how often does a label run
    # within two or four pixels? Also mark slower paths in the wider view.
    h = height // STEP
    out = np.zeros((h, width, 4), np.uint8)
    for t in range(h):
        row = start + t * STEP
        lo = max(0, row, y0)
        hi = min(grid.shape[1], row + STEP, y1)
        if hi <= lo:
            continue
        a = np.zeros((width, 3), np.uint16)
        for s in range(len(grid)):
            if (
                not np.isfinite(grid[s, (lo + hi) // 2])
                and not np.isfinite(grid[s, lo])
                and not np.isfinite(grid[s, hi - 1])
            ):
                continue
            for y in range(lo, hi):
                x = grid[s, y] - left
                if not np.isfinite(x) or x < -8 or x > width + 8:
                    continue
                dx = abs(
                    grid[s, max(0, y - 64)] - grid[s, min(grid.shape[1] - 1, y + 64)]
                )
                for j in range(max(0, int(x) - 5), min(width, int(x) + 6)):
                    d = abs(x - j)
                    if d < 4.5:
                        a[j, 0] += 1
                        a[j, 1] += d <= 1.6
                        a[j, 2] += dx < 5.5
        for j in range(width):
            for k in range(3):
                out[t, j, k] = min(255, (a[j, k] * 255) // (hi - lo))
            out[t, j, 3] = int(255 * (hi - lo) / STEP)
    return out


def records(boxes, train, maximum, rng):
    for left, right, low, high, pl, pr in boxes:
        if right - left < 85 or right - left > 1510 or high - low < 750:
            continue
        if train:
            left += rng.normal(0, 1.4)
            right += rng.normal(0, 1.4)
        origin = int(round(left)) - 16
        r = int(round(right)) + 17
        width = ((r - origin + 15) // 16) * 16
        if train:
            starts = np.arange(
                int(low) // STEP,
                max(int(low) // STEP + 1, int(high) // STEP - ROWS + 1),
                dtype=int,
            )
            n = min(maximum, len(starts), max(1, int(np.ceil((high - low) / 2700))))
            if high - low < ROWS * STEP:
                starts[0] -= int(
                    rng.integers(max(1, (ROWS - int((high - low) / STEP))))
                )
            for b in sorted(rng.choice(starts, n, replace=False)):
                yield (
                    origin,
                    b * STEP,
                    width,
                    ROWS * STEP,
                    round(low),
                    round(high),
                    left,
                    right,
                    pl,
                    pr,
                )
        else:
            b = int(low) // STEP
            h = max(16, ((int(np.ceil(high / STEP)) - b + 15) // 16) * 16)
            yield (
                origin,
                b * STEP,
                width,
                h * STEP,
                round(low),
                round(high),
                left,
                right,
                pl,
                pr,
            )


def one(key):
    a = JOB["args"]
    path = a.out / (key + ".npz")
    if path.exists():
        with np.load(path) as d:
            return len(d["meta"]), path.stat().st_size
    train = a.mode == "train"
    if train:
        tag, cell, z = JOB["truth"][key]
        boxes = wrap.true_ranges(z)
    else:
        tag = "test" if a.mode == "test" else "b12"
        z = zonecut.Zone(key, "v1", tag)
        boxes = track_data.clean_ranges(wrap.net_ranges(z))
    rng = np.random.default_rng(a.seed + crc32(key.encode()))
    items = list(records(boxes, train, a.maximum, rng))
    if not items:
        return 0, 0
    im, x0, y0 = panels.fetch(key, tag)
    if train:
        q = w.metric._parse_curves(cell, ValueError, key)
        p, n, s = w.metric._flat(q)
        h = max(int(p[:, 1].max() + 2), max(r[5] for r in items) + 1)
        grid = bundle.raster(p, np.r_[0, np.cumsum(n)], s, h, len(q))
    feat = {}
    for i, (origin, b, width, height, lo, hi, *_) in enumerate(items):
        feat[f"x{i}"] = context(im, origin - x0, b - y0, height, width)
        if train:
            feat[f"y{i}"] = labels(grid, origin, b, height, width, lo, hi)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, meta=np.array(items), tag=tag, **feat)
    tmp.replace(path)
    return len(items), path.stat().st_size


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "validation", "test"])
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=18)
    p.add_argument("--seed", type=int, default=19394)
    p.add_argument("--maximum", type=int, default=4)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    start = time.monotonic()
    JOB.update(args=a)
    a.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(w.DATA / "kaggle_ds/train-zone/crops.csv", dtype={"id": str})
    if a.mode == "train":
        train = df[df.batch != "b12"]
        panels.JOB.update(crops={r.id: r for r in train.itertuples()})
        targets = {}
        for i in range(1, 12):
            b = f"b{i:02d}"
            d = pd.read_csv(w.DATA / f"train_curves_{b}.csv", dtype={"id": str})
            targets.update({r.id: (b, r.curves, r.zone) for r in d.itertuples()})
        JOB.update(truth=targets)
        keys = sorted(targets)
    elif a.mode == "validation":
        keys = sorted(df[df.batch == "b12"].id)
    else:
        keys = sorted(pd.read_csv(w.DATA / "sample_submission.csv", dtype=str).id)
    keys = keys[: a.limit]
    n, total = one(keys[0])
    print(
        f"{a.mode} {len(keys)} wells first {n} blocks {time.monotonic() - start:.1f}s"
    )
    with w.fork().Pool(a.jobs) as pool:
        for j, (k, size) in enumerate(
            pool.imap_unordered(one, keys[1:], chunksize=1), 2
        ):
            n += k
            total += size
            if j % 200 == 0 or j == len(keys):
                print(
                    f"{j} wells {n} blocks {total / 2**30:.2f} GiB {time.monotonic() - start:.1f}s"
                )


if __name__ == "__main__":
    main()
