"""Depth profiles of the printed inks across the full width of the scan.

Every window keeps one feature vector per pair of scan columns. The
features describe ink density, colour, vertical and horizontal persistence
and the presence of broken or isolated ink. No decoded traces are needed.
"""

import argparse
import json
from pathlib import Path
import time

from numba import njit
import numpy as np
import pandas as pd
from PIL import Image

import wells as w

Image.MAX_IMAGE_PIXELS = None
C = 40
DEPTH = 1600
SUB = 4
JOB = {}


@njit(cache=True)
def colour(p):
    r = int(p[0]) * 1.0
    g = int(p[1]) * 1.0
    b = int(p[2]) * 1.0
    u, v = max(r, g, b), min(r, g, b)
    if u - v < 34:
        if u > 232:
            return 0
        if u > 155:
            return 1
        if u > 72:
            return 2
        return 3
    if r == u:
        if b > u - 44:
            return 7
        if g > u - 44:
            return 8
        return 4 if g < b + 46 else 10
    if b == u:
        if g > u - 44:
            return 9
        if r > u - 44:
            return 7
        return 5 if r < g + 40 else 11
    if b > u - 44:
        return 9
    if r > u - 44:
        return 8
    return 6


@njit(cache=True)
def features(im, mode):
    h, width = im.shape[:2]
    n = (h + DEPTH - 1) // DEPTH
    side = (width + 1) // 2
    out = np.zeros((n, side, C), np.uint8)
    ink = np.zeros((5, width + 8), np.uint8)
    total = np.zeros((side, C), np.int32)
    for k in range(n):
        total[:] = 0
        lo = k * DEPTH
        hi = min(h, lo + DEPTH)
        steps = 0
        for y in range(lo + 1, hi, SUB):
            steps += 1
            for i, dy in enumerate((-6, -1, 0, 1, 6)):
                u = max(0, min(h - 1, y + dy))
                for x in range(width):
                    ink[i, x + 4] = colour(im[u, x])
            for x in range(width):
                j = x + 4
                u = ink[2, j]
                b = total[x // 2]
                if not u:
                    continue
                b[u] += 1
                if u == 1:
                    continue
                b[12] += 1
                vertical = int(ink[1, j] == u) + int(ink[3, j] == u)
                long = int(ink[0, j] == u) + int(ink[4, j] == u)
                horiz = int(ink[2, j - 1] == u) + int(ink[2, j + 1] == u)
                wide = int(ink[2, j - 4] == u) + int(ink[2, j + 4] == u)
                b[13 + vertical] += 1
                b[16 + long] += 1
                b[19 + horiz] += 1
                b[22 + wide] += 1
                b[25] += long == 2 and wide == 0
                b[26] += wide == 2 and long == 0
                b[27] += horiz + vertical == 0
                b[28] += horiz >= 1 and vertical >= 1
                b[29] += ink[1, j - 1] == u or ink[1, j + 1] == u
                b[30] += ink[3, j - 1] == u or ink[3, j + 1] == u
                b[31] += u >= 4
                b[32] += u >= 4 and long == 0 and wide == 0
                b[33] += u >= 4 and long == 2
                b[34] += u >= 4 and wide == 2
                b[35] += u <= 3 and long == 0 and wide == 0
                b[36] += u <= 3 and long == 2
                b[37] += u <= 3 and wide == 2
        for x in range(side):
            for j in range(1, C - 2):
                out[k, x, j] = min(
                    255, int(255.0 * np.sqrt(total[x, j] / max(1, steps * 2)))
                )
            out[k, x, 0] = 255
            out[k, x, -2] = mode
            out[k, x, -1] = min(255, width // 10)
    return out


def targets(zones, windows, width):
    # Supervise only depths on which the annotator worked. Training uses
    # track interiors before and after expansion by the scoring margin.
    x = np.arange(width) * 2.0 + 0.5
    out = np.zeros((windows, width, 6), np.uint8)
    for k in range(windows):
        a, b = k * DEPTH, (k + 1) * DEPTH
        hits = np.zeros((width, 5), np.float32)
        spans = np.zeros(DEPTH, bool)
        for left, top, right, bottom in zones:
            y1, y2 = max(int(round(top)), a), min(int(round(bottom)), b)
            if y2 <= y1:
                continue
            weight = y2 - y1
            spans[y1 - a : y2 - a] = True
            lo, hi = left + 25, right - 25
            hits[:, 0] += weight * ((x >= lo) & (x < hi))
            hits[:, 1] += weight * ((x >= left) & (x < right))
            hits[:, 2] += weight * np.exp(-0.5 * ((x - lo) / 3.0) ** 2)
            hits[:, 3] += weight * np.exp(-0.5 * ((x - hi) / 3.0) ** 2)
            hits[:, 4] += weight * ((x >= lo) & (x < hi)) * min(1, (hi - lo) / 600.0)
        total = spans.sum()
        if total:
            out[k, :, :5] = np.clip(hits * (255.0 / total), 0.0, 255.0).round()
            out[k, :, 5] = round(255.0 * total / DEPTH)
    return out


def one(item):
    key, path, box = item
    out = JOB["dest"] / (key + ".npz")
    if out.exists():
        with np.load(out) as d:
            return len(d["x"])
    with Image.open(path) as im:
        mode = {"1": 0, "P": 70, "L": 125, "RGB": 185, "RGBA": 255}[im.mode]
        pix = np.asarray(im.convert("RGB"))
    r = features(pix, mode)
    data = {"x": r}
    if box is not None:
        data["y"] = targets(json.loads(box), *r.shape[:2])
    tmp = out.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **data)
    tmp.replace(out)
    return len(r)


def samples(split):
    if split == "train":
        for j in range(1, 12):
            t = f"b{j:02d}"
            table = pd.read_csv(
                w.DATA / f"train_curves_{t}.csv", usecols=["id", "zone"], dtype=str
            )
            for row in table.itertuples():
                yield row.id, w.DATA / f"train_images_{t}" / (row.id + ".tif"), row.zone
    else:
        dirs = (
            ["test_images_01", "test_images_02"]
            if split == "test"
            else ["train_images_b12"]
        )
        for d in dirs:
            for f in sorted((w.DATA / d).glob("*.tif")):
                yield f.stem, f, None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["train", "val", "test"])
    p.add_argument("dest", type=Path)
    p.add_argument("--jobs", type=int, default=22)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    start = time.monotonic()
    a.dest.mkdir(exist_ok=True, parents=True)
    JOB.update(dest=a.dest)
    features(np.zeros((16, 8, 3), np.uint8), 0)
    n = 0
    with w.fork().Pool(a.jobs) as pool:
        items = samples(a.split)
        if a.limit:
            from itertools import islice

            items = islice(items, a.limit)
        for i, m in enumerate(pool.imap_unordered(one, items, chunksize=1), 1):
            n += m
            if i == 1 or i % 300 == 0:
                print(f"{i} scans, {n} windows in {time.monotonic() - start:.1f}s")
    print(f"{i} files, {n} windows in {time.monotonic() - start:.1f}s")
