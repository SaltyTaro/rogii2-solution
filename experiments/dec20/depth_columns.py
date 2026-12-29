"""Look for nearly vertical strokes across full-resolution scan columns.

Summarize two columns and 200 rows at a time. Preserve colour, dash length,
isolation, repeated strokes, width, and modest deviations from vertical.
The supervision uses only b01 to b11. Empty space outside annotated tracks
has no loss. The validation and test inputs need only the original TIFFs.
"""

import argparse
import json
from pathlib import Path
import time
from zlib import crc32

from numba import njit
import numpy as np
import pandas as pd
from PIL import Image

from columns import colour
import track_data
import wells as w

Image.MAX_IMAGE_PIXELS = None
JOB = {}
H = 200
C = 24
BLOCK = 32
MODES = {"1": 15, "P": 65, "L": 110, "RGB": 180, "RGBA": 255}


@njit(cache=True)
def measure(im, start, n, mode):
    h, width = im.shape[:2]
    wid = (width + 1) // 2
    feat = np.zeros((n, wid, C), np.uint8)
    strip = np.zeros((H, width + 10), np.uint8)
    totals = np.zeros((wid, C), np.int32)
    for f in range(n):
        a = H * (f + start)
        b = min(h, a + H)
        if a >= h:
            break
        totals[:] = 0
        for i in range(b - a):
            for j in range(width):
                strip[i, j + 5] = colour(im[i + a, j])
        for i in range(b - a):
            for j in range(width):
                x = j + 5
                ink = strip[i, x]
                if ink == 0:
                    continue
                q = totals[j // 2]
                q[ink] += 1
                if ink == 1:
                    continue
                here = 0
                if i > 0 and strip[i - 1, x] == ink:
                    here += 1
                if i + 1 < b - a and strip[i + 1, x] == ink:
                    here += 1
                q[12 + here] += 1
                wide = strip[i, x - 2] == ink or strip[i, x + 2] == ink
                across = strip[i, x - 5] == ink or strip[i, x + 5] == ink
                q[15] += not wide and not across
                q[16] += across and wide
                q[17] += here == 2 and not wide
                q[18] += here < 2 and (strip[i, x - 1] == ink or strip[i, x + 1] == ink)
                for k, delta in enumerate((5, 12, 23)):
                    z = i + delta if i + delta < b - a else i - delta
                    if z >= 0 and strip[z, x] == ink:
                        q[19 + k] += 1
        for j in range(wid):
            feat[f, j, 0] = 255
            for k in range(1, 22):
                feat[f, j, k] = min(
                    255, int(255 * np.sqrt(totals[j, k] / (2.0 * (b - a))))
                )
            feat[f, j, 22] = mode
            feat[f, j, 23] = min(width // 10, 255)
    return feat


@njit(cache=True)
def labels(grid, zones, start, n, wid):
    out = np.zeros((n, wid, 4), np.uint8)
    tick = H // 8
    for f in range(n):
        lo = (start + f) * H
        begin = (start + f) * tick
        end = min(begin + tick, grid.shape[1])
        if begin >= end:
            continue
        for lft, top, rgt, bot in zones:
            if bot < lo + H / 2 or top > lo + H / 2:
                continue
            for j in range(max(0, int((lft + 1) / 2)), min(wid, int((rgt + 1) / 2))):
                out[f, j, 0] = 255
        mass = np.zeros((wid, 3), np.float32)
        for s in range(grid.shape[0]):
            for i in range(begin, end):
                u = grid[s, i]
                if u < 0:
                    continue
                for j in range(max(0, int(u / 2) - 6), min(wid, int(u / 2) + 7)):
                    dist = abs(j * 2 + 0.5 - u)
                    mass[j, 0] += np.exp(-0.5 * (dist / 2.0) ** 2)
                    mass[j, 1] += dist < 4.0
                    mass[j, 2] += np.exp(-0.5 * (dist / 6.0) ** 2)
        for j in range(wid):
            for k in range(3):
                out[f, j, 1 + k] = min(255, round(255.0 * mass[j, k] / (end - begin)))
    return out


def pieces(key, n, zones):
    if n <= BLOCK:
        return [0]
    rng = np.random.default_rng(200232 + crc32(key.encode()))
    offset = int(rng.integers(0, BLOCK // 2)) if n > 1.5 * BLOCK else 0
    slides = list(range(offset, n - BLOCK + 1, BLOCK))
    if not slides or slides[-1] + BLOCK < n - 5:
        slides.append(n - BLOCK)
    keep = [
        i
        for i in slides
        if np.any((zones[:, 1] < (i + BLOCK) * H) & (zones[:, 3] > i * H))
    ]
    if len(keep) > 3:
        keep = sorted(rng.choice(keep, 3, replace=False).tolist())
    return keep or [0]


def one(key):
    path = JOB["dest"] / (key + ".npz")
    if path.exists():
        with np.load(path) as data:
            return int(data["size"])
    batch, cell, zone = JOB["samples"][key]
    if batch == "test":
        file = w.DATA / "test_images_01" / (key + ".tif")
        if not file.exists():
            file = w.DATA / "test_images_02" / file.name
    else:
        file = w.DATA / f"train_images_{batch}" / (key + ".tif")
    with Image.open(file) as im:
        mode = MODES[im.mode]
        rgb = np.asarray(im.convert("RGB"))
    h, width = rgb.shape[:2]
    n = (h + H - 1) // H
    if zone is None:
        raw = measure(rgb, 0, n, mode)
        data = dict(x=raw, size=n, dimensions=[h, width])
    else:
        zones = np.asarray(json.loads(zone), np.float32).reshape(-1, 4)
        grid = track_data.chart(w.metric._parse_curves(cell, ValueError, key), h)
        ids = pieces(key, n, zones)
        samples = []
        for i in ids:
            feats = measure(rgb, i, BLOCK, mode)
            mask = labels(grid, zones, i, BLOCK, (width + 1) // 2)
            samples.append(np.concatenate([feats, mask], axis=2))
        data = dict(x=np.asarray(samples), size=len(ids) * BLOCK)
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, **data)
    temp.replace(path)
    return int(data["size"])


def roster(split):
    samples = {}
    if split == "train":
        for i in range(1, 12):
            batch = f"b{i:02d}"
            df = pd.read_csv(w.DATA / f"train_curves_{batch}.csv", dtype={"id": str})
            samples.update({r.id: (batch, r.curves, r.zone) for r in df.itertuples()})
    else:
        ids = (
            w.truth().index
            if split == "b12"
            else pd.read_csv(w.DATA / "test_modes.csv", dtype=str).id
        )
        samples.update({key: (split, None, None) for key in ids})
    return samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["train", "b12", "test"])
    p.add_argument("dest", type=Path)
    p.add_argument("--jobs", type=int, default=17)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    a.dest.mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    samples = roster(a.split)
    keys = sorted(samples)[: a.limit]
    JOB.update(dest=a.dest, samples=samples)
    total = one(keys[0])
    print(f"first input ready in {time.monotonic() - t:.1f}s")
    with w.fork().Pool(a.jobs, maxtasksperchild=64) as pool:
        for j, v in enumerate(pool.imap(one, keys[1:], chunksize=1), 2):
            total += v
            if j % 250 == 0 or j == len(keys):
                print(f"{j} wells, {total} strips in {time.monotonic() - t:.1f}s")


if __name__ == "__main__":
    main()
