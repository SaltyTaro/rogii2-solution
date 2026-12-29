"""Paired scan margins for detecting wrap lines without a supplied trace.

A single tile contains both ends of one scale. Both strips face inwards, so
exchanging sides is just a permutation. Labels come only from b01 through b11.
"""

import argparse
import json
from pathlib import Path
import sys
import time
import zlib

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dec17"))
import wells as w
import wrapnet_data as wt

Image.MAX_IMAGE_PIXELS = None
cv2.setNumThreads(1)
L, NX, PAD = 384, 64, 28
HEIGHT = 2 * L
STEP = 640
JOB = {}


def get_image(key, batch):
    if batch == "test":
        first = w.DATA / "test_images_01" / (key + ".tif")
        path = first if first.is_file() else w.DATA / "test_images_02" / first.name
    else:
        path = w.DATA / ("train_images_" + batch) / (key + ".tif")
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))


def strips(image, top, left, right):
    """2x2 colour means and minimum intensity retain narrow, faint strokes."""
    h, width = image.shape[:2]
    lo, hi = max(0, top), min(h, top + HEIGHT)
    out = np.empty((L, 2, NX, 4), np.uint8)
    for i, xc in enumerate((left, right)):
        x0 = round(xc) - PAD if i == 0 else round(xc) + PAD - 2 * NX + 1
        a, b = max(0, x0), min(width, x0 + 2 * NX)
        m = np.full((HEIGHT, 2 * NX, 3), 255, np.uint8)
        if hi > lo and b > a:
            m[lo - top : hi - top, a - x0 : b - x0] = image[lo:hi, a:b]
        if i:
            m = np.ascontiguousarray(m[:, ::-1])
        out[:, i, :, :3] = cv2.resize(m, (NX, L), interpolation=cv2.INTER_AREA)
        grey = cv2.cvtColor(m, cv2.COLOR_RGB2GRAY)
        out[:, i, :, 3] = np.minimum(
            np.minimum(grey[::2, ::2], grey[::2, 1::2]),
            np.minimum(grey[1::2, ::2], grey[1::2, 1::2]),
        )
    return out


def annotate(curves, rect):
    """Find horizontal strokes in full sampled annotations inside each track."""
    examples = []
    for x0, y0, x1, y1 in rect:
        left, right = x0 + 25, x1 - 25
        if right - left < 100 or y1 - y0 < 120:
            continue
        start = int(y0 // 2) * 2
        h = int((y1 - start) / 2) + 2
        tag = np.zeros((h, 9), np.uint8)
        tag[:, 8] = 255
        lines = []
        for c in curves:
            if not c:
                continue
            p = np.vstack(c)
            if p[:, 1].max() < y0 or p[:, 1].min() > y1:
                continue
            inside = (p[:, 1] >= y0 - 2) & (p[:, 1] <= y1 + 2)
            if not np.any(inside):
                continue
            within = (p[inside, 0] >= left - 25) & (p[inside, 0] <= right + 25)
            if within.mean() < 0.35:
                continue
            seg, wrap = wt.levels(c, left, right)
            for left_y, right_y in wrap:
                if y0 - 1 <= (left_y + right_y) / 2 <= y1 + 1:
                    lines.append((left_y, right_y))
            for _, pts in seg:
                local = (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
                if not local.any():
                    continue
                x, y = pts[local].T
                it = ((y - start) / 2).astype(np.int64)
                for side, d in enumerate((x - left, right - x)):
                    for k, test in enumerate(
                        (np.abs(d) <= 7, d < -5, (d >= 9) & (d <= 46))
                    ):
                        tag[it[test], 2 + side + 2 * k] = 255
        for left_y, right_y in lines:
            for side, y in enumerate((left_y, right_y)):
                j = int((y - start) / 2)
                t = np.arange(max(0, j - 9), min(j + 10, h))
                val = np.exp(-0.5 * ((2 * t + start + 0.5 - y) / 3.0) ** 2)
                tag[t, side] = np.maximum(
                    tag[t, side], (255 * val).round().astype(np.uint8)
                )
        examples.append((start, left, right, tag, len(lines)))
    return examples


def select(examples, rng, maximum):
    choices = [[], [], []]
    for k, (start, left, right, y, _) in enumerate(examples):
        phase = int(rng.integers(0, STEP // 2))
        for j in range(-phase, len(y), STEP // 2):
            mid = y[max(0, j) : j + STEP // 2]
            if len(mid) < 30:
                continue
            level = 0 if mid[:, :2].max() > 120 else 1 if mid[:, 2:4].any() else 2
            choices[level].append((k, j - (L - STEP // 2) // 2))
    picked = []
    for q in choices:
        rng.shuffle(q)
    while len(picked) < maximum and any(choices):
        for level in (0, 1, 0, 1, 2):
            if choices[level] and len(picked) < maximum:
                picked.append(choices[level].pop())
    return picked


def make(key):
    batch, cell, zone = JOB["labels"][key]
    folder = JOB["dest"] / batch
    index = folder / (key + ".npz")
    if index.exists():
        with np.load(index) as z:
            return len(z["meta"]), int(z["count"])
    rng = np.random.default_rng(zlib.crc32(key.encode()) + 81323)
    # Some supplied labels exceed the length cap applied to predictions.
    examples = annotate(
        wt.parse(cell), np.asarray(json.loads(zone), float).reshape(-1, 4)
    )
    picked = select(examples, rng, JOB["max"])
    if not picked:
        return 0, 0
    image = get_image(key, batch)
    x = np.empty((len(picked), L, 2, NX, 4), np.uint8)
    y = np.zeros((len(picked), L, 9), np.uint8)
    meta = []
    for i, (k, j) in enumerate(picked):
        start, left, right, target, _ = examples[k]
        top = start + 2 * j
        a, b = max(0, j), min(len(target), j + L)
        y[i, a - j : b - j] = target[a:b]
        meta.append((top, left, right))
        x[i] = strips(image, top, left, right)
    count = sum(v[-1] for v in examples)
    np.save(folder / (key + ".npy"), x)
    np.savez(index, meta=np.asarray(meta), count=count, target=y)
    return len(picked), count


def prepare(a):
    labels = {}
    for batch in a.batches:
        if batch not in [f"b{k:02d}" for k in range(1, 12)]:
            raise ValueError(batch)
        (a.dest / batch).mkdir(exist_ok=True, parents=True)
        df = pd.read_csv(w.DATA / ("train_curves_" + batch + ".csv"), dtype={"id": str})
        labels.update({r.id: (batch, r.curves, r.zone) for r in df.itertuples()})
    JOB.update(dest=a.dest, labels=labels, max=a.maximum)
    return sorted(labels, key=lambda z: (labels[z][0], -len(labels[z][1])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("batches", nargs="+")
    p.add_argument("--maximum", type=int, default=24)
    p.add_argument("--jobs", type=int, default=25)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    start = time.monotonic()
    keys = prepare(a)[: a.limit]
    n = line_count = 0
    print(f"Processing {len(keys)} training wells")
    with w.fork().Pool(a.jobs) as pool:
        for i, (size, total) in enumerate(
            pool.imap_unordered(make, keys, chunksize=1), 1
        ):
            n += size
            line_count += total
            if i == 1 or i % 200 == 0:
                print(
                    f"{i} wells, {n} tiles, {line_count} lines in {time.monotonic() - start:.1f}s"
                )
    print(f"Finished {n} tiles, {line_count} lines in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
