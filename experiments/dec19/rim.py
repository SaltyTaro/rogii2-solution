"""Images of the two borders during a change of scale.

In batches 1 through 11, use long, almost horizontal crossings as positives
and excursions beyond a scale limit as negatives. Store only the two image
patches for classification. For other wells use the rows from the frozen
wrap detector, in the same order as the existing candidate table.
"""

import argparse
import json
from pathlib import Path
import time
from zlib import crc32

import cv2
import numpy as np
import pandas as pd
from PIL import Image

import wells as w

Image.MAX_IMAGE_PIXELS = None
SIZE = 48
JOB = {}


def events(curves, zone):
    zones = np.asarray(zone, float).reshape(-1, 4)
    out = []
    for parts in curves:
        points = np.concatenate(parts)

        def overlap(z):
            x, y = points.T
            return ((x >= z[0]) & (x <= z[2]) & (y >= z[1]) & (y <= z[3])).sum()

        z = max(zones, key=overlap)
        left, r = z[0] + 25.0, z[2] - 25.0
        if r - left < 80:
            continue
        for p in parts:
            if len(p) < 2:
                continue
            x, y = p.T
            dx, dy = np.diff(x), np.diff(y)
            sign = np.where(np.abs(dx) > 2.1 * np.abs(dy), np.sign(dx), 0)
            ind = np.r_[0, np.flatnonzero(np.diff(sign)) + 1, len(sign)]
            i, j = ind[:-1], ind[1:]
            cross = (
                (sign[i] != 0)
                & (abs(x[j] - x[i]) > 0.75 * (r - left))
                & (abs(y[j] - y[i]) < 13)
            )
            for t in (y[j[cross]] + y[i[cross]]) * 0.5:
                out.append((left, r, t, 1))
            # Sample the row where the curve crosses the edge even if
            # the next labelled point is a long way past it.
            for d in (left - x, x - r):
                k = np.flatnonzero((d[:-1] > 0) != (d[1:] > 0))
                if not len(k):
                    continue
                split = np.r_[0, k + 1, len(d)]
                mx = np.maximum.reduceat(d, split[:-1])
                c = k[(mx[:-1] > 3) | (mx[1:] > 3)]
                v = y[c] + dy[c] * d[c] / (d[c] - d[c + 1])
                out.extend((left, r, t, 0) for t in v)
    # A positive on any curve of the track should not generate a negative
    # training example at the very same pair of pixels.
    seen = set()
    ans = []
    for left, r, t, label in sorted(out, key=lambda e: (-e[3], e[0], e[1], e[2])):
        a, b, d = round(left / 6), round(r / 6), round(t)
        if (a, b, d) in seen:
            continue
        ans.append((left, r, t, label))
        gap = 4 if label else 3
        seen.update((a, b, h) for h in range(d - gap, d + gap + 1))
    return ans


def patch(pix, x, y):
    d = SIZE
    h, w0 = pix.shape[:2]
    i, j = round(x) - d, round(y) - d
    if i >= 0 and i + 2 * d <= w0 and j >= 0 and j + 2 * d <= h:
        region = pix[j : j + 2 * d, i : i + 2 * d]
    else:
        region = np.full((2 * d, 2 * d, 3), 255, np.uint8)
        a, b = max(0, i), min(w0, i + 2 * d)
        c, e = max(0, j), min(h, j + 2 * d)
        if a < b and c < e:
            region[c - j : e - j, a - i : b - i] = pix[c:e, a:b]
    return cv2.resize(region, (d, d), interpolation=cv2.INTER_AREA)


def write(key, path, meta):
    if not len(meta):
        return (0, 0)
    a = JOB["a"]
    x = np.empty((len(meta), SIZE, SIZE, 6), np.uint8)
    with Image.open(path) as im:
        pix = np.asarray(im.convert("RGB"))
    for i, (left, r, y, _) in enumerate(meta):
        x[i, :, :, :3] = patch(pix, left, y)
        x[i, :, :, 3:] = patch(pix, r, y)
    np.savez(a.dest / (key + ".npz"), data=x, meta=np.asarray(meta))
    return len(meta), int(sum(row[3] for row in meta)) if a.split == "train" else 0


def train(task):
    b, key, curves, zone = task
    ans = events(w.metric._parse_curves(curves, ValueError, key), json.loads(zone))
    rng = np.random.default_rng(crc32(key.encode()))
    sample = []
    for label in (1, 0):
        ks = [row for row in ans if row[3] == label]
        if len(ks) > 140:
            ks = [ks[i] for i in rng.choice(len(ks), 140, replace=False)]
        sample.extend(ks)
    return write(key, w.DATA / ("train_images_b%02d" % b) / (key + ".tif"), sample)


def candidate_table(split):
    if split == "test":
        return pd.read_parquet(w.DATA / "subs/rtb4t-b41fjsw/wraps.parquet").reset_index(
            drop=True
        )
    t = pd.read_parquet(w.DATA / "zonenet/wrap/oof_rtb4-b41fjsw.parquet")
    tag = "wc13" if split == "val" else "wr13"
    df = t[t.tag == tag].reset_index(drop=True)
    if not len(df):
        raise ValueError(tag)
    return df


def batches():
    for b in range(1, 12):
        table = pd.read_csv(w.DATA / ("train_curves_b%02d.csv" % b), dtype={"id": str})
        for row in table.itertuples():
            yield b, row.id, row.curves, row.zone


def predict(key):
    return write(key, JOB["paths"][key], JOB["meta"][key])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "test", "val", "full"])
    parser.add_argument("dest", type=Path)
    parser.add_argument("--jobs", type=int, default=14)
    a = parser.parse_args()
    cv2.setNumThreads(0)
    JOB.update(a=a)
    a.dest.mkdir(parents=True, exist_ok=False)
    if a.split == "train":
        source = batches()
        prep = train
    else:
        table = candidate_table(a.split)
        data = {
            key: list(zip(g.l, g.r, g.y, g.index)) for key, g in table.groupby("id")
        }
        dirs = (
            ["test_images_01", "test_images_02"]
            if a.split == "test"
            else ["train_images_b12"]
        )
        paths = {p.stem: p for d in dirs for p in (w.DATA / d).glob("*.tif")}
        JOB.update(paths=paths, meta=data)
        source = sorted(data, key=lambda k: -len(data[k]))
        prep = predict
    n = pos = 0
    start = time.monotonic()
    with w.fork().Pool(a.jobs) as pool:
        for i, (k, p) in enumerate(pool.imap_unordered(prep, source, chunksize=1), 1):
            n += k
            pos += p
            if i % 400 == 0:
                print(
                    f"{i} wells, {n} patches, {pos} lines, {time.monotonic() - start:.1f}s"
                )
    print(
        f"Finished {i} wells, {n} patches, {pos} lines, {time.monotonic() - start:.1f}s"
    )


if __name__ == "__main__":
    main()
