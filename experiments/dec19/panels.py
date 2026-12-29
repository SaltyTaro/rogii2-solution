"""Examples from single track rectangles for a permutation-invariant image model.

One tile keeps all 1,600 rows of a scoring window. Its image channels are
areas of the scanned inks. The target contains the individual polyline masks
in a compact bit field, including intersections. Labels are confined to the
training batches. Inference rectangles are supplied by the zone model.
"""

import argparse
from pathlib import Path
import time
import zlib

import cv2
from numba import njit
import numpy as np
import pandas as pd
from PIL import Image

import track_data
import wells as w
import wrap
import zonecut

H, W = 200, 160
SCALE = 8
K = 5
BORDER = 14
C = 8
JOB = {}
Image.MAX_IMAGE_PIXELS = None


def bounds(left, right):
    return round(left) - BORDER, round(right) + BORDER


def colors(im, box, x0=0, y0=0):
    lhs, r, ya = box
    left, right = bounds(lhs, r)
    left -= x0
    right -= x0
    top = ya - y0
    b = top + w.W
    pix = np.full((w.W, right - left, 3), 255, np.uint8)
    u, v = max(0, left), min(im.shape[1], right)
    i, j = max(0, top), min(len(im), b)
    if u < v and i < j:
        pix[i - top : j - top, u - left : v - left] = im[i:j, u:v]
    out = np.empty((H, W, C), np.uint8)
    out[:, :, :6] = (
        cv2.resize(pix, (W, H * 2), interpolation=cv2.INTER_AREA)
        .reshape(H, 2, W, 3)
        .transpose(0, 2, 1, 3)
        .reshape(H, W, 6)
    )
    thin = cv2.resize(pix, (W * 2, H * 4), interpolation=cv2.INTER_AREA)
    v = thin.reshape(H, 4, W, 2, 3)
    out[:, :, 6] = v.min(axis=(1, 3, 4))
    mx = np.maximum(np.maximum(thin[:, :, 0], thin[:, :, 1]), thin[:, :, 2])
    mn = np.minimum(np.minimum(thin[:, :, 0], thin[:, :, 1]), thin[:, :, 2])
    out[:, :, 7] = (mx - mn).reshape(H, 4, W, 2).max(axis=(1, 3))
    return out


@njit(cache=True)
def raster(p, ends, slots, lo, hi, x0, x1, ya, k):
    result = np.zeros((k, H, W), np.uint8)
    width = W / float(x1 - x0)
    rx = min(3.0, max(1.09, 3.1 * width))
    for pid, s in enumerate(slots):
        for j in range(ends[pid], ends[pid + 1] - 1):
            ax, ay = p[j]
            bx, by = p[j + 1]
            if (
                min(ay, by) >= hi
                or max(ay, by) < lo
                or min(ax, bx) > x1 + 8
                or max(ax, bx) < x0 - 8
            ):
                continue
            x = (ax - x0 + 0.5) * width - 0.5
            y = (ay - ya + 0.5) / SCALE - 0.5
            dx = (bx - ax) * width
            dy = (by - ay) / SCALE
            n = max(1, int(np.ceil(max(abs(dx), abs(dy)) * 1.6)))
            for i in range(n + 1):
                cx = x + dx * i / n
                cy = y + dy * i / n
                if not (-2 <= cx < W + 2 and -1 <= cy < H + 1):
                    continue
                for row in range(max(0, int(cy) - 1), min(H, int(cy) + 3)):
                    if abs(row - cy) > 0.82:
                        continue
                    for col in range(max(0, int(cx) - 3), min(W, int(cx) + 5)):
                        if abs(col - cx) <= rx:
                            result[s, row, col] = 1
    return result


def encode(curves, lhs, r, ya, y0, y1):
    left, right = bounds(lhs, r)
    lo, hi = max(ya, y0), min(ya + w.W, y1)
    # Select nearby parts once, before rasterization.
    q = []
    for line in curves:
        sub = []
        for part, ys, xs in line:
            if ys[1] < lo or ys[0] >= hi or xs[0] > right or xs[1] < left:
                continue
            sub.append(part)
        if sub:
            q.append(sub)
    if not q:
        return
    p, n, s = w.metric._flat(q)
    a = raster(p, np.r_[0, np.cumsum(n)], s, lo, hi, left, right, ya, len(q))
    valid = (ya + np.arange(H) * SCALE + 4 >= lo) & (
        ya + np.arange(H) * SCALE + 4 <= hi
    )
    a[:, ~valid, :] = 0
    # Keep curves which belong in this panel even when a different track's
    # annotation marginally overlaps the same crop.
    b = a[
        :,
        :,
        min(9, round(BORDER * W / (right - left))) : W
        - min(9, round(BORDER * W / (right - left))),
    ]
    reached = b.any(2).sum(1)
    anyline = a.any(2).sum(1)
    use = (reached >= 6) & (reached >= 0.50 * anyline)
    if not 0 < use.sum() <= K:
        return
    mask = np.zeros((H, W), np.uint8)
    for j, track in enumerate(a[use]):
        mask |= track << j
    mask[~valid] = 128
    return mask


def train_boxes(zone, rng, maximum):
    boxes = []
    for lhs, r, y0, y1, _, _ in wrap.true_ranges(zone):
        if y1 - y0 < 900 or not 110 <= r - lhs <= 1370:
            continue
        windows = np.arange(int(y0 // w.W) * w.W, int(y1), w.W)
        windows = windows[np.minimum(windows + w.W, y1) - np.maximum(windows, y0) > 880]
        if len(windows) > maximum:
            windows = np.sort(rng.choice(windows, maximum, replace=False))
        for ya in windows:
            # Mimic uncertainty of the predicted scale limits.
            a, b = rng.normal(0, 1.4, 2)
            boxes.append((lhs + a, r + b, int(ya), y0, y1))
    return boxes


def rectangles(key, test):
    z = zonecut.Zone(key, "v1", "test" if test else "b12")
    rows = track_data.clean_ranges(wrap.net_ranges(z))
    for lhs, r, y0, y1, pl, pr in rows:
        if not 110 <= r - lhs <= 1370:
            continue
        for ya in range(int(y0 // w.W) * w.W, int(y1), w.W):
            if min(ya + w.W, y1) - max(ya, y0) > 500:
                yield lhs, r, ya, y0, y1, pl, pr


def fetch(key, tag):
    if tag in ("test", "b12"):
        directory = "test_images_01" if tag == "test" else "train_images_b12"
        img = w.DATA / directory / (key + ".tif")
        if tag == "test" and not img.exists():
            img = w.DATA / "test_images_02" / img.name
        x0 = y0 = 0
    else:
        crop = JOB["crops"][key]
        x0, y0 = crop.x0, crop.y0
        img = w.DATA / "kaggle_ds/train-zone" / ("train_images_" + tag) / (key + ".tif")
    with Image.open(img) as im:
        return np.asarray(im.convert("RGB")), x0, y0


def make(key):
    a = JOB["args"]
    file = a.dest / (key + ".npz")
    if file.exists():
        return len(np.load(file)["meta"])
    train = a.mode == "train"
    if train:
        tag, cell, zone = JOB["truth"][key]
        rng = np.random.default_rng(a.seed + zlib.crc32(key.encode()))
        boxes = train_boxes(zone, rng, a.maximum)
        if not boxes:
            return 0
        q = w.metric._parse_curves(cell, ValueError, key)
        curves = [
            [
                (p, (p[:, 1].min(), p[:, 1].max()), (p[:, 0].min(), p[:, 0].max()))
                for p in line
            ]
            for line in q
        ]
    else:
        tag = "test" if a.mode == "test" else "b12"
        boxes = list(rectangles(key, tag == "test"))
    image = None
    features = []
    labels = []
    meta = []
    for d in boxes:
        if train:
            y = encode(curves, *d)
            if y is None:
                continue
            labels.append(y)
        if image is None:
            image, ox, oy = fetch(key, tag)
        features.append(colors(image, d[:3], ox, oy))
        meta.append(d)
    if meta:
        np.savez(
            file,
            meta=np.array(meta),
            pixels=np.stack(features),
            labels=np.asarray(labels, dtype=np.uint8),
            tag=tag,
        )
    return len(meta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "validation", "test"])
    p.add_argument("dest", type=Path)
    p.add_argument("--jobs", type=int, default=23)
    p.add_argument("--seed", type=int, default=19011)
    p.add_argument("--maximum", type=int, default=6)
    p.add_argument("--limit", type=int)
    p.add_argument("--shard", type=int, nargs=2, default=(0, 1))
    a = p.parse_args()
    start = time.monotonic()
    cv2.setNumThreads(1)
    a.dest.mkdir(exist_ok=True, parents=True)
    JOB.update(args=a)
    crops = pd.read_csv(w.DATA / "kaggle_ds/train-zone/crops.csv", dtype={"id": str})
    if a.mode == "train":
        samples = crops[crops.batch != "b12"]
        JOB.update(crops={r.id: r for r in samples.itertuples()})
        truth = {}
        for b in range(1, 12):
            tag = f"b{b:02d}"
            df = pd.read_csv(w.DATA / f"train_curves_{tag}.csv", dtype={"id": str})
            truth.update({r.id: (tag, r.curves, r.zone) for r in df.itertuples()})
        JOB.update(truth=truth)
        keys = sorted(truth, key=lambda k: (truth[k][0], -len(truth[k][1])))
    elif a.mode == "test":
        keys = sorted(pd.read_csv(w.DATA / "sample_submission.csv", dtype=str).id)
    else:
        keys = sorted(crops.loc[crops.batch == "b12", "id"])
    i, n = a.shard
    if not 0 <= i < n:
        p.error("Invalid shard")
    keys = keys[i::n][: a.limit]
    total = make(keys[0])
    print(
        f"{a.mode} {len(keys)} wells, first returned {total} after {time.monotonic() - start:.1f}s"
    )
    with w.fork().Pool(a.jobs) as pool:
        for j, m in enumerate(pool.imap_unordered(make, keys[1:], chunksize=1), 2):
            total += m
            if j % 200 == 0 or j == len(keys):
                print(f"{j} wells {total:,} tiles in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
