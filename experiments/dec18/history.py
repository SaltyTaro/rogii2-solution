"""Pointwise coverage after peak corrections, using evidence from the previous trace.

The auxiliary raster stores the first curve to pass through a pixel, or a
marker if more than one curve passes there. Both spatial axes retain the
original image, the current trace and the previous estimate of the vertex.
"""

import argparse
from pathlib import Path
import time

import cv2
from numba import njit
import numpy as np
import pandas as pd
from PIL import Image

import contours as c
import strips as st
import tips
import wells as w

SEQ, N, LABELS = c.SEQ, c.N, c.LABELS
G, C, SPAN = 40, 12, c.SPAN
WIDTH = G + 2 * C * SPAN
JOB = {}


@njit(cache=True)
def ownership(p, lim, s, h, width):
    mask = np.zeros((h, width), np.uint16)
    for part in range(len(s)):
        key = s[part] + 1
        for j in range(lim[part], lim[part + 1] - 1):
            x, y = p[j]
            dx, dy = p[j + 1, 0] - x, p[j + 1, 1] - y
            n = max(1, int(np.ceil(max(abs(dx), abs(dy)))))
            for i in range(n + 1):
                a = int(round(x + dx * i / n))
                b = int(round(y + dy * i / n))
                if 0 <= a < width and 0 <= b < h:
                    before = mask[b, a]
                    mask[b, a] = key if before == 0 or before == key else 65535
    return mask


@njit(cache=True)
def extra(fields, p, lim, s, ix, prev, edges, mask, cnt, pix):
    data = np.zeros((len(ix), WIDTH), np.uint8)
    h, w0 = mask.shape
    part = 0
    for i, k in enumerate(ix):
        while lim[part + 1] <= k:
            part += 1
        key = s[part] + 1
        row = data[i]
        row[: c.G] = fields[i, : c.G]
        x, y = p[k]
        a, b = int(round(x)), int(round(y))
        for j, step in enumerate((-6, -3, -1, 0, 1, 3, 6)):
            other = min(lim[part + 1] - 1, max(lim[part], k + step))
            row[24 + j] = st.cap(128.0 + 24.0 * (prev[other, 0] - p[other, 0]))
            row[31 + j] = st.cap(128.0 + 60.0 * (prev[other, 1] - p[other, 1]))
        row[38] = 128 + 120 * edges[k]
        lo, hi = max(lim[part], k - 9), min(lim[part + 1] - 1, k + 9)
        travel = 0.0
        for j in range(lo, hi):
            travel += abs(p[j, 0] - p[j + 1, 0])
        row[39] = st.cap(50 * np.log1p(travel / (1.0 + abs(p[hi, 1] - p[lo, 1]))))
        for axis in range(2):
            start = G + axis * C * SPAN
            old = c.G + axis * c.C * SPAN
            row[start : start + c.C * SPAN] = fields[i, old : old + c.C * SPAN]
            for j in range(SPAN):
                u = a + (j - c.R if axis == 0 else 0)
                v = b + (j - c.R if axis == 1 else 0)
                if not (0 <= u < w0 and 0 <= v < h):
                    continue
                loc = start + j
                row[loc + 7 * SPAN] = cnt[v, u]
                for step in (-1, 0, 1):
                    m = max(0, min(w0 - 1, u + (step if axis else 0)))
                    n = max(0, min(h - 1, v + (0 if axis else step)))
                    code = mask[n, m]
                    if code and code != key:
                        row[loc + 8 * SPAN] = max(
                            row[loc + 8 * SPAN], 255 - 85 * abs(step)
                        )
                for t, step in enumerate((-2, 2)):
                    m = max(0, min(w0 - 1, u + (step if axis else 0)))
                    n = max(0, min(h - 1, v + (0 if axis else step)))
                    row[loc + (9 + t) * SPAN] = (
                        int(pix[n, m, 0]) + int(pix[n, m, 1]) + int(pix[n, m, 2])
                    ) // 3
                off = (u if axis == 0 else v) - prev[k, axis]
                row[loc + 11 * SPAN] = st.cap(255.0 - 82.0 * abs(off))
    return data


def make(key):
    a = JOB["args"]
    folder = a.out / key
    folder.mkdir(parents=True, exist_ok=True)
    index = folder / "index.npy"
    if index.exists():
        return len(np.load(index))
    curves = w.parse(JOB["pred"][key])
    p, n, s = w.metric._flat(curves)
    prev, m, t = w.metric._flat(w.parse(JOB["previous"][key]))
    if not np.array_equal(n, m) or not np.array_equal(s, t):
        raise ValueError(f"Changed trace structure for {key}")
    lim = np.r_[0, np.cumsum(n)]
    ix = c.selected(p, lim)
    if key in JOB["train"]:
        y = c.training_labels(key, curves, p, np.repeat(s, n)[ix], ix)
        np.save(folder / "target.npy", c.pad(y))
    mode = {"1": 0, "L": 85, "P": 85, "RGB": 170, "RGBA": 255}[st.JOB["modes"][key]]
    paths = st.JOB["files"]
    pm, cnt = [st.PixelMap(key, paths[name], (0, 0)).m for name in ("probs", "cnt")]
    with Image.open(st.JOB["paths"][key]) as image:
        pix = np.asarray(image.convert("RGB"))
    if pix.shape[:2] != pm.shape or pm.shape != cnt.shape:
        raise ValueError(f"Bad map registration for {key}")
    basic = c.fields(p, lim, ix, pm, pix, mode)
    mask = ownership(p, lim, s, *pm.shape)
    data = extra(
        basic, p, lim, s, ix, prev, tips.peaks(p, lim, 4.0, 6.0), mask, cnt, pix
    )
    np.save(folder / "input.npy", c.pad(data))
    np.save(index, ix)
    return len(ix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    parser.add_argument("--previous", default="d17-ink")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--jobs", type=int, default=17)
    parser.add_argument("--shard", nargs=2, type=int, default=(0, 1))
    a = parser.parse_args()
    t = time.monotonic()
    i, n = a.shard
    if not 0 <= i < n or (n != 1 and not a.test):
        parser.error("Sharding is only used for test inference")
    if a.pairs and a.test:
        parser.error("Test predictions cannot have labels")
    cv2.setNumThreads(0)
    st.init("test" if a.test else "train")
    pred = dict(w.read_zip(a.name, a.test))
    pred = {k: pred[k] for k in sorted(pred)[i::n]}
    previous = {k: v for k, v in w.read_zip(a.previous, a.test) if k in pred}
    if set(previous) != set(pred):
        raise ValueError("Missing input traces")
    JOB.update(pred=pred, previous=previous, train=set(), args=a)
    if a.pairs:
        gt = w.truth()
        roster = w.roster(gt.index)
        train = sorted(roster.index[~roster.reserved])
        audit = pd.read_parquet(a.pairs / "pred.parquet")
        pairs = {
            k: dict(zip(zip(g.ya, g.pi), g.gi))
            for k, g in audit.groupby("id")
            if k in train
        }
        c.JOB.update(truth=gt.loc[train], pairs=pairs)
        JOB.update(train=set(train))
    keys = sorted(pred, key=lambda k: -len(pred[k]))
    key = next((k for k in reversed(keys) if k in JOB["train"]), keys[-1])
    total = make(key)
    keys.remove(key)
    print(f"First well {key} in {time.monotonic() - t:.1f}s")
    with w.fork().Pool(a.jobs) as pool:
        for j, count in enumerate(pool.imap_unordered(make, keys, chunksize=1), 2):
            total += count
            if j % 100 == 0:
                print(f"{j} wells {total} vertices in {time.monotonic() - t:.1f}s")
    print(
        f"Finished {len(pred)} wells, {total} vertices in {time.monotonic() - t:.1f}s"
    )


if __name__ == "__main__":
    main()
