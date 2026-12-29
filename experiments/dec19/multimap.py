"""Sample three additional foreground maps and two count maps across a stroke.

The older b12 maps cover a cropped subimage. The crop metadata transforms
map coordinates only. Fall back to the full-page channels when off the map.
"""

from functools import cache

import numpy as np
from numba import njit
import pandas as pd

import donors
import normal as nm
import strips as st
import tent
import wells as w


@cache
def inputs(train):
    parent = w.DATA / "kaggle_outputs"
    v2 = parent / "rogii-unet/20261120T024622Z"
    v4 = parent / "rogii-unet/20261120T115526Z"
    v14 = parent / "aws/rogii-embed7c-1126-1602"
    folders = [(v2, "probs"), (v4, "probs"), (v4, "cnt"), (v14, "probs"), (v14, "cnt")]
    split = "b12" if train else "test"
    files = [
        (tuple(sorted(d.glob(f"{name}_{split}_*.zip"))), name == "cnt")
        for d, name in folders
    ]
    if len(files) != len(donors.SOURCES) or not all(x for x, _ in files):
        raise ValueError("Missing support maps")
    crops = None
    if train:
        crops = pd.read_csv(
            w.DATA / "kaggle_ds/train-zone/crops.csv", dtype={"id": str}
        ).set_index("id")
    return files, crops


@njit(cache=True)
def interpolate(q, orient, img, dx, dy, gain, values):
    h, w = img.shape
    for i in range(len(q)):
        x, y = q[i]
        vx, vy = orient[i]
        for j in range(nm.SPAN):
            cx, cy = x + (j - nm.B) * vx - dx, y + (j - nm.B) * vy - dy
            if cx < 0 or cy < 0 or cx >= w - 1 or cy >= h - 1:
                continue
            a, b = int(cx), int(cy)
            wx, wy = cx - a, cy - b
            u = (1 - wx) * img[b, a] + wx * img[b, a + 1]
            v = (1 - wx) * img[b + 1, a] + wx * img[b + 1, a + 1]
            values[i, j] = st.cap(gain * ((1 - wy) * u + wy * v))


def add(a, key, x, q, orient):
    files, crops = inputs(bool(a.truth or a.validation))
    dx = dy = 0
    if crops is not None:
        row = crops.loc[key]
        dx, dy = int(row.x0), int(row.y0)
    out = np.empty((len(q), donors.WIDTH), np.uint8)
    out[:, : nm.G] = x[:, : nm.G]
    data = out[:, nm.G :].reshape(len(q), nm.SPAN, nm.C + len(files))
    data[:, :, : nm.C] = x[:, nm.G :].reshape(len(q), nm.SPAN, nm.C)
    for j, (paths, count) in enumerate(files):
        m = st.PixelMap(key, paths, (0, 0)).m
        if crops is not None and m.shape != (row.y1 - dy, row.x1 - dx):
            raise ValueError((key, m.shape, row))
        data[:, :, nm.C + j] = data[:, :, 4 if count else 3]
        interpolate(q, orient, m, dx, dy, 86 if count else 1, data[:, :, nm.C + j])
        del m
    return out


def make(key):
    return tent.make(key, extra=add)


if __name__ == "__main__":
    tent.main(make, __doc__)
