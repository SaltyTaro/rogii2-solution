"""Vary the depth of a free end without changing its lateral extent."""

import argparse
from pathlib import Path
import numpy as np
from numba import njit
from PIL import Image

import bundle
import depth_ends as de
import hinge as h
import screen
import wells as w

# Value of recall, loss penalty, motion cost, threshold, amplitude,
# extension and contraction limits, need clearance to the next arm, subset.
OPTIONS = {
    "standard": (1.2, 1.02, 0.008, 0.035, 0.72, 9.0, 9.0, True, 0),
    "mild": (1.1, 1.15, 0.014, 0.04, 0.55, 6.0, 6.0, True, 0),
    "snap": (1.27, 1.0, 0.004, 0.025, 0.9, 12.0, 12.0, True, 0),
    "trim": (1.0, 1.07, 0.006, 0.025, 0.84, 0.0, 12.0, True, 0),
    "extend": (1.2, 1.04, 0.006, 0.025, 0.87, 12.0, 0.0, True, 0),
    "care": (1.12, 1.26, 0.012, 0.18, 0.71, 9.0, 9.0, True, 0),
    "open": (1.20, 1.06, 0.009, 0.07, 0.68, 8.0, 8.0, False, 0),
    "medium": (1.20, 1.08, 0.014, 0.01, 0.60, 5.0, 5.0, False, 0),
    "short": (1.2, 1.02, 0.008, 0.035, 0.72, 9.0, 9.0, True, 1),
    "long": (1.2, 1.02, 0.008, 0.035, 0.72, 9.0, 9.0, True, 2),
    "tiny": (1.1, 1.12, 0.02, 0.015, 0.45, 3.0, 3.0, False, 0),
    "modest": (1.1, 1.15, 0.014, 0.04, 0.55, 6.0, 6.0, False, 0),
    "select": (1.12, 1.26, 0.012, 0.18, 0.71, 9.0, 9.0, False, 0),
    "select4": (1.12, 1.26, 0.012, 0.18, 0.71, 4.0, 4.0, False, 0),
    "lean": (1.20, 1.11, 0.016, 0.10, 0.60, 5.0, 3.0, False, 0),
    "lean3": (1.22, 1.12, 0.015, 0.08, 0.70, 3.0, 2.0, False, 0),
    "fixed": (1.12, 1.18, 0.014, 0.12, 0.63, 5.0, 0.0, False, 0),
    "local": (1.13, 1.05, 0.009, 0.03, 0.78, 9.0, 9.0, True, 3),
    "broad": (1.13, 1.05, 0.009, 0.03, 0.78, 9.0, 9.0, True, 4),
}


@njit(cache=True)
def clearances(p, lim, slots, table, height):
    rc = np.zeros(len(table))
    for j in range(len(table)):
        a, i, b, s, k, _ = table[j]
        y = p[i, 1]
        r = y if s < 0 else height - 1.0 - y
        lo = k - 1
        while lo >= 0 and slots[lo] == slots[k]:
            lo -= 1
        other = lo + 1
        while other < len(slots) and slots[other] == slots[k]:
            if other != k:
                z0, z1 = p[lim[other], 1], p[lim[other + 1] - 1, 1]
                if s < 0:
                    near, far = y - z1, y - z0
                else:
                    near, far = z0 - y, z1 - y
                if far >= 0.0:
                    r = min(r, 0.48 * max(0.0, near))
            other += 1
        rc[j] = r
    return rc


@njit(cache=True)
def move(
    p,
    lim,
    arc,
    table,
    score,
    room,
    height,
    rec,
    risk,
    cost,
    minimum,
    amp,
    ex,
    co,
    clear,
    subset,
):
    out = p.copy()
    n = 0
    for j in range(len(table)):
        a, i, b, s, k, _ = table[j]
        depth = p[lim[k + 1] - 1, 1] - p[lim[k], 1]
        arm = p[b, 1] - p[a, 1]
        if subset == 1 and depth > 80 or subset == 2 and depth <= 80:
            continue
        if subset == 3 and arm > 5 or subset == 4 and arm <= 5:
            continue
        best = minimum
        shift = 0.0
        for pos in range(1, len(de.MOVES)):
            d = de.MOVES[pos, 1]
            if d > ex or d < -co or (clear and d > room[j]):
                continue
            if d < 0.0 and arm < 0.1:
                continue
            hit = score[j, pos]
            merit = (
                hit[0] + rec * hit[1] - risk * (hit[2] + rec * hit[3]) - cost * d * d
            )
            if merit > best:
                best = merit
                shift = d * amp
        if shift == 0.0:
            continue
        valid = True
        for u in range(a, b + 1):
            f = h.depth_weights(p, arc, a, i, b, s, arc[u], p[u, 1])
            t = f[0] if shift >= 0 else f[1]
            if t == 0.0:
                continue
            y = np.round(p[u, 1] + shift * t, 2)
            if y < 0 or y >= height or y // 1600 != p[u, 1] // 1600:
                valid = False
                break
            out[u, 1] = y
        if valid:
            for u in range(a, b):
                if out[u, 1] > out[u + 1, 1] or (
                    out[u, 1] == out[u + 1, 1] and out[u, 0] == out[u + 1, 0]
                ):
                    valid = False
                    break
        if not valid:
            out[a : b + 1] = p[a : b + 1]
            continue
        n += 1
    return out, n


def read(a, key, c):
    p, n, s = w.metric._flat(c)
    lim = np.r_[0, n.cumsum()]
    table, arc = de.anchors(p, lim)
    with np.load(a.data / (key + ".npz")) as f:
        if not np.array_equal(f["table"], table):
            raise ValueError("Endpoint anchors have changed")
    pred = np.load(a.pred / (key + ".npy")).astype(np.float32)
    if pred.shape != (len(table), len(de.MOVES), 6) or not np.isfinite(pred).all():
        raise ValueError("Invalid terminal estimates")
    with Image.open(a.paths[key]) as im:
        height = im.height
    return p, lim, s, arc, table, pred, clearances(p, lim, s, table, height), height


def apply(c, inputs, name):
    p, lim, s, arc, table, pred, room, height = inputs
    out, n = move(p, lim, arc, table, pred, room, height, *OPTIONS[name])
    return (bundle.split(out, lim, s, len(c)) if n else c), n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    screen.add(parser)
    parser.add_argument("data", type=Path)
    parser.add_argument("pred", type=Path)
    parser.add_argument("--test", action="store_true")
    parser.set_defaults(variants=list(OPTIONS))
    a = parser.parse_args()
    folders = ("test_images_01", "test_images_02") if a.test else ("train_images_b12",)
    a.paths = {f.stem: f for path in folders for f in (w.DATA / path).glob("*.tif")}
    move(
        np.zeros((2, 2)),
        np.array([0, 2], np.int64),
        np.zeros(2),
        np.empty((0, 6), np.int32),
        np.empty((0, len(de.MOVES), 6), np.float32),
        np.zeros(0),
        1000,
        *OPTIONS["standard"],
    )
    screen.execute(a, read, apply)
