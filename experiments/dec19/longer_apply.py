"""Adjust horizontal stroke lengths while preserving anchors and depth."""

import argparse
from pathlib import Path

import numpy as np
from numba import njit
from PIL import Image
import bundle
import hinge as h
import longer
import screen
import track_margin
import wells as w

# Recall weight, loss penalty, cost of distance, minimum gain, amplitude,
# extension limit, contraction limit, limit on depth of the moving arm.
OPTIONS = {
    "steady": (1.12, 1.12, 0.002, 0.12, 0.76, 46.0, 32.0, 8.0),
    "safe": (1.11, 1.27, 0.003, 0.21, 0.70, 38.0, 28.0, 7.0),
    "regular": (1.0, 1.0, 0.001, 0.055, 0.9, 55.0, 46.0, 13.0),
    "snap": (1.30, 1.0, 0.001, 0.025, 0.91, 55.0, 46.0, 15.0),
    "forward": (1.40, 1.02, 0.00065, 0.06, 0.93, 55.0, 32.0, 10.0),
    "cautious": (1.22, 1.18, 0.001, 0.28, 0.8, 55.0, 38.0, 5.0),
    "long": (1.12, 1.0, 0.0001, 0.06, 0.965, 55.0, 46.0, 10.0),
    "short": (1.10, 1.04, 0.003, 0.04, 0.8, 26.0, 21.0, 8.0),
    "flat": (1.0, 1.0, 0.001, 0.08, 0.85, 55.0, 46.0, 2.0),
    "out": (1.20, 1.08, 0.001, 0.08, 0.88, 55.0, 0.0, 9.0),
    "inward": (0.95, 1.0, 0.001, 0.08, 0.88, 0.0, 46.0, 9.0),
    "more": (1.25, 1.04, 0.00055, 0.12, 0.995, 55.0, 38.0, 10.0),
    "near": (1.1, 1.12, 0.002, 0.02, 0.68, 17.0, 17.0, 15.0),
}

# Maximum expansion beyond the existing print range, either for the
# individual run or for all runs of this pen in the current window.
BOUNDED = {
    "inside": ("snap", 0.0, False),
    "confined": ("snap", 3.0, False),
    "narrow": ("snap", 8.0, False),
    "close": ("snap", 14.0, False),
    "range": ("snap", 18.0, False),
    "width": ("forward", 18.0, False),
    "covered": ("snap", 0.0, True),
    "guard": ("snap", 14.0, True),
    "guarded": ("snap", 18.0, True),
    "limit": ("safe", 14.0, True),
    "margin": ("short", 14.0, True),
    "local": ("forward", 18.0, True),
    "shift": ("out", 18.0, True),
}


@njit(cache=True)
def remaining(p, lim, slots, table):
    result = np.zeros((len(table), 2))
    if not len(table):
        return result
    nwin = 1 + int(p[:, 1].max() // 1600)
    size = nwin * (1 + np.max(slots))
    low = np.full(size, np.inf)
    high = np.full(size, -np.inf)
    for k in range(len(slots)):
        for i in range(lim[k], lim[k + 1]):
            x, y = p[i]
            idx = int(y // 1600) + nwin * slots[k]
            low[idx] = min(low[idx], x)
            high[idx] = max(high[idx], x)
    for j in range(len(table)):
        a, i, b, s, k, win = table[j]
        idx = win + nwin * slots[k]
        x = p[i, 0]
        result[j, 0] = high[idx] - x if s > 0 else x - low[idx]
        for point in range(lim[k], lim[k + 1]):
            if int(p[point, 1] // 1600) == win:
                result[j, 1] = max(result[j, 1], s * (p[point, 0] - x))
    return result


@njit(cache=True)
def update(
    p, lim, table, arc, score, width, room, rec, risk, cost, minimum, amp, pos, neg, dy
):
    out = p.copy()
    slack = arc[lim[1:] - 1] - arc[lim[:-1]] - 57.0
    n = 0
    for j in range(len(table)):
        a, i, b, s, part, _ = table[j]
        if p[b, 1] - p[a, 1] > dy:
            continue
        y = p[i, 1] % 1600
        if y < 3 or y > 1597:
            continue
        cap = min(neg, abs(p[b, 0] - p[a, 0]) * 0.83, slack[part])
        best = minimum
        d = 0.0
        for k in range(1, len(h.LONG_MOVES)):
            dx = h.LONG_MOVES[k, 0]
            if dx > pos or dx < -cap or amp * dx > room[j]:
                continue
            t = score[j, k]
            value = t[0] + rec * t[1] - risk * (t[2] + rec * t[3]) - cost * dx * dx
            if value > best:
                best = value
                d = dx * amp
        if d == 0.0:
            continue
        ok = True
        for u in range(a, b + 1):
            wx, _ = h.weights(p, arc, a, i, b, s, arc[u], p[u, 1])
            if wx == 0:
                continue
            x = np.round(p[u, 0] + wx * d, 2)
            if not 0 <= x < width:
                ok = False
                break
            out[u, 0] = x
        if ok:
            for u in range(a, b):
                if (
                    p[u + 1, 1] == p[u, 1]
                    and (p[u + 1, 0] - p[u, 0]) * (out[u + 1, 0] - out[u, 0]) <= 0
                ):
                    ok = False
                    break
        if not ok:
            out[a : b + 1] = p[a : b + 1]
            continue
        n += 1
        slack[part] += min(0.0, d)
    return out, n


def read(a, key, curves):
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    table, arc = longer.anchors(p, lim)
    with np.load(a.data / (key + ".npz")) as z:
        if not np.array_equal(z["table"], table):
            raise ValueError("Unexpected positions")
    score = np.load(a.pred / (key + ".npy")).astype(np.float32)
    if (
        score.shape != (len(table), len(h.LONG_MOVES), 6)
        or not np.isfinite(score).all()
    ):
        raise ValueError(key)
    with Image.open(a.paths[key]) as im:
        width = im.width
    edge = (
        track_margin.proximity(key, a.test, p, table)
        if any("_" in v for v in a.variants)
        else None
    )
    return p, lim, s, table, arc, score, width, remaining(p, lim, s, table), edge


def apply(curves, inputs, name):
    p, lim, s, table, arc, score, width, limits, edge = inputs
    if "_" in name:
        name, radius = name.split("_")
        keep = edge > float(radius)
        table, score, limits = table[keep], score[keep], limits[keep]
    setting, extra, individual = BOUNDED.get(name, (name, 100.0, False))
    room = limits[:, int(individual)] + extra
    out, n = update(p, lim, table, arc, score, width, room, *OPTIONS[setting])
    return (bundle.split(out, lim, s, len(curves)) if n else curves), n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    screen.add(parser)
    parser.add_argument("data", type=Path)
    parser.add_argument("pred", type=Path)
    parser.add_argument("--test", action="store_true")
    parser.set_defaults(variants=list(OPTIONS) + list(BOUNDED))
    a = parser.parse_args()
    folders = ("test_images_01", "test_images_02") if a.test else ("train_images_b12",)
    a.paths = {f.stem: f for path in folders for f in (w.DATA / path).glob("*.tif")}
    update(
        np.zeros((2, 2)),
        np.array([0, 2], np.int64),
        np.empty((0, 6), np.int32),
        np.zeros(2),
        np.empty((0, len(h.LONG_MOVES), 6), np.float32),
        1000,
        np.zeros(0),
        *OPTIONS["regular"],
    )
    screen.execute(a, read, apply)
