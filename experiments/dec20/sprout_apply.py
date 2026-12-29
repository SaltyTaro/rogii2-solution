"""Extend strokes at the remaining uncovered ends in the same scoring window."""

import argparse
from pathlib import Path

import numpy as np
from numba import njit
from PIL import Image

import depth_apply
import fan
import fan_apply
import screen
import sprout
import track_margin
import wells as w

# Gain weight, cost per pixel, min benefit, max length, minimum ink, alignment.
SETTINGS = {
    "light": (0.78, 0.034, 0.40, 12, 0.35, 0.08),
    "firm": (0.9, 0.042, 0.81, 16, 0.30, 0.08),
    "normal": (1.0, 0.020, 0.35, 16, 0.29, 0.03),
    "reach": (1.16, 0.015, 0.18, 16, 0.25, -0.10),
    "very": (1.45, 0.018, 0.20, 16, 0.26, -0.10),
    "visible": (1.15, 0.028, 0.30, 16, 0.53, 0.0),
    "calm": (0.89, 0.043, 0.28, 9, 0.42, 0.2),
    "accept": (1.22, 0.01, 0.16, 16, 0.15, -0.22),
}
VARIANTS = [
    "normal",
    "light",
    "firm",
    "reach",
    "visible",
    "very",
    "calm",
    "accept",
    "normal_short",
    "normal_edge",
    "normal_open",
    "normal_free",
    "normal_big",
    "normal_cross",
]


def read(a, key, curves):
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    table, arc = sprout.anchors(p, lim)
    with np.load(a.data / (key + ".npz")) as v:
        if not np.array_equal(table, v["table"]):
            raise ValueError(key)
        m = v["meta"]
        ink = fan_apply.inspect(v["x"], m)
        travel = v["travel"]
    scores = np.load(a.pred / (key + ".npy")).astype(np.float32)
    if scores.shape != (len(table), len(fan.MOVES), 6) or not np.isfinite(scores).all():
        raise ValueError(key)
    with Image.open(a.paths[key]) as im:
        width, height = im.size
    room = depth_apply.clearances(p, lim, s, table, height)
    parts = np.arange(len(s)) - np.searchsorted(s, s)
    dist = track_margin.past_edge(key, a.test, p, table)
    length = arc[table[:, 2]] - arc[table[:, 0]]
    return (
        (p, table, m, scores, ink, room, width, height),
        s,
        parts,
        dist,
        travel,
        length,
    )


@njit(cache=True)
def hazard(p, table, dist, motion):
    """Margin to a possible new visible run on either side of the track.

    Measure both arms of the 50-sample rule with a small allowance for
    interpolation phase. The input table is in native stroke order.
    """
    radius = np.full(len(table), np.inf)
    for row in range(len(table)):
        dx, dy = motion[row]
        extra = np.hypot(dx, dy)
        if extra < 0.1:
            continue
        a, i, b, s, k, win = table[row]
        x, y = p[i]
        for col in range(2):
            sign = 2 * col - 1
            now = dist[row, col]
            if abs(now) > 105.0:
                continue
            old = now
            new = now + min(0.0, sign * dx)
            pos = 0.0
            j = i
            while a <= j - s <= b and pos < 52.0:
                u, v = p[j]
                j -= s
                delta = np.hypot(u - p[j, 0], v - p[j, 1])
                for side in range(2):
                    end = 52.0 if side == 0 else 46.0 - extra
                    if pos >= end:
                        continue
                    xend = u + (p[j, 0] - u) * min(
                        1.0, (end - pos) / max(1.0e-6, delta)
                    )
                    val = now + sign * (xend - x)
                    if side == 0:
                        old = min(old, val)
                    else:
                        new = min(new, val)
                pos += delta
                if p[j, 1] // 1600 != win:
                    break
            if pos < 51.99:
                old = -np.inf
            if new > old - 0.05:
                radius[row] = min(radius[row], max(0.0, old, -new))
    return radius


def select(inputs, name):
    args, slots, parts, dist, travel, length = inputs
    p, table = args[:2]
    policy, _, subset = name.partition("_")
    selected = fan_apply.pick(*args, *SETTINGS[policy], subset == "clear", 0)
    x, y = p[table[:, 1]].T
    near = np.minimum(y % 1600, 1600 - y % 1600) < 17
    risk = (dist > 18) & (dist < 80)
    hidden = np.where(selected[:, 0] < 0, risk[:, 0], risk[:, 1])
    hidden |= (np.abs(selected[:, 0]) < 2) & risk.any(1)
    ok = ~hidden & (length > 48.1)
    if subset.startswith("guard"):
        margin = hazard(p, table, dist, selected)
        suffix = subset[5:]
        ok &= margin > float(suffix.rstrip("x"))
        if suffix.endswith("x"):
            ok |= (~hidden) & (margin > float(suffix[:-1])) & (travel > 450.0)
        ok &= np.minimum(y % 1600, 1600 - y % 1600) > 3.0
    elif subset.startswith("room"):
        margin = hazard(p, table, dist, selected)
        ok = (margin > float(subset[4:])) & ((length > 48.1) | (travel > 450.0))
        ok &= np.minimum(y % 1600, 1600 - y % 1600) > 3.0
    if subset == "short":
        ok &= length < 64
    if subset == "edge":
        ok &= near & (length >= 64)
    if subset == "open":
        ok &= ~near & (length >= 64)
    if subset == "big":
        ok &= travel > 4000
    if subset == "free":
        ok &= np.minimum(y % 1600, 1600 - y % 1600) > 3.0
    if subset == "cross":
        # The rest of this pen already has a substantial trace in the window.
        ok = (~hidden) & (length <= 48.1) & (travel > 450.0)
    if subset == "straight":
        ok &= selected[:, 1] == 0.0
    if subset == "margin":
        ok &= np.min(abs(dist), axis=1) > 38.0
    if subset == "long":
        ok &= length >= 64
    if subset == "safe":
        ok &= (travel > 240.0) & (np.min(abs(dist), axis=1) > 38.0)
    selected[~ok] = 0.0
    return selected


def apply(curves, inputs, name):
    args, slots, parts = inputs[:3]
    p, table = args[:2]
    moves = select(inputs, name)
    valid = np.flatnonzero(np.any(moves != 0.0, axis=1))
    if not len(valid):
        return curves, 0
    result = [list(c) for c in curves]
    for j in valid:
        _, i, _, s, k, _ = table[j]
        d = slots[k]
        u = parts[k]
        old = result[d][u]
        end = p[i] + moves[j]
        result[d][u] = np.vstack((end, old)) if s < 0 else np.vstack((old, end))
    return result, len(valid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    screen.add(parser)
    parser.add_argument("data", type=Path)
    parser.add_argument("pred", type=Path)
    parser.add_argument("--test", action="store_true")
    parser.set_defaults(variants=VARIANTS)
    a = parser.parse_args()
    roots = ("test_images_01", "test_images_02") if a.test else ("train_images_b12",)
    a.paths = {f.stem: f for d in roots for f in (w.DATA / d).glob("*.tif")}
    fan_apply.inspect(
        np.zeros((0, fan.h.H, fan.h.W, fan.h.C), np.uint8),
        np.zeros((0, 16), np.float32),
    )
    fan_apply.pick(
        np.zeros((2, 2)),
        np.zeros((0, 6), np.int32),
        np.zeros((0, 16), np.float32),
        np.zeros((0, len(fan.MOVES), 6), np.float32),
        np.zeros((0, len(fan.MOVES)), np.float32),
        np.zeros(0),
        10,
        10,
        *SETTINGS["normal"],
        False,
        0,
    )
    screen.execute(a, read, apply)
