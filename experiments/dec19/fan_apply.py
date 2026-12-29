"""Follow a short continuation of a visible stroke past its last vertex."""

import argparse
from pathlib import Path

import numpy as np
from numba import njit
from PIL import Image

import depth_apply
import fan
import screen
import track_margin
import wells as w

# Recall, cost per pixel, minimum gain in pixels, maximum length, minimum ink
# support, minimum alignment with the incoming arm, clearance, piece type.
OPTIONS = {
    "short": (1.05, 0.055, 0.60, 6, 0.26, 0.1, True, 0),
    "strict": (0.90, 0.075, 1.0, 12, 0.38, 0.35, True, 0),
    "safe": (0.94, 0.05, 0.80, 9, 0.35, 0.2, False, 0),
    "line": (1.0, 0.05, 0.5, 12, 0.35, 0.70, False, 0),
    "open": (1.0, 0.035, 0.8, 12, 0.24, -0.05, False, 0),
    "visible": (1.1, 0.06, 0.6, 12, 0.66, 0.1, False, 0),
    "far": (1.05, 0.03, 0.7, 16, 0.35, 0.05, False, 0),
    "wide": (1.25, 0.02, 0.3, 16, 0.24, -0.3, False, 0),
    "firm": (0.92, 0.04, 1.65, 16, 0.27, 0.0, False, 0),
    "clear": (1.1, 0.05, 0.6, 16, 0.27, 0.0, True, 0),
    "small": (1.0, 0.035, 0.8, 12, 0.24, -0.05, False, 1),
    "large": (1.0, 0.035, 0.8, 12, 0.24, -0.05, False, 2),
    "connectors": (1.0, 0.035, 0.8, 12, 0.24, -0.05, False, 3),
    "curves": (1.0, 0.035, 0.8, 12, 0.24, -0.05, False, 4),
}


@njit(cache=True)
def inspect(image, meta):
    out = np.zeros((len(image), len(fan.MOVES)), np.float32)
    for j in range(len(image)):
        for direction in range(len(fan.DIRECTION)):
            u, v = fan.DIRECTION[direction]
            x0, y0 = meta[j, :2]
            total = 0.0
            idx = 0
            for step in range(1, fan.LENGTH[-1] + 1):
                xx = fan.h.W // 2 + round(x0 + step * u)
                yy = fan.ORIGIN + round(y0 + step * v)
                best = 0.0
                for y in range(yy - 2, min(yy + 3, fan.h.H)):
                    for x in range(xx - 2, xx + 3):
                        if (x - xx) ** 2 + (y - yy) ** 2 > 5:
                            continue
                        t = image[j, y, x]
                        best = max(best, t[3] / 255.0)
                if step >= 3 and image[j, yy, xx, 5] != 0:
                    break
                total += best
                if step == fan.LENGTH[idx]:
                    out[j, 1 + direction * len(fan.LENGTH) + idx] = (
                        total + 2 * best
                    ) / (step + 2)
                    idx += 1
    return out


@njit(cache=True)
def pick(
    p,
    table,
    meta,
    scores,
    ink,
    room,
    width,
    height,
    rec,
    cost,
    minimum,
    cap,
    support,
    angle,
    protect,
    subset,
):
    result = np.zeros((len(table), 2))
    for j in range(len(table)):
        a, i, b, s, k, _ = table[j]
        short = p[b, 1] - p[a, 1] <= 80
        if subset == 1 and not short or subset == 2 and short:
            continue
        if subset == 3 and b - a != 1 or subset == 4 and b - a == 1:
            continue
        x, y = p[i]
        best = minimum
        for m in range(1, len(fan.MOVES)):
            length = fan.LENGTH[(m - 1) % len(fan.LENGTH)]
            if length > cap or ink[j, m] < support:
                continue
            dx, dy = fan.MOVES[m]
            if protect and dy > room[j]:
                continue
            if dx * meta[j, 10] + dy * meta[j, 11] < angle * length:
                continue
            if dx * meta[j, 8] + dy * meta[j, 9] < -0.35 * length:
                continue
            # Require a return stroke to have some separation in depth.
            if dy < 1.0 and dx * (x - p[i - s, 0]) < 0.0:
                continue
            loss = scores[j, m, 2]
            gain = scores[j, m, 1]
            merit = rec * gain - loss - cost * length
            if merit <= best:
                continue
            xx = np.round(x + dx, 2)
            yy = np.round(y + s * dy, 2)
            if not 0 <= xx < width or not 0 <= yy < height:
                continue
            if yy // 1600 != y // 1600 or (yy - y) * s < 0.0:
                continue
            if xx == x and yy == y:
                continue
            if dy == 0 and yy != y:
                yy = y
            result[j, 0] = xx - x
            result[j, 1] = yy - y
            best = merit
    return result


def read(a, key, curves):
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    table, _ = fan.anchors(p, lim)
    with np.load(a.data / (key + ".npz")) as v:
        if not np.array_equal(table, v["table"]):
            raise ValueError(f"Changed stroke ends for {key}")
        m = v["meta"]
        ink = inspect(v["x"], m)
    scores = np.load(a.pred / (key + ".npy")).astype(np.float32)
    if scores.shape != (len(table), len(fan.MOVES), 6) or not np.isfinite(scores).all():
        raise ValueError(key)
    with Image.open(a.paths[key]) as im:
        width, height = im.size
    room = depth_apply.clearances(p, lim, s, table, height)
    part_numbers = np.arange(len(s)) - np.searchsorted(s, s)
    distances = np.full((len(table), 2), np.inf)
    if any("_" in name for name in a.variants):
        distances = track_margin.past_edge(key, a.test, p, table)
    return (p, table, m, scores, ink, room, width, height), s, part_numbers, distances


def apply(curves, inputs, name):
    args, slots, parts, distances = inputs
    p, table = args[:2]
    name, _, rule = name.partition("_")
    moves = pick(*args, *OPTIONS[name])
    if rule and len(moves):
        margin = np.where(moves[:, 0] < 0, distances[:, 0], distances[:, 1])
        if rule.startswith("past"):
            rule = rule[4:]
            cutoff, _, fallback = rule.partition("v")
            near = (distances > float(cutoff)) & (distances < 70.0)
            risk = (margin > float(cutoff)) & (margin < 70.0)
            vertical = np.abs(moves[:, 0]) < 2
            risk[vertical] = near[vertical].any(axis=1)
        elif rule.startswith("both"):
            margin = np.abs(distances).min(1)
            rule = rule[4:]
            cutoff, _, fallback = rule.partition("v")
            risk = margin < float(cutoff)
        else:
            margin = np.abs(margin)
            vertical = np.abs(moves[:, 0]) < 2
            margin[vertical] = np.abs(distances[vertical]).min(1)
            cutoff, _, fallback = rule.partition("v")
            risk = margin < float(cutoff)
        if fallback:
            moves[risk] = pick(*args, *OPTIONS[fallback])[risk]
        else:
            moves[risk] = 0.0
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
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("data", type=Path)
    p.add_argument("pred", type=Path)
    p.add_argument("--test", action="store_true")
    p.set_defaults(variants=list(OPTIONS))
    a = p.parse_args()
    dirs = ("test_images_01", "test_images_02") if a.test else ("train_images_b12",)
    a.paths = {f.stem: f for d in dirs for f in (w.DATA / d).glob("*.tif")}
    inspect(
        np.zeros((0, fan.h.H, fan.h.W, fan.h.C), np.uint8),
        np.zeros((0, 16), np.float32),
    )
    pick(
        np.zeros((2, 2)),
        np.zeros((0, 6), np.int32),
        np.zeros((0, 16), np.float32),
        np.zeros((0, len(fan.MOVES), 6), np.float32),
        np.zeros((0, len(fan.MOVES)), np.float32),
        np.zeros(0),
        10,
        10,
        *OPTIONS["short"],
    )
    screen.execute(a, read, apply)
