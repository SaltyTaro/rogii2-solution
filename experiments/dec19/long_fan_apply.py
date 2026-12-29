"""Check the length of a continuation against a wider view of the same scan."""

import argparse
from pathlib import Path

import numpy as np
from numba import njit
from PIL import Image

import archive
import fan
import fan_apply
import screen
import track_margin
import wells as w

# Limit, minimum length from the first model, allowed change in direction,
# maximum distance past an estimated edge, loss penalty, extra evidence,
# minimum support in the wider foreground map.
OPTIONS = {
    "align": (32, 15, 16, 32.0, 1.12, 0.8, 0.48),
    "calm": (24, 15, 16, 32.0, 1.14, 0.8, 0.46),
    "strict": (32, 15, 1, 32.0, 1.32, 1.2, 0.58),
    "same": (32, 15, 1, 34.0, 1.07, 0.8, 0.45),
    "range": (32, 15, 16, 25.0, 1.12, 0.8, 0.48),
    "middle": (32, 15, 16, 30.0, 1.12, 0.8, 0.48),
    "near": (32, 15, 16, 35.0, 1.12, 0.8, 0.48),
    "track": (32, 15, 16, 38.0, 1.12, 0.8, 0.48),
    "less": (32, 11, 16, 32.0, 1.1, 0.7, 0.45),
    "short": (24, 8, 16, 32.0, 1.1, 0.7, 0.45),
    "loose": (32, 8, 31, 32.0, 1.04, 0.45, 0.42),
    "visible": (32, 11, 16, 32.0, 1.14, 0.7, 0.74),
    "smooth": (24, 11, 1, 28.0, 1.14, 0.7, 0.64),
    "outside": (32, 15, 16, -5.0, 1.12, 0.8, 0.48),
    # Check full length at a border, including any extension in depth.
    "arc": (32, 11, 16, 32.0, 1.10, 0.7, 0.45, True),
    "arc24": (24, 8, 16, 32.0, 1.10, 0.7, 0.45, True),
    "narrow": (24, 8, 16, 28.0, 1.10, 0.7, 0.45, True),
    "tight": (24, 11, 16, 24.0, 1.18, 0.9, 0.5, True),
    "light": (24, 8, 16, 32.0, 1.04, 0.45, 0.42, True),
}


@njit(cache=True)
def propose(
    p,
    table,
    prior,
    score,
    ink,
    distances,
    width,
    height,
    limit,
    smallest,
    angle,
    cap,
    risk,
    threshold,
    support,
    full_length=False,
):
    result = prior.copy()
    count = 0
    alignment = np.cos(angle * np.pi / 180)
    for j in range(len(table)):
        oldx, oldy = prior[j]
        orig = np.hypot(oldx, oldy)
        if orig < smallest:
            continue
        a, i, b, s, k, _ = table[j]
        x, y = p[i]
        best = threshold
        for r in range(len(fan.DIRECTION)):
            u, v = fan.DIRECTION[r]
            if u * oldx + v * s * oldy < alignment * orig:
                continue
            if v < 0.01 and u * (x - p[i - s, 0]) < 0:
                continue
            # A long ray must improve coverage beyond the shorter version
            # at the same angle. Ignore strokes that would be extended into
            # the neighbouring track.
            side = distances[j, int(u >= 0)]
            if u == 0:
                side = max(
                    distances[j, 0] if distances[j, 0] < 70 else -np.inf,
                    distances[j, 1] if distances[j, 1] < 70 else -np.inf,
                )
            short_score = 0.0
            for q in range(len(fan.LENGTH)):
                length = 2 * fan.LENGTH[q]
                h = 1 + r * len(fan.LENGTH) + q
                value = score[j, h, 1] - risk * score[j, h, 2] - 0.035 * length
                if length <= max(12, orig + 2.01):
                    short_score = max(short_score, value)
                    continue
                if length > limit or ink[j, h] < support:
                    continue
                if value - short_score <= best:
                    continue
                reach = length if full_length else abs(u) * length
                if side < 70 and side + reach > cap:
                    continue
                xx = np.round(x + length * u, 2)
                yy = y if v == 0.0 else np.round(y + length * v * s, 2)
                if (
                    yy // 1600 != y // 1600
                    or not 0 <= xx < width
                    or not 0 <= yy < height
                ):
                    continue
                best = value - short_score
                result[j, 0] = xx - x
                result[j, 1] = yy - y
        if best > threshold:
            count += 1
    return result, count


def earlier(before, prior, table):
    p, n, s = w.metric._flat(before)
    z, n1, s1 = w.metric._flat(prior)
    if not np.array_equal(s, s1):
        raise ValueError("Curve layout changed")
    end = n1.cumsum()
    start = end - n1
    keep = np.ones(len(z), bool)
    dx = np.where(table[:, 3] < 0, start[table[:, 4]], end[table[:, 4]] - 1)
    diff = z[dx] - p[table[:, 1]]
    keep[dx[np.any(diff != 0, axis=1)]] = False
    if (
        not np.array_equal(z[keep], p)
        or np.any(n1 < n)
        or (len(diff) and np.hypot(*diff.T).max() > 16.1)
    ):
        raise ValueError("Unexpected changes in the initial continuation")
    return p, s, diff


def read(a, key, curves):
    before = archive.load(a.original, key)
    p, n, s = w.metric._flat(before)
    table, _ = fan.anchors(p, np.r_[0, n.cumsum()])
    with np.load(a.data / (key + ".npz")) as z:
        if not np.array_equal(z["table"], table):
            raise ValueError("Changed terminal positions")
        ink = fan_apply.inspect(z["x"], z["meta"])
    scores = np.load(a.pred / (key + ".npy")).astype(np.float32)
    if scores.shape != (len(table), len(fan.MOVES), 6) or not np.isfinite(scores).all():
        raise ValueError("Invalid output scores")
    with Image.open(a.paths[key]) as im:
        width, height = im.size
    p, slots, diff = earlier(before, curves, table)
    margins = track_margin.past_edge(key, a.test, p, table)
    return (
        (p, table, diff, scores, ink, margins, width, height),
        slots,
        np.arange(len(s)) - np.searchsorted(s, s),
    )


def apply(curves, inputs, name):
    args, slots, parts = inputs
    p, table, initial = args[:3]
    moves, count = propose(*args, *OPTIONS[name])
    if not count:
        return curves, 0
    result = [list(c) for c in curves]
    changed = np.flatnonzero(np.any(initial != moves, axis=1))
    if len(changed) != count:
        raise ValueError("Unexpected edit count")
    for j in changed:
        _, i, _, s, k, _ = table[j]
        d, part = slots[k], parts[k]
        q = result[d][part].copy()
        q[0 if s < 0 else -1] = p[i] + moves[j]
        result[d][part] = q
    return result, count


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("original", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("pred", type=Path)
    p.add_argument("--test", action="store_true")
    p.set_defaults(variants=list(OPTIONS))
    a = p.parse_args()
    dirs = ("test_images_01", "test_images_02") if a.test else ("train_images_b12",)
    a.paths = {f.stem: f for d in dirs for f in (w.DATA / d).glob("*.tif")}
    propose(
        np.zeros((2, 2)),
        np.zeros((0, 6), np.int32),
        np.zeros((0, 2)),
        np.zeros((0, len(fan.MOVES), 6), np.float32),
        np.zeros((0, len(fan.MOVES)), np.float32),
        np.zeros((0, 2)),
        10,
        10,
        *OPTIONS["arc24"],
    )
    screen.execute(a, read, apply)
