"""Select non-overlapping lateral dilations using predicted coverage changes."""

import argparse
from pathlib import Path
from numba import njit
import numpy as np
from PIL import Image

import archive
import bundle
import hinge as h
import reach
import screen
import track_margin
import wells as w


# Recall weight, cost of loss, movement penalty, minimal change,
# fraction of the predicted movement, maximum distance, subset.
OPTIONS = {
    "regular": (1.00, 1.00, 0.002, 0.020, 0.88, 16.0, 0),
    "soft": (1.12, 1.08, 0.004, 0.012, 0.57, 13.0, 0),
    "strict": (1.10, 1.18, 0.007, 0.08, 0.64, 13.0, 0),
    "full": (1.00, 1.00, 0.001, 0.005, 0.96, 19.0, 0),
    "short": (1.10, 1.08, 0.004, 0.012, 0.65, 15.0, 1),
    "long": (1.10, 1.08, 0.004, 0.012, 0.65, 15.0, 2),
    "mild": (1.06, 1.08, 0.002, 0.012, 0.42, 11.0, 0),
    "pull": (0.74, 1.00, 0.002, 0.015, 0.79, 15.0, 0),
    "push": (1.42, 1.01, 0.002, 0.015, 0.84, 19.0, 0),
    "small": (1.00, 1.08, 0.006, 0.012, 0.68, 8.0, 0),
    "sure": (1.25, 1.16, 0.002, 0.19, 0.77, 16.0, 0),
    "tight": (1.11, 1.14, 0.012, 0.020, 0.69, 11.0, 0),
}


@njit(cache=True)
def adjust(
    p, lim, arc, table, score, width, rec, risk, cost, threshold, amp, maximum, subset
):
    g = np.zeros(len(table))
    shift = np.zeros(len(table))
    for j in range(len(table)):
        a, i, b, s, part, _ = table[j]
        depth = p[lim[part + 1] - 1, 1] - p[lim[part], 1]
        if subset == 1 and depth > 80 or subset == 2 and depth <= 80:
            continue
        scale, _ = h.warp_weights(p, arc, a, i, b, s, arc[i], p[i, 0])
        for z in range(1, len(h.END_MOVES)):
            x = h.END_MOVES[z, 0]
            if x < -15 or abs(x) > maximum:
                continue
            delta = score[j, z]
            gain = delta[0] + rec * delta[1] - risk * (delta[2] + rec * delta[3])
            merit = gain - cost * (x * scale) ** 2 - threshold
            if merit > g[j]:
                g[j] = merit
                shift[j] = amp * x
    out = p.copy()
    used = np.zeros(len(p), np.bool_)
    slack = (arc[lim[1:] - 1] - arc[lim[:-1]]) - 63.0
    count = 0
    for j in np.argsort(-g):
        if g[j] <= 0:
            break
        a, i, b, s, part, _ = table[j]
        d = shift[j]
        if used[a : b + 1].any() or slack[part] + 2 * d < 0:
            continue
        valid = True
        for u in range(a + 1, b):
            wx, _ = h.warp_weights(p, arc, a, i, b, s, arc[u], p[u, 0])
            x = np.round(p[u, 0] + wx * d, 2)
            if x < 0 or x >= width:
                valid = False
                break
            out[u, 0] = x
        if valid:
            for u in range(a, b):
                if (
                    out[u, 1] == out[u + 1, 1]
                    and (out[u, 0] - out[u + 1, 0]) * (p[u, 0] - p[u + 1, 0]) <= 0
                ):
                    valid = False
                    break
        if not valid:
            out[a + 1 : b] = p[a + 1 : b]
            continue
        slack[part] += 2 * min(0.0, d)
        used[a : b + 1] = True
        count += 1
    return out, count


def read(a, key, curves):
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    origin = p
    if a.anchor:
        origin, lengths, owners = w.metric._flat(archive.load(a.anchor, key))
        if not (
            np.array_equal(n, lengths)
            and np.array_equal(owners, s)
            and np.array_equal(origin[:, 1], p[:, 1])
        ):
            raise ValueError("Endpoint update changed depth or vertices")
    table, arc = reach.anchors(origin, lim)
    with np.load(a.data / (key + ".npz")) as f:
        if not np.array_equal(f["table"], table):
            raise ValueError("Positions differ")
    score = np.load(a.pred / (key + ".npy")).astype(np.float32)
    if score.shape != (len(table), len(h.END_MOVES), 6) or not np.isfinite(score).all():
        raise ValueError(key)
    with Image.open(a.paths[key]) as scan:
        width = scan.width
    if a.anchor:
        changed = np.r_[0, np.cumsum(origin[:, 0] != p[:, 0])]
        separate = changed[table[:, 2] + 1] == changed[table[:, 0]]
        table = table[separate]
        score = score[separate]
    room = track_margin.proximity(key, a.test, p, table)
    return p, lim, s, arc, table, score, width, room


def apply(curves, inputs, variant):
    p, lim, s, arc, table, score, width, room = inputs
    if "_" in variant:
        variant, radius = variant.split("_")
        keep = room > float(radius)
        table = table[keep]
        score = score[keep]
    target, n = adjust(p, lim, arc, table, score, width, *OPTIONS[variant])
    return (bundle.split(target, lim, s, len(curves)) if n else curves), n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    screen.add(parser)
    parser.add_argument("data", type=Path)
    parser.add_argument("pred", type=Path)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--anchor", type=Path)
    parser.set_defaults(variants=list(OPTIONS))
    a = parser.parse_args()
    folders = ("test_images_01", "test_images_02") if a.test else ("train_images_b12",)
    a.paths = {f.stem: f for path in folders for f in (w.DATA / path).glob("*.tif")}
    adjust(
        np.zeros((2, 2)),
        np.array([0, 2], np.int64),
        np.zeros(2),
        np.empty((0, 6), np.int32),
        np.empty((0, len(h.END_MOVES), 6), np.float32),
        1000,
        *OPTIONS["regular"],
    )
    screen.execute(a, read, apply)
