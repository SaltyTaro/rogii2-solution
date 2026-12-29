"""Move the two arms consistently, retaining a monotone path through each turn."""

import argparse
from pathlib import Path

from numba import njit
import numpy as np
import archive
import bundle
import flanks
import flanks_apply as fa
import mesh_apply
import screen
import track_margin
import unfold
import wells as w

# Recall weight, cost, confidence, lateral gain, vertical gain, opening gain.
OPTIONS = {
    "fine": (1.1, 0.010, 0.025, 0.34, 0.36, 0.36),
    "regular": (1.14, 0.014, 0.036, 0.58, 0.57, 0.55),
    "strong": (1.1, 0.018, 0.040, 0.82, 0.78, 0.72),
    "outward": (1.48, 0.013, 0.035, 0.53, 0.52, 0.5),
    "conserve": (0.86, 0.012, 0.03, 0.48, 0.56, 0.50),
    "expand": (1.12, 0.009, 0.028, 0.0, 0.0, 0.60),
    "expandextra": (1.16, 0.009, 0.02, 0.0, 0.0, 0.95),
    "depth": (1.13, 0.012, 0.023, 0.0, 0.54, 0.0),
    "ample": (1.13, 0.009, 0.018, 0.0, 0.82, 0.0),
    "lateral": (1.16, 0.014, 0.025, 0.53, 0.0, 0.0),
    "bigger": (1.42, 0.014, 0.025, 0.65, 0.0, 0.0),
    "small": (1.16, 0.018, 0.028, 0.32, 0.0, 0.0),
    "both": (1.15, 0.012, 0.026, 0.0, 0.53, 0.5),
    "cut": (0.9, 0.009, 0.017, 0.51, 0.0, 0.0),
}


def read(a, key, curves):
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    table, arc, travel = flanks.anchors(p, lim, s)
    scores = np.load(a.pred / (key + ".npy")).astype(np.float32)
    if (
        scores.shape != (len(table), len(unfold.MOVES), 6)
        or not np.isfinite(scores).all()
    ):
        raise ValueError(key)
    if a.data:
        with np.load(a.data / (key + ".npz")) as z:
            if not np.array_equal(z["table"], table):
                raise ValueError(f"Input has changed in {key}")
    margin = track_margin.proximity(key, a.test, p, table)
    prior = None
    if a.earlier:
        old, lengths, ids = w.metric._flat(archive.load(a.earlier, key))
        if not (
            np.array_equal(n, lengths)
            and np.array_equal(s, ids)
            and np.array_equal(p[:, 1], old[:, 1])
        ):
            raise ValueError(f"Different parent for {key}")
        prior = old
    return p, lim, s, table, scores, margin, travel, fa.indices(p, lim, s, arc), prior


@njit(cache=True)
def choose(
    table, scores, margin, rec, cost, threshold, amp_x, amp_y, amp_o, guard, side
):
    ret = np.zeros((len(table), 3))
    for r in range(len(table)):
        peak = np.zeros(3)
        sign = table[r, 3]
        for j in range(1, len(unfold.MOVES)):
            x, y, z = unfold.MOVES[j]
            d = 0 if x else (1 if y else 2)
            if x > 0 and margin[r] < guard or side * x < 0:
                continue
            unit = abs(x) + 2.8 * abs(y) + 2.5 * abs(z)
            pos, gain, neg, loss, win, lose = scores[r, j]
            val = pos + rec * gain - 1.055 * (neg + rec * loss) - cost * unit
            merit = val - threshold
            if merit > peak[d]:
                peak[d] = merit
                ret[r, d] = (x * amp_x * sign + y * amp_y + z * amp_o) * min(
                    1.0, merit / 0.06
                )
    return ret


@njit(cache=True)
def warp(p, length, table, base, order, loc, parts, moves):
    delta = np.zeros_like(p)
    counts = np.zeros(len(p))
    for r in range(len(table)):
        dx, dy, h = moves[r]
        if abs(dx) + abs(dy) + abs(h) < 0.005:
            continue
        i = table[r, 1]
        x, y = p[i]
        q = loc[i]
        for step in (1, -1):
            j = q if step == 1 else q - 1
            while 0 <= j < len(p):
                k = order[j]
                if base[k] != base[i] or abs(p[k, 1] - y) >= unfold.RY:
                    break
                if length[parts[k]] > 88.0:
                    u, v = unfold.weights(p[k, 0] - x, p[k, 1] - y)
                    delta[k, 0] += dx * u
                    delta[k, 1] += dy * u + h * v
                    counts[k] += u
                j += step
    for k in range(len(p)):
        delta[k] /= max(1.0, counts[k])
    return delta


def field(inputs, name):
    p, lim, s, table, scores, margin, travel, index, prior = inputs
    option, _, flag = name.partition("_")
    direction = {"in": -1, "out": 1}.get(flag, 0)
    m = choose(table, scores, margin, *OPTIONS[option], 46.0, direction)
    if len(m):
        if flag == "short":
            m[(p[table[:, 2], 1] - p[table[:, 0], 1]) > 80.0] = 0.0
        if flag == "long":
            m[(p[table[:, 2], 1] - p[table[:, 0], 1]) <= 80.0] = 0.0
        if flag == "high":
            m[travel < 3500] = 0.0
        if flag == "low":
            m[travel >= 3500] = 0.0
        if flag == "near":
            m[margin >= 46] = 0.0
        if flag == "wide":
            m[margin < 46] = 0.0
        if flag == "guard":
            m[margin < 24] = 0.0
        if flag == "clip":
            m[np.abs(m[:, 0]) > 4.5] = 0.0
        if flag != "open":
            # Suppress large systematic corrections of a whole scan.
            bias = abs((m[:, 0] * table[:, 3]).mean())
            m[:, 0] *= np.clip((0.66 - bias) / 0.35, 0.0, 1.0)
            for d in (1, 2):
                m[:, d] *= np.clip((0.32 - abs(m[:, d].mean())) / 0.19, 0.0, 1.0)
    return warp(p, index[0], table, *index[1:], m)


def apply(curves, inputs, name):
    p, lim, s = inputs[:3]
    moves = field(inputs, name)
    out, n = mesh_apply.shift(p, lim, moves, 1.0, 0.55)
    if inputs[-1] is not None:
        old = inputs[-1]
        touched = old[:, 0] != p[:, 0]
        keep = np.repeat(np.logical_or.reduceat(touched, lim[:-1]), np.diff(lim))
        out[keep] = old[keep]
        n = np.count_nonzero(np.any(p != out, axis=1))
    return (bundle.split(out, lim, s, len(curves)) if n else curves), n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("pred", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument(
        "--earlier",
        type=Path,
        help="Parallel pen corrections on this parent. Keep the whole stroke if modified.",
    )
    p.add_argument("--test", action="store_true")
    p.set_defaults(variants=list(OPTIONS))
    a = p.parse_args()
    table = np.empty((0, 6), np.int32)
    ids = np.zeros(2, np.int64)
    moves = choose(
        table,
        np.zeros((0, len(unfold.MOVES), 6), np.float32),
        np.zeros(0),
        *OPTIONS["regular"],
        46.0,
        0,
    )
    q = np.ones((2, 2))
    warp(q, np.ones(1), table, ids, ids, ids, ids, moves)
    mesh_apply.shift(q, np.array([0, 2]), q * 0.0, 1.0, 0.55)
    screen.execute(a, read, apply)
