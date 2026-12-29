"""Apply local movements in scan coordinates to all parts of a turning stroke."""

import argparse
from pathlib import Path

from numba import njit
import numpy as np
from PIL import Image

import bundle
import flanks
import screen
import track_margin
import wells as w


# Recall weight, loss penalty, cost per pixel, threshold, amplitude, movement limit.
OPTIONS = {
    "gentle": (1.0, 1.08, 0.020, 0.040, 0.63, 3.35),
    "quiet": (1.0, 1.04, 0.014, 0.027, 0.73, 5.1),
    "middle": (1.0, 1.0, 0.011, 0.02, 0.80, 7.5),
    "pick": (1.0, 1.09, 0.005, 0.15, 0.94, 10.0),
    "support": (0.72, 1.03, 0.010, 0.025, 0.79, 7.5),
    "eager": (1.1, 1.0, 0.005, 0.012, 0.92, 10.0),
    "stretch": (1.36, 1.05, 0.01, 0.03, 0.83, 7.5),
    "precise": (0.56, 1.05, 0.013, 0.03, 0.75, 5.1),
    "subtle": (1.0, 1.11, 0.008, 0.010, 0.38, 5.1),
    "detail": (0.98, 1.0, 0.003, 0.006, 0.65, 3.35),
    "confident": (1.0, 1.2, 0.024, 0.18, 0.75, 7.5),
    "nudge": (0.95, 1.02, 0.010, 0.02, 0.72, 2.1),
    "tempered": (1.15, 1.05, 0.011, 0.025, 0.5, 5.1),
    "modest": (1.28, 1.04, 0.012, 0.022, 0.61, 3.35),
    "dim": (1.23, 1.06, 0.014, 0.023, 0.30, 5.1),
}


@njit(cache=True)
def choose(table, scores, margin, rec, risk, cost, minimum, amp, limit, guard, kind):
    moves = np.zeros(len(table))
    for row in range(len(table)):
        best = minimum
        for j in range(1, len(flanks.MOVES)):
            d = flanks.MOVES[j]
            if abs(d) > limit or kind == 1 and d < 0 or kind == 2 and d > 0:
                continue
            if d > 0 and margin[row] < guard:
                continue
            pos, gain, neg, loss, pg, pl = scores[row, j]
            merit = pos + rec * gain - risk * (neg + rec * loss) - cost * abs(d)
            if merit > best:
                best = merit
                moves[row] = d * table[row, 3] * amp
    return moves


@njit(cache=True)
def warp(p, lim, length, table, base, order, loc, parts, width, moves):
    dx = np.zeros(len(p))
    total = np.zeros(len(p))
    for row in range(len(table)):
        if moves[row] == 0.0:
            continue
        i = table[row, 1]
        x, y = p[i]
        q = loc[i]
        for step in (1, -1):
            j = q if step == 1 else q - 1
            while 0 <= j < len(p):
                k = order[j]
                if base[k] != base[i] or abs(p[k, 1] - y) >= flanks.RY:
                    break
                if length[parts[k]] > 48.1:
                    t = flanks.weight(p[k, 0] - x, p[k, 1] - y)
                    dx[k] += moves[row] * t
                    total[k] += t
                j += step
    out = p.copy()
    edits = 0
    for u in range(len(lim) - 1):
        a, b = lim[u], lim[u + 1]
        touched = 0
        invalid = False
        for i in range(a, b):
            if abs(dx[i]) < 0.004:
                continue
            x = np.round(p[i, 0] + dx[i] / max(1.0, total[i]), 2)
            if not 0.0 <= x < width:
                invalid = True
                break
            if x != p[i, 0]:
                out[i, 0] = x
                touched += 1
        if not touched:
            continue
        arc = 0.0
        for j in range(a + 1, b):
            d = out[j, 0] - out[j - 1, 0]
            e = p[j, 1] - p[j - 1, 1]
            if (
                d == 0.0
                and e == 0.0
                or abs(e) < 0.001
                and d * (p[j, 0] - p[j - 1, 0]) < 0
            ):
                invalid = True
                break
            arc += np.hypot(d, e)
        if invalid or arc < 48.1:
            out[a:b] = p[a:b]
        else:
            edits += touched
    return out, edits


def indices(p, lim, slots, arcs):
    length = arcs[lim[1:] - 1] - arcs[lim[:-1]]
    parts = np.repeat(np.arange(len(slots)), np.diff(lim))
    base = slots[parts] * 10000 + (p[:, 1] // 1600).astype(np.int64)
    order = np.lexsort((p[:, 1], base))
    loc = np.empty_like(order)
    loc[order] = np.arange(len(order))
    return length, base, order, loc, parts


def read(a, key, curves):
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    table, arc, travel = flanks.anchors(p, lim, s)
    scores = np.load(a.pred / (key + ".npy")).astype(np.float32)
    if (
        scores.shape != (len(table), len(flanks.MOVES), 6)
        or not np.isfinite(scores).all()
    ):
        raise ValueError(key)
    if a.data:
        with np.load(a.data / (key + ".npz")) as z:
            if not np.array_equal(z["table"], table):
                raise ValueError(f"Input has changed in {key}")
    with Image.open(a.paths[key]) as im:
        width = im.width
    margin = track_margin.proximity(key, a.test, p, table)
    return p, lim, s, table, scores, margin, travel, indices(p, lim, s, arc), width


def select(inputs, name):
    p, lim, s, table, scores, margin, travel, index, width = inputs
    policy, _, how = name.partition("_")
    kind = {"out": 1, "in": 2}.get(how, 0)
    guard = float(how[1:]) if how.startswith("g") else 44.0
    moves = choose(table, scores, margin, *OPTIONS[policy], guard, kind)
    if how in ("short", "long"):
        deep = p[table[:, 2], 1] - p[table[:, 0], 1] > 80.0
        moves[deep if how == "short" else ~deep] = 0.0
    if how in ("few", "many"):
        big = travel > 5000
        moves[big if how == "few" else ~big] = 0.0
    if how == "both":
        moves[margin < guard] = 0.0
    if len(moves) and how in ("steady", "soft", "local", "tame", "low", "loose"):
        raw = choose(
            table, scores, np.full(len(table), np.inf), *OPTIONS["middle"], 44.0, 0
        )
        d = abs(raw).mean()
        x = abs((raw * table[:, 3]).mean())
        # A broad one-sided prediction on most tips of a scan can be a
        # response to print style. Reduce or suppress that systematic motion.
        scale = min(
            np.clip((1.36 - d) / 0.46, 0.0, 1.0), np.clip((0.72 - x) / 0.30, 0.0, 1.0)
        )
        if how == "soft":
            scale = min(
                np.clip((1.52 - d) / 0.85, 0.0, 1.0),
                np.clip((0.72 - x) / 0.42, 0.0, 1.0),
            )
        if how == "low":
            scale = min(
                np.clip((1.1 - d) / 0.45, 0.0, 1.0),
                np.clip((0.60 - x) / 0.26, 0.0, 1.0),
            )
        if how == "loose":
            scale = np.clip((0.82 - x) / 0.33, 0.0, 1.0)
        if how == "local":
            scale = np.clip((0.70 - x) / 0.29, 0.0, 1.0)
            moves[(moves * table[:, 3] < 0) & (d > 0.68)] *= 0.38
        if how == "tame":
            moves *= np.where(travel < 16000, 1.0, 0.58)
        moves *= scale
    return moves


def update(curves, inputs, moves):
    p, lim, s, table, scores, margin, travel, index, width = inputs
    if not np.count_nonzero(moves):
        return curves, 0
    length, *other = index
    out, n = warp(p, lim, length, table, *other, width, moves)
    return (bundle.split(out, lim, s, len(curves)) if n else curves), n


def apply(curves, inputs, name):
    return update(curves, inputs, select(inputs, name))


def setup(parser):
    screen.add(parser)
    parser.add_argument("pred", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--test", action="store_true")
    parser.set_defaults(
        variants=list(OPTIONS)
        + ["middle_out", "middle_in", "middle_short", "middle_long"]
    )
    a = parser.parse_args()
    folders = ["test_images_01", "test_images_02"] if a.test else ["train_images_b12"]
    a.paths = {p.stem: p for d in folders for p in (w.DATA / d).glob("*.tif")}
    table = np.empty((0, 6), np.int32)
    ids = np.zeros(2, np.int64)
    choose(
        table,
        np.zeros((0, len(flanks.MOVES), 6), np.float32),
        np.zeros(0),
        *OPTIONS["middle"],
        40.0,
        0,
    )
    warp(
        np.ones((2, 2)),
        np.array([0, 2]),
        np.ones(1),
        table,
        ids,
        ids,
        ids,
        ids,
        128,
        np.zeros(0),
    )
    return a


if __name__ == "__main__":
    screen.execute(setup(argparse.ArgumentParser(description=__doc__)), read, apply)
