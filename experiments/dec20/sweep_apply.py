"""Shorten selected reversals and preserve all fixed points beyond them."""

import argparse
from pathlib import Path

from numba import njit
import numpy as np

import bundle
import screen
import sweep
import wells as w

# Recall weight, cost multiplier, fixed cost, cost by amount, event threshold,
# maximum change in a single reversal, fraction of the change to apply.
CHOICES = {
    "tight": (1.0, 1.30, 0.40, 0.014, 0.04, 21.0, 1.0),
    "sure": (1.0, 1.22, 0.17, 0.008, 0.025, 31.5, 1.0),
    "plain": (1.0, 1.0, 0.04, 0.003, 0.0, 22.0, 1.0),
    "near": (1.0, 1.0, 0.014, 0.001, -0.05, 6.0, 1.0),
    "mobile": (0.92, 1.0, 0.025, 0.003, -0.10, 46.0, 1.0),
    "soft": (1.12, 1.02, 0.018, 0.002, -0.01, 14.0, 0.74),
    "major": (1.0, 1.25, 0.65, 0.014, 0.085, 46.0, 0.78),
    "surety": (1.0, 1.5, 0.82, 0.025, 0.18, 46.0, 1.0),
    "small": (0.90, 1.1, 0.08, 0.01, 0.025, 6.0, 0.82),
    "choose": (1.18, 1.05, 0.008, 0.002, 0.01, 6.0, 0.85),
    "regular": (0.75, 1.0, 0.05, 0.005, 0.0, 14.0, 0.90),
    "close": (0.66, 1.04, 0.01, 0.001, 0.01, 4.0, 1.0),
    "quality": (1.15, 1.05, 0.23, 0.015, 0.05, 21.0, 0.65),
    "support": (1.0, 1.09, 0.04, 0.01, 0.035, 31.5, 0.70),
    "slight": (1.0, 1.27, 0.12, 0.005, 0.06, 46.0, 0.20),
    "select": (1.0, 1.35, 0.41, 0.006, 0.14, 46.0, 0.38),
    "peak": (1.0, 1.4, 0.80, 0.014, 0.22, 46.0, 0.50),
    "larger": (1.0, 1.5, 1.6, 0.012, 0.29, 46.0, 0.91),
    "tiny": (1.0, 1.6, 0.08, 0.02, 0.065, 6.0, 0.65),
    "taper": (1.0, 1.4, 0.1, 0.01, 0.14, 9.5, 0.58),
    "cautious": (1.25, 1.45, 0.1, 0.006, 0.14, 14.0, 0.45),
    "slim": (1.5, 1.3, 0.06, 0.008, 0.06, 46.0, 0.30),
    "favor": (2.0, 1.15, 0.06, 0.012, 0.10, 46.0, 0.46),
    "trim": (3.0, 1.12, 0.14, 0.005, 0.13, 46.0, 0.62),
    "strong": (1.0, 1.1, 0.18, 0.005, 0.29, 46.0, 0.77),
    "proof": (1.28, 1.5, 1.0, 0.02, 0.32, 31.5, 0.70),
    "long": (1.05, 1.5, 1.0, 0.02, 0.25, 31.5, 0.65),
    "minor": (1.0, 1.27, 0.12, 0.005, 0.17, 14.0, 0.32),
}


@njit(cache=True)
def rank(table, reach, z, rec, mul, minimum, penalty, odds, limit, amt):
    value = np.zeros(len(table))
    depth = np.zeros(len(table))
    for i in range(len(z)):
        for j, r in enumerate(sweep.DIST):
            if r > reach[i] or r > limit:
                break
            p, g, n, lost, pos, neg = z[i, j]
            if pos - neg < odds:
                continue
            net = p + rec * g - mul * (n + rec * lost) - penalty * r - minimum
            if net > value[i]:
                value[i] = net
                depth[i] = r * amt
    return value, depth


@njit(cache=True)
def select(p, lim, arc, table, value, depth):
    total = np.zeros(len(lim) - 1)
    chosen = np.full(len(p), -1, np.int32)
    blocked = np.zeros(len(p), np.bool_)
    events = 0
    eligible = np.flatnonzero(value > 0)
    for k in np.argsort(-value[eligible]):
        r = eligible[k]
        low, i, high, _, part, win = table[r]
        a, b, x, u, v, s, t = sweep.cut(p, arc, table[r], depth[r])
        if a == i or b == i or u > v or u < win * 1600 + 1 or v > win * 1600 + 1599:
            continue
        if blocked[a : b + 1].any():
            continue
        shrink = t - s - (v - u)
        remaining = arc[high] - arc[low] - total[part] - shrink
        if remaining < 68.0 or remaining < 0.75 * (arc[high] - arc[low]):
            continue
        if shrink <= 0 or v - u > 12.0:
            continue
        chosen[a] = r
        blocked[a : b + 1] = True
        total[part] += shrink
        events += 1
    return chosen, events


@njit(cache=True)
def assemble(p, lim, arc, table, depth, chosen, count):
    q = np.empty((len(p) + 2 * count, 2))
    offsets = np.zeros_like(lim)
    n = 0
    for j in range(len(lim) - 1):
        k = lim[j]
        while k < lim[j + 1]:
            q[n, :] = p[k, :]
            n += 1
            if chosen[k] < 0:
                k += 1
                continue
            r = chosen[k]
            a, b, x, u, v, _, _ = sweep.cut(p, arc, table[r], depth[r])
            ax = round(x, 2)
            for y in (u, v):
                ay = round(y, 2)
                if ay < p[k, 1] or ay > p[b, 1]:
                    continue
                if (q[n - 1, 0] == ax and q[n - 1, 1] == ay) or (
                    p[b, 0] == ax and p[b, 1] == ay
                ):
                    continue
                q[n, 0] = ax
                q[n, 1] = ay
                n += 1
            k = b
        offsets[j + 1] = n
    return q[:n], offsets


def read(a, key, curves):
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    table, reach, arc = sweep.anchors(p, lim, a.test)
    with np.load(a.root / (key + ".npz")) as d:
        if not np.array_equal(table, d["table"]):
            raise ValueError("Wrong anchors")
    z = np.load(a.scores / (key + ".npy")).astype(np.float32)
    if not np.isfinite(z).all() or z.shape != (len(table), len(sweep.DIST), 6):
        raise ValueError("Corrupt scores")
    return p, lim, s, table, reach, arc, z


def apply(curves, inputs, setting):
    p, lim, s, table, reach, arc, z = inputs
    base, _, method = setting.partition("_")
    value, depth = rank(table, reach, z, *CHOICES[base])
    if method:
        begin, stop = lim[:-1], lim[1:] - 1
        h = p[stop, 1] - p[begin, 1]
        length = arc[stop] - arc[begin]
        kind = {
            "short": h <= 95.0,
            "brief": h <= 32.0,
            "partial": h <= 350.0,
            "flat": length > h * 12.0,
            "steep": length > h * 20.0,
            "smooth": length < h * 5.0,
            "block": (h <= 100.0) | (length > h * 22.0),
        }[method]
        value[~kind[table[:, 4]]] = 0.0
    if not np.any(value > 0.0):
        return curves, 0
    chosen, num = select(p, lim, arc, table, value, depth)
    if not num:
        return curves, 0
    q, offset = assemble(p, lim, arc, table, depth, chosen, num)
    if np.min(np.diff(offset)) < 2 or not np.isfinite(q).all():
        raise ValueError("Invalid reconstruction")
    return bundle.split(q, offset, s, len(curves)), num


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("root", type=Path)
    p.add_argument("scores", type=Path)
    p.add_argument("--test", action="store_true")
    p.set_defaults(variants=list(CHOICES))
    a = p.parse_args()
    if a.test and any(not name.endswith("_partial") for name in a.variants):
        raise ValueError("The test features cover reversals on partial trajectories")
    path = next(a.root.glob("*.npz"))
    with np.load(path) as d:
        table = d["table"][:0]
    pts = np.zeros((2, 2))
    lim = np.array([0, 2], dtype=np.int64)
    z = np.zeros((0, len(sweep.DIST), 6), np.float32)
    v, q = rank(table, np.zeros(0), z, *CHOICES["plain"])
    chosen, n = select(pts, lim, np.zeros(2), table, v, q)
    assemble(pts, lim, np.zeros(2), table, q, chosen, n)
    screen.execute(a, read, apply)
