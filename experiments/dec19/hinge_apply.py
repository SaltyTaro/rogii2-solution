"""Select disjoint deformations with a predicted reduction in uncovered length."""

import argparse
from pathlib import Path
from numba import njit
import numpy as np

import bundle
import hinge
import screen
import wells as w

# Recall weight, cost multiplier, travel cost, minimum evidence,
# blend factor, maximum travel, vertical movement, event evidence.
RECIPES = {
    "subtle": (1.08, 1.06, 0.006, 0.035, 0.50, 8.0, True, 0.1),
    "fine": (1.1, 1.06, 0.003, 0.03, 0.43, 7.0, True, 0.05),
    "balanced": (1.14, 1.12, 0.005, 0.02, 0.61, 8.0, True, 0.14),
    "shrink": (1.0, 1.0, 0.002, 0.005, 0.35, 10.0, True, 0.0),
    "precise": (1.15, 1.2, 0.01, 0.025, 0.54, 7.0, True, 0.15),
    "side": (1.1, 1.08, 0.004, 0.02, 0.55, 8.0, False, 0.12),
    "safe": (1.2, 1.3, 0.015, 0.012, 0.5, 7.0, True, 0.13),
    "local": (1.0, 1.0, 0.002, 0.025, 0.89, 10.0, True, 0.00),
    "net": (1.0, 1.0, 0.001, 0.002, 0.92, 14.0, True, 0.00),
    "cautious": (1.0, 1.16, 0.007, 0.05, 0.76, 8.0, True, 0.0),
    "short": (1.0, 1.0, 0.003, 0.005, 0.75, 4.5, True, 0.08),
    "inward": (0.7, 1.0, 0.002, 0.025, 0.85, 10.0, True, 0.0),
    "outward": (1.4, 1.0, 0.003, 0.025, 0.85, 12.0, True, 0.0),
    "wide": (1.0, 0.94, 0.001, 0.06, 0.97, 14.0, True, 0.0),
    "horizontal": (1.0, 1.0, 0.002, 0.015, 0.87, 10.0, False, 0.0),
    "event": (1.0, 1.0, 0.002, 0.025, 0.86, 10.0, True, 0.55),
    "select": (1.0, 1.12, 0.006, 0.19, 0.86, 12.0, True, 0.12),
    "strong": (1.0, 1.0, 0.002, 0.42, 0.89, 14.0, True, 0.05),
    "small": (1.0, 1.0, 0.004, 0.010, 0.58, 9.0, True, 0.12),
}


@njit(cache=True)
def adjust(
    p, arc, table, score, recall, risk, cost, minimum, amp, maximum, y_move, event
):
    g = np.zeros(len(table))
    cmd = np.zeros(len(table), np.int32)
    for j in range(len(table)):
        a, i, b, s, _, _ = table[j]
        u, v = hinge.factors(p, arc, a, i, b, s)
        for z in range(1, len(hinge.MOVE)):
            dx, dy = hinge.MOVE[z]
            if abs(dx) > maximum or (dy != 0 and (not y_move or v <= 0.015)):
                continue
            delta = score[j, z]
            value = (delta[0] + recall * delta[1]) - risk * (
                delta[2] + recall * delta[3]
            )
            value += event * (delta[4] - delta[5])
            merit = value - cost * (dx * dx + (dy * 1.25) ** 2) - minimum
            if merit > g[j]:
                g[j] = merit
                cmd[j] = z
    used = np.zeros(len(p), np.bool_)
    out = p.copy()
    count = 0
    for j in np.argsort(-g):
        if g[j] <= 0:
            break
        a, i, b, s, _, _ = table[j]
        if used[a : b + 1].any():
            continue
        dx, dy = hinge.MOVE[cmd[j]]
        for u in range(a + 1, b):
            wx, wy = hinge.weights(p, arc, a, i, b, s, arc[u], p[u, 1])
            out[u, 0] = np.round(p[u, 0] + amp * dx * wx, 2)
            out[u, 1] = np.round(p[u, 1] + amp * dy * wy, 2)
        valid = True
        for u in range(a, b):
            if out[u, 1] > out[u + 1, 1] + 1.0e-6 or (
                out[u, 1] == out[u + 1, 1] and out[u, 0] == out[u + 1, 0]
            ):
                valid = False
                break
        if not valid:
            out[a + 1 : b] = p[a + 1 : b]
            continue
        used[a : b + 1] = True
        count += 1
    return out, count


def read(a, key, curves):
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    table, arc = hinge.anchors(p, lim)
    with np.load(a.inputs / (key + ".npz")) as z:
        if not np.array_equal(z["table"], table):
            raise ValueError("Unexpected source path")
    scores = np.load(a.pred / (key + ".npy")).astype(np.float32)
    if (
        scores.shape != (len(table), len(hinge.MOVE), 6)
        or not np.isfinite(scores).all()
    ):
        raise ValueError(key)
    return p, lim, s, arc, table, scores


def apply(curves, inp, key):
    p, lim, s, arc, table, scores = inp
    out, n = adjust(p, arc, table, scores, *RECIPES[key])
    return (bundle.split(out, lim, s, len(curves)) if n else curves), n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("inputs", type=Path)
    p.add_argument("pred", type=Path)
    p.set_defaults(variants=list(RECIPES))
    a = p.parse_args()
    adjust(
        np.zeros((2, 2)),
        np.zeros(2),
        np.empty((0, 6), np.int32),
        np.empty((0, len(hinge.MOVE), 6), np.float32),
        *RECIPES["local"],
    )
    screen.execute(a, read, apply)
