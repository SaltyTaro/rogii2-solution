"""Correct lateral positions inside a stroke using neighbouring pen profiles."""

import argparse
from pathlib import Path
import numpy as np
from numba import njit
import arc_apply
import bundle
import contact
import screen
import tent
import tent_apply
import wells as w


# Relative value of recall, cost of loss, motion cost, confidence cut,
# smoothness, amplitude, maximum displacement, neighbourhood in pixels.
OPTIONS = {
    "fine": (1.12, 1.08, 0.008, 0.012, 0.24, 0.45, 5.0, 12.0),
    "light": (1.22, 1.07, 0.005, 0.006, 0.12, 0.47, 6.0, 19.0),
    "all": (1.2, 1.0, 0.004, 0.005, 0.31, 0.68, 7.0, 19.0),
    "cross": (1.18, 1.0, 0.005, 0.009, 0.25, 0.73, 8.0, 10.0),
    "tight": (1.17, 1.14, 0.010, 0.016, 0.20, 0.58, 6.0, 7.0),
    "stable": (1.35, 1.13, 0.007, 0.025, 0.26, 0.55, 7.0, 14.0),
    "confident": (1.35, 1.21, 0.008, 0.08, 0.18, 0.59, 8.0, 12.0),
    "clear": (1.20, 1.16, 0.007, 0.22, 0.25, 0.63, 8.0, 9.0),
    "firm": (1.22, 1.0, 0.002, 0.025, 0.45, 0.82, 8.6, 12.0),
    "allow": (1.16, 0.99, 0.002, 0.008, 0.8, 0.84, 8.0, 17.0),
    "calm": (1.16, 1.02, 0.008, 0.012, 0.35, 0.33, 5.0, 17.0),
    "snap": (1.0, 1.0, 0.001, 0.04, 0.31, 0.95, 8.0, 9.0),
    "unseen": (1.17, 1.03, 0.006, 0.015, 0.25, 0.55, 7.0, -12.0),
}


@njit(cache=True)
def change(p, lim, delta, amp):
    out = p.copy()
    count = 0
    for part in range(len(lim) - 1):
        a, b = lim[part], lim[part + 1]
        lower = np.min(p[a:b, 0]) - 1.5
        upper = np.max(p[a:b, 0]) + 1.5
        for i in range(a + 1, b - 1):
            d = amp * delta[i, 0]
            if abs(d) < 0.006:
                continue
            v = p[i, 0]
            x = round(100 * max(0.0, lower, min(upper, v + d))) * 0.01
            if p[i - 1, 1] == p[i, 1] and (x - out[i - 1, 0]) * (v - p[i - 1, 0]) <= 0:
                continue
            if p[i + 1, 1] == p[i, 1] and (x - p[i + 1, 0]) * (v - p[i + 1, 0]) <= 0:
                continue
            out[i, 0] = x
            count += 1
    return out, count


def read(a, key, curves):
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    left, alpha, part, edges = contact.lattice(p, lim)
    path = a.inputs / key
    if not np.array_equal(left, np.load(path / "index.npy")):
        raise ValueError("Positions differ")
    meta = np.load(path / "input.npy", mmap_mode="r").reshape(-1, contact.donors.WIDTH)
    distance = meta[: len(left), -1].astype(np.float32) / 14.0
    z = np.load(a.scores / (key + ".npy"))[: len(left)].astype(np.float32)
    if z.shape != (len(left), 4, tent.N) or not np.isfinite(z).all():
        raise ValueError("Invalid probabilities")
    depth = np.rint(p[left, 1] + alpha * (p[left + 1, 1] - p[left, 1]))
    normal = np.zeros((len(depth), 2))
    normal[:, 0] = 1.0
    return p, lim, s, part, edges, depth, normal, z, distance


def apply(curves, inp, variant):
    p, lim, s, part, edges, depth, normal, z, distance = inp
    if not len(depth):
        return curves, 0
    *opts, amp, maximum, near = OPTIONS[variant]
    move = tent_apply.offsets(
        depth,
        part,
        normal,
        z,
        *opts,
        contact.LIMIT,
        contact.STEP,
        contact.MAXMOVE / tent.SEARCH,
        maximum,
    )
    move[distance > near if near > 0 else distance < -near] = 0.0
    delta = arc_apply.interpolate(p, lim, edges, p[:, 1], depth, move, contact.STEP)
    out, count = change(p, lim, delta, amp)
    return (bundle.split(out, lim, s, len(curves)) if count else curves), count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    screen.add(parser)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("scores", type=Path)
    parser.set_defaults(variants=list(OPTIONS))
    a = parser.parse_args()
    change(np.zeros((2, 2)), np.array([0, 2], np.int64), np.zeros((2, 2)), 1.0)
    tent_apply.offsets(
        np.zeros(1),
        np.zeros(1, np.int32),
        np.ones((1, 2)),
        np.zeros((1, 4, tent.N), np.float32),
        *OPTIONS["all"][:5],
        contact.LIMIT,
        contact.STEP,
        contact.MAXMOVE / tent.SEARCH,
        7.0,
    )
    screen.execute(a, read, apply)
