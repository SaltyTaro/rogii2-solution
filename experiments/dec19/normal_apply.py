"""Translate strokes a short distance across the direction of travel."""

import argparse
from pathlib import Path
from numba import njit
import numpy as np
import arc
import arc_apply
import bundle
import contour_apply
import normal as nm
import screen
import wells as w

OPTIONS = {
    # x and y cost, smoothing, recall share, branch correction,
    # weight of the narrow target, amplitude, control density, evidence.
    "default": (0.002, 0.004, 0.30, 0.56, 0.45, 0.02, 0.85, 0, 0.0),
    "gentle": (0.005, 0.010, 0.40, 0.51, 0.40, 0.01, 0.80, 0, 0.0),
    "broad": (0.0008, 0.001, 0.15, 0.55, 0.78, 0.0, 0.96, 0, 0.0),
    "more": (0.001, 0.002, 0.31, 0.57, 0.50, 0.0, 0.95, 2, 0.0),
    "focus": (0.002, 0.004, 0.20, 0.53, 0.55, 0.06, 0.88, 1, 0.0),
    "precision": (0.002, 0.004, 0.26, 0.22, 0.5, 0.01, 0.93, 0, 0.002),
    "recall": (0.002, 0.004, 0.26, 0.84, 0.75, 0.0, 0.93, 0, 0.002),
    "direct": (0.002, 0.004, 0.08, 0.54, 1.0, 0.0, 0.90, 2, 0.0),
    "center": (0.001, 0.004, 0.33, 0.53, 0.0, 0.0, 0.87, 2, 0.0),
    "mild": (0.003, 0.007, 0.24, 0.55, 0.65, 0.0, 0.75, 2, 0.008),
    "minimal": (0.004, 0.01, 0.42, 0.51, 0.52, 0.0, 0.58, 0, 0.006),
    "careful": (0.002, 0.006, 0.24, 0.51, 0.50, 0.0, 0.84, 1, 0.003),
}


@njit(cache=True)
def offsets(positions, part, norm, p, cx, cy, smooth, rec, branch, tight, minimum):
    val = (
        (1.0 - rec) * p[:, 0]
        + rec * ((1.0 - branch) * p[:, 1] + branch * p[:, 3])
        + tight * p[:, 2]
    )
    out = np.zeros((len(p), 2))
    n = nm.N
    for j in range(len(p)):
        score = val[j].copy()
        mass = 1.0
        vx, vy = norm[j]
        for k in (j - 1, j + 1):
            if (
                k < 0
                or k >= len(p)
                or part[k] != part[j]
                or abs(positions[j] - positions[k]) > nm.STEP + 1
            ):
                continue
            dot = vx * norm[k, 0] + vy * norm[k, 1]
            weight = smooth * dot**2
            for u in range(n):
                score[u] += weight * val[k, u if dot >= 0 else n - 1 - u]
            mass += weight
        cost = cx * vx**2 + cy * vy**2
        merit = np.empty(n)
        for i in range(n):
            move = (i - nm.SEARCH) * nm.DELTA
            x = (
                0.21 * (score[max(0, i - 1)] + score[min(n - 1, i + 1)])
                + 0.58 * score[i]
            ) / mass
            merit[i] = x - cost * move**2 - 0.18 * max(0.0, abs(move) - 4.0) ** 2
        k = np.argmax(merit)
        delta = k - nm.SEARCH
        offset = 0.0
        if 0 < k < n - 1:
            den = max(1.0e-7, 2 * merit[k] - merit[k - 1] - merit[k + 1])
            offset = min(0.5, max(-0.5, 0.5 * (merit[k + 1] - merit[k - 1]) / den))
        distance = (delta + offset) * nm.DELTA
        if minimum > 0:
            diff = merit[k] - merit[nm.SEARCH] + cost * distance**2
            distance *= min(1.0, diff / minimum)
        out[j, 0] = vx * distance
        out[j, 1] = min(2.45, max(-2.45, vy * distance))
    return out


def read(a, key, curves):
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, np.cumsum(n)]
    left, alpha, part, edges, ss = arc.lattice(p, lim, nm.STEP)
    if not np.array_equal(np.load(a.folder / key / "index.npy"), left):
        raise ValueError("Source mismatch")
    norm = nm.axes(p, left)
    f = np.load(a.scores / (key + ".npy"))[: len(left)].astype(np.float32)
    if f.shape != (len(left), 4, nm.N) or not np.isfinite(f).all():
        raise ValueError(f"Invalid probabilities for {key}")
    pos = ss[left] + alpha * (ss[left + 1] - ss[left])
    return p, lim, s, left, alpha, part, edges, ss, norm, pos, f


def apply(curves, x, variant):
    p, lim, s, left, alpha, part, edges, ss, norm, pos, f = x
    if not len(left):
        return curves, 0
    cx, cy, smooth, rec, branch, tight, amp, density, minimum = OPTIONS[variant]
    disp = offsets(pos, part, norm, f, cx, cy, smooth, rec, branch, tight, minimum)
    raw = arc_apply.interpolate(p, lim, edges, ss, pos, disp)
    pts, move, ends = arc_apply.insert(p, lim, raw, left, alpha, disp, density, amp)
    ix = np.flatnonzero(np.abs(move).max(1) >= 0.006)
    if not len(ix):
        return curves, 0
    out = contour_apply.replace(pts, ix, move[ix])
    return bundle.split(out, ends, s, len(curves)), len(ix)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("folder", type=Path)
    p.add_argument("scores", type=Path)
    p.set_defaults(variants=list(OPTIONS))
    a = p.parse_args()
    offsets(
        np.array([1.0]),
        np.zeros(1, np.int32),
        np.zeros((1, 2)),
        np.zeros((1, 4, nm.N), np.float32),
        0.01,
        0.01,
        0.2,
        0.5,
        0.5,
        0.0,
        0.0,
    )
    screen.execute(a, read, apply)
