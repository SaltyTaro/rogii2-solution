"""Use equal-distance predictions at old vertices and along long segments."""

import argparse
from pathlib import Path

from numba import njit
import numpy as np

import arc
import bundle
import contours
import contour_apply as ca
import screen
import wells as w

# max dx, max dy, dx/dy cost, smooth, recall, share, add controls, minimum evidence
RECIPES = {
    "mild": (1.8, 1.1, 0.005, 0.010, 0.45, 0.48, 0.74, 0, 0.0),
    "broad": (3.0, 1.8, 0.0015, 0.003, 0.34, 0.52, 0.86, 0, 0.0),
    "deep": (0.0, 2.0, 0.0015, 0.002, 0.27, 0.49, 0.9, 0, 0.0),
    "across": (3.0, 0.0, 0.0015, 0.004, 0.23, 0.54, 0.88, 0, 0.0),
    "direct": (2.75, 1.6, 0.002, 0.003, 0.4, 0.50, 0.9, 1, 0.0),
    "extra": (2.75, 1.6, 0.002, 0.003, 0.4, 0.50, 0.94, 2, 0.0),
    "linear": (1.8, 1.2, 0.004, 0.006, 0.65, 0.50, 0.80, 1, 0.0),
    "curve": (4.0, 2.5, 0.0009, 0.0016, 0.48, 0.54, 0.88, 1, 0.0),
    "sharp": (4.0, 2.5, 0.0009, 0.0016, 0.1, 0.54, 0.88, 1, 0.0),
    "support": (3.0, 1.8, 0.0015, 0.003, 0.34, 0.52, 0.86, 1, 0.008),
    "tip": (4.0, 1.7, 0.001, 0.002, 0.26, 0.72, 0.9, 1, 0.0),
    "down": (0.0, 2.4, 0.002, 0.002, 0.32, 0.49, 0.9, 1, 0.0),
    "wide": (3.0, 0.0, 0.0015, 0.002, 0.32, 0.49, 0.9, 1, 0.0),
}


def read(a, key, curves):
    pts, n, slots = w.metric._flat(curves)
    lim = np.r_[0, np.cumsum(n)]
    left, alpha, part, edges, lengths = arc.lattice(pts, lim)
    ix = np.load(a.folder / key / "index.npy")
    if not np.array_equal(left, ix):
        raise ValueError("Input lattice differs")
    scores = sum(
        np.load(folder / (key + ".npy")).astype(np.float32) for folder in a.models
    ) / len(a.models)
    if scores.shape != (len(ix), 2, 2, contours.N) or not np.isfinite(scores).all():
        raise ValueError("Corrupt predictions")
    offset = lengths[left] + alpha * (lengths[left + 1] - lengths[left])
    neighbors = np.r_[
        0, np.cumsum(1 + ((np.diff(offset) > arc.STEP + 1.0) | (np.diff(part) != 0)))
    ]
    return pts, lim, slots, left, alpha, edges, lengths, offset, neighbors, scores


@njit(cache=True)
def interpolate(p, lim, edges, s, d, delta, step=arc.STEP):
    out = np.zeros_like(p)
    for k in range(len(lim) - 1):
        a, b = lim[k], lim[k + 1]
        lo, hi = edges[k], edges[k + 1]
        if lo == hi:
            continue
        u = lo
        for i in range(a + 1, b - 1):
            y = p[i, 1]
            if y % 1600 < 5 or y % 1600 > 1595:
                continue
            while u + 1 < hi and d[u + 1] < s[i]:
                u += 1
            v = min(hi - 1, u + 1)
            if s[i] < d[u] - step or s[i] > d[v] + step:
                continue
            if d[v] - d[u] > step + 1:
                if s[i] - d[u] < step * 0.65:
                    v = u
                elif d[v] - s[i] < step * 0.65:
                    u = v
                else:
                    continue
            t = 0.0 if u == v else min(1.0, max(0.0, (s[i] - d[u]) / (d[v] - d[u])))
            for j in range(2):
                out[i, j] = (1 - t) * delta[u, j] + t * delta[v, j]
    return out


@njit(cache=True)
def insert(p, lim, disp, left, alpha, samples, dense, scale):
    out = np.empty((len(p) + len(left), 2), np.float64)
    move = np.zeros_like(out)
    newlim = np.zeros_like(lim)
    n = k = 0
    for part in range(len(lim) - 1):
        a, b = lim[part], lim[part + 1]
        for i in range(a, b):
            for axis in range(2):
                out[n, axis], move[n, axis] = p[i, axis], disp[i, axis] * scale
            n += 1
            while k < len(left) and left[k] == i:
                j = k
                k += 1
                if not dense:
                    continue
                lam = alpha[j]
                dx = p[i + 1, 0] - p[i, 0]
                dy = p[i + 1, 1] - p[i, 1]
                length = np.hypot(dx, dy)
                if min(lam, 1 - lam) * length < (4.8 if dense == 1 else 2.6):
                    continue
                if dy < 0.15 or p[i, 1] // 1600 != p[i + 1, 1] // 1600:
                    continue
                axis = int(abs(dx) > abs(dy))
                base = (1 - lam) * disp[i, axis] + lam * disp[i + 1, axis]
                if abs(samples[j, axis] - base) < (0.36 if dense == 1 else 0.16):
                    continue
                out[n, 0] = p[i, 0] + lam * dx
                out[n, 1] = p[i, 1] + lam * dy
                move[n, 0] = samples[j, 0] * scale
                move[n, 1] = samples[j, 1] * scale
                n += 1
        newlim[part + 1] = n
    return out[:n], move[:n], newlim


def apply(curves, inputs, variant):
    p, lim, slots, left, alpha, edges, ss, offset, neighbors, scores = inputs
    if not len(left):
        return curves, 0
    dx, dy, cx, cy, smooth, recall, scale, dense, minimum = RECIPES[variant]
    delta = ca.corrections(
        neighbors, scores, dx, cx, smooth, recall, 1, max(0.01, dy), cy, recall
    )
    if not dx:
        delta[:, 0] = 0
    if not dy:
        delta[:, 1] = 0
    if minimum:
        merit = scores[:, 0] * (1 - recall) + scores[:, 1] * recall
        gain = merit.max(-1) - merit[:, :, contours.SEARCH]
        delta *= np.minimum(1.0, gain / minimum)
    raw = interpolate(p, lim, edges, ss, offset, delta)
    points, move, ends = insert(p, lim, raw, left, alpha, delta, dense, scale)
    ix = np.flatnonzero(np.abs(move).max(1) >= 0.006)
    if not len(ix):
        return curves, 0
    out = ca.replace(points, ix, move[ix])
    return bundle.split(out, ends, slots, len(curves)), len(ix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    screen.add(parser)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    args.variants = args.variants or list(RECIPES)
    screen.execute(args, read, apply)
