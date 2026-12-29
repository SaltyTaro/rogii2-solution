"""Project original vertices towards an independent image-derived trajectory."""

import numpy as np
from numba import njit

import vertical
import wells as w


OPTIONS = {
    "nearest": (0.50, 6.0, 1.0),
    "project": (0.85, 8.0, 1.0),
    "tilt": (0.65, 8.0, 2.5),
    "flat": (0.55, 6.0, 100.0),
    "gentle": (0.25, 5.0, 1.0),
    "unify": (1.0, 12.0, 1.5),
}


@njit(cache=True)
def differences(pts, ix, lookup, slots, paths, weights, ycost):
    delta = np.zeros((len(ix), 3), np.float32)
    for k in range(len(ix)):
        row = lookup[slots[k]]
        if row < 0:
            continue
        x, y = pts[ix[k]]
        y = y % w.W
        t = int(y // 2)
        best = 18.0**2
        for j in range(max(0, t - 5), min(paths.shape[1] - 1, t + 6)):
            x0, x1 = paths[row, j], paths[row, j + 1]
            dx = x1 - x0
            frac = ((x - x0) * dx + (y - 2 * j) * 2.0 * ycost) / (dx**2 + 4.0 * ycost)
            frac = max(0.0, min(1.0, frac))
            a, b = x0 + dx * frac - x, 2.0 * (j + frac) - y
            cost = a * a + b * b * ycost
            if cost < best:
                best = cost
                delta[k, 0] = a
                delta[k, 1] = b
                q = weights[row, j] * (1.0 - frac) + weights[row, j + 1] * frac
                delta[k, 2] = min(1.0, q * 1.4) * max(0.0, 1.0 - max(0.0, np.sqrt(cost) - 8.0) * 0.10)
    return delta


def move(points, index, geometry, ids, option):
    x, q = geometry[-1]["dense"]
    active = (ids >= 0) & geometry[5][:, None]
    if not active.any() or index is None:
        return points
    ix, slots = index[:2]
    if not len(ix):
        return points
    lookup = np.full(max(slots.max(), ids.max()) + 1, -1, np.int32)
    lookup[ids[active]] = np.arange(active.sum())
    weight, limit, ycost = OPTIONS[option]
    delta = differences(points, ix, lookup, slots, x[active], q[active], ycost)
    use = (delta[:, 2] > 0.03) & (points[ix, 1] % w.W > 7.0) & (points[ix, 1] % w.W < w.W - 7.0)
    if not use.any():
        return points
    ix = ix[use]
    d = delta[use]
    value = weight * d[:, 2:3] * d[:, :2].clip(-limit, limit)
    out = points.copy()
    out[ix, 0] = np.round(out[ix, 0] + value[:, 0], 2)
    out[:, 1] = vertical.constrain(
        out[:, 1], ix.astype(np.int32), value[:, 1].astype(np.float64).clip(-2.0, 2.0)
    )
    return out
