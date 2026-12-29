"""Replace local oscillations across a single sloping stroke by its centerline.

A reduction is possible only if the curve crosses the entire same horizontal
interval three times in a narrow depth span. The two retained points bound
the full extent of the excursion. Keep all other vertices, including tips
outside that extent.
"""

import argparse

import numpy as np
from numba import njit

import bundle
import screen
import wells as w

SETTINGS = {
    # maximum depth span, min width, min length reduction, part height limit
    "tight": (1.45, 5.0, 13.0, 1.0e6),
    "brief": (2.5, 8.0, 20.0, 38.0),
    "mild": (2.5, 8.0, 20.0, 200.0),
    "broad": (2.5, 8.0, 20.0, 1.0e6),
    "short": (4.0, 7.0, 20.0, 38.0),
    "normal": (4.0, 7.0, 20.0, 250.0),
    "long": (4.0, 7.0, 20.0, 1.0e6),
    "large": (5.0, 21.0, 45.0, 1.0e6),
    "strong": (5.7, 10.0, 32.0, 95.0),
    "extreme": (7.0, 22.0, 57.0, 38.0),
    "small": (2.5, 3.0, 7.0, 88.0),
    "tiny": (1.7, 3.0, 7.0, 60.0),
}


@njit(cache=True)
def proposal(p, lim):
    # Consecutive x-extrema. Ignore subpixel deviations as we follow
    # the two outer arms away from the central reversal.
    n = 0
    raw = np.empty((len(p), 4), np.int32)
    geom = np.empty((len(raw), 7), np.float32)
    for k in range(len(lim) - 1):
        start = lim[k]
        end = lim[k + 1] - 1
        if end - start < 5:
            continue
        last = start
        sgn = 0
        for t in range(start + 1, end + 1):
            if p[t, 0] == p[t - 1, 0]:
                continue
            u = 1 if p[t, 0] > p[t - 1, 0] else -1
            if u != sgn:
                i = last
                j = t - 1
                last = j
                sgn = u
                if i == start:
                    continue
                diff = (p[i, 0] - p[j, 0]) * u
                if diff < 3.0 or p[j, 1] - p[i, 1] > 7.0:
                    continue
                a = i
                b = j
                while a > start and (p[a, 0] - p[j, 0]) * u > 0:
                    if p[j, 1] - p[a, 1] > 7.0 or p[a - 1, 1] > p[a, 1] + 0.02:
                        break
                    if (p[a - 1, 0] - p[a, 0]) * u > 0.45:
                        break
                    a -= 1
                if (p[a, 0] - p[j, 0]) * u > 0.0:
                    continue
                while b < end and (p[b, 0] - p[i, 0]) * u < 0:
                    if p[b, 1] - p[a, 1] > 7.0 or p[b, 1] > p[b + 1, 1] + 0.02:
                        break
                    if (p[b, 0] - p[b + 1, 0]) * u > 0.45:
                        break
                    b += 1
                if (p[b, 0] - p[i, 0]) * u < 0.0:
                    continue
                h = p[b, 1] - p[a, 1]
                if (
                    h < 0.0
                    or h > 7.0
                    or p[a, 1] % 1600.0 < 0.5
                    or p[a, 1] % 1600.0 + h > 1599.0
                ):
                    continue
                length = 0.0
                valid = True
                for v in range(a, b):
                    if (p[v, 0] - p[a, 0]) * u < 0 or (p[v, 0] - p[b, 0]) * u > 0:
                        valid = False
                        break
                    if p[v + 1, 1] < p[v, 1] - 0.02:
                        valid = False
                        break
                    length += np.hypot(p[v + 1, 0] - p[v, 0], p[v + 1, 1] - p[v, 1])
                if not valid:
                    continue
                # A shared middle vertex of two possible edits is allowed.
                # The chosen intervals are disjoint in the reconstruction.
                if n >= len(raw):
                    raise ValueError("Too many possible reductions")
                straight = np.hypot(p[b, 0] - p[a, 0], h)
                raw[n, 0] = a
                raw[n, 1] = b
                raw[n, 2] = k
                raw[n, 3] = i
                geom[n, 0] = h
                geom[n, 1] = diff
                geom[n, 2] = length - straight
                geom[n, 3] = p[end, 1] - p[start, 1]
                geom[n, 4] = straight
                geom[n, 5] = p[i, 1] - p[a, 1]
                geom[n, 6] = p[j, 1] - p[a, 1]
                n += 1
    return raw[:n].copy(), geom[:n].copy()


@njit(cache=True)
def choose(p, lim, table, geom, values):
    removed = np.zeros(len(p), np.bool_)
    new = np.copy(lim[1:] - lim[:-1])
    expense = np.zeros(len(lim) - 1)
    cap = np.zeros(len(expense))
    count = 0
    indices = np.flatnonzero(values > 0.0)
    order = np.argsort(-values[indices])
    for r in indices[order]:
        a, b, k, _ = table[r]
        if cap[k] == 0.0:
            length = 0.0
            for i in range(lim[k], lim[k + 1] - 1):
                length += np.hypot(p[i + 1, 0] - p[i, 0], p[i + 1, 1] - p[i, 1])
            cap[k] = min(0.58 * length, length - 73.0)
        if expense[k] + geom[r, 2] > cap[k]:
            continue
        if removed[a : b + 1].any():
            continue
        removed[a + 1 : b] = True
        expense[k] += geom[r, 2]
        new[k] -= b - a - 1
        count += 1
    return removed, new, count


def read(a, key, c):
    p, sz, s = w.metric._flat(c)
    lim = np.r_[0, sz.cumsum()]
    tab, g = proposal(p, lim)
    return p, lim, s, tab, g


def change(curves, inputs, values):
    p, lim, s, tab, g = inputs[:5]
    if not (values > 0).any():
        return curves, 0
    removed, new, count = choose(p, lim, tab, g, values)
    if not count:
        return curves, 0
    if np.min(new) < 2 or new.sum() + removed.sum() != len(p):
        raise ValueError("Invalid reductions")
    return bundle.split(p[~removed], np.r_[0, new.cumsum()], s, len(curves)), count


def apply(curves, inputs, name):
    g = inputs[4]
    h, width, reduction, limit = SETTINGS[name]
    ok = (
        (g[:, 0] <= h)
        & (g[:, 1] >= width)
        & (g[:, 2] >= reduction)
        & (g[:, 3] <= limit)
    )
    value = ok * g[:, 1] / (1.0 + g[:, 0])
    return change(curves, inputs, value)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.set_defaults(variants=list(SETTINGS))
    a = p.parse_args()
    proposal(np.ones((6, 2)), np.array([0, 6]))
    screen.execute(a, read, apply)
