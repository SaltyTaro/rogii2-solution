"""Apply lateral adjustments at the existing sector vertices."""

import argparse
from pathlib import Path

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d
import bundle
import polish
import ribbon_apply
import screen
import swing as s
import wells as w


# Movement charge in equivalent arc samples per pixel, offset of a flat
# response, standard deviation along depth, gain multiplier and cap.
SETTINGS = {
    "small": (0.023, 0.022, 0.87, 0.43, 5.0),
    "steady": (0.036, 0.035, 0.8, 0.65, 10.0),
    "trust": (0.055, 0.05, 0.72, 0.83, 10.0),
    "light": (0.018, 0.018, 0.64, 0.48, 8.0),
    "main": (0.015, 0.014, 0.56, 0.68, 11.0),
    "direct": (0.015, 0.014, 0.37, 0.87, 12.0),
    "broad": (0.015, 0.014, 1.2, 0.80, 11.0),
    "bold": (0.005, 0.004, 0.6, 0.75, 12.0),
    "subtle": (0.007, 0.006, 0.6, 0.49, 7.0),
    "natural": (0.026, 0.025, 0.73, 0.82, 10.0),
    "guidance": (0.032, 0.030, 0.88, 1.0, 12.0),
}


def read(a, key, curves):
    file = a.pred / (key + ".npy")
    if not file.exists():
        return
    likelihood = np.load(file).astype(np.float32) * (255.0 / 8.0)
    labels = np.load(a.root / key / "index.npy")
    if likelihood.shape != (len(labels), 800, s.N):
        raise ValueError(key)
    labs = np.column_stack((labels[:, 1] // w.W, labels[:, 0]))
    p, lim, sid, grid = bundle.info(curves)
    ix, groups, *_ = polish.index_rows(p, lim, sid, labs, True)
    good = np.repeat((p[lim[1:] - 1, 1] - p[lim[:-1], 1]) > 85, np.diff(lim))[ix]
    return p, lim, sid, ix[good], groups[good], likelihood


@njit(cache=True)
def shifts(scores, cost, minimum, limit):
    n, bins, nx = scores.shape
    result = np.empty((n, bins), np.float32)
    prob = np.empty(nx)
    for i in range(n):
        for t in range(bins):
            m = s.HALF
            prob[m] = 0.0
            for j in range(nx):
                prob[j] = scores[i, t, j] - cost * abs(j - s.HALF) * s.STEP
                if prob[j] > 0.0 and prob[j] > prob[m]:
                    m = j
            if m == s.HALF:
                result[i, t] = 0.0
                continue
            level = prob[m]
            d = m - s.HALF
            dx = 0.0
            if 0 < m < nx - 1:
                lo, hi = prob[m - 1], prob[m + 1]
                dx = 0.5 * (hi - lo) / max(2 * level - lo - hi, 1.0e-8)
            x = max(-limit, min(limit, (d + dx) * s.STEP))
            result[i, t] = x * level / (level + minimum)
    return result


def apply(curves, inputs, variant):
    if inputs is None:
        return curves, 0
    p, lim, sid, ix, groups, scores = inputs
    cost, minimum, sigma, strength, limit = SETTINGS[variant]
    dx = shifts(scores, cost, minimum, limit)
    dx = gaussian_filter1d(dx, sigma, axis=1) * strength
    d = ribbon_apply.transfer(p, ix, groups, dx)
    out = p.copy()
    out[ix, 0] = np.round(p[ix, 0] + d, 2)
    count = np.count_nonzero(out[ix, 0] != p[ix, 0])
    if not count:
        return curves, 0
    return bundle.split(out, lim, sid, len(curves)), count


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("root", type=Path)
    p.add_argument("pred", type=Path)
    p.set_defaults(variants=list(SETTINGS))
    shifts(np.zeros((1, 1, s.N), np.float32), 0.03, 0.02, 11.0)
    screen.execute(p.parse_args(), read, apply)
