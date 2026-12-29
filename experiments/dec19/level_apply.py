"""Estimate which depth shifts improve both sides of the coverage score."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
import bundle
import level as lv
import screen
import wells as w


# Recall weight, risk, motion cost, minimum value, amplitude, distance,
# mixture fraction of absolute vs incremental support, smoothing.
OPTIONS = {
    "fine": (1.0, 1.2, 0.002, 0.009, 0.32, 3.0, 0.0, 0.6),
    "tiny": (1.0, 1.12, 0.002, 0.006, 0.31, 2.0, 0.0, 0.6),
    "near": (1.15, 1.1, 0.002, 0.01, 0.45, 3.0, 0.0, 0.6),
    "sharp": (0.85, 1.22, 0.002, 0.017, 0.35, 4.0, 0.0, 0.5),
    "relaxed": (1.0, 1.2, 0.002, 0.01, 0.4, 4.0, 0.0, 0.6),
    "exact": (1.0, 1.26, 0.002, 0.018, 0.34, 3.0, 0.18, 0.7),
    "small": (1.0, 1.16, 0.002, 0.018, 0.4, 2.0, 0.4, 0.7),
    "tip": (0.75, 1.19, 0.002, 0.012, 0.35, 3.0, 0.3, 0.8),
    "safer": (1.0, 1.36, 0.002, 0.028, 0.45, 4.0, 0.0, 0.55),
    "slight": (1.0, 1.18, 0.001, 0.014, 0.23, 4.0, 0.0, 0.55),
    "fraction": (1.35, 1.00, 0.001, 0.01, 0.33, 4.0, 0.0, 0.7),
    "nudge": (1.0, 1.05, 0.002, 0.004, 0.50, 2.0, 0.25, 0.5),
    "anchored": (1.45, 1.15, 0.0007, 0.007, 0.75, 7.0, 0.35, 0.75),
    "calm": (1.3, 1.10, 0.001, 0.015, 0.65, 6.0, 0.35, 1.0),
    "close": (1.0, 1.25, 0.002, 0.025, 0.50, 4.0, 0.0, 0.6),
    "balanced": (1.0, 1.0, 0.00035, 0.003, 0.90, 10.0, 0.5, 0.7),
    "recall": (2.4, 1.07, 0.0006, 0.004, 0.8, 9.0, 0.5, 0.7),
    "relative": (1.25, 1.04, 0.0004, 0.008, 0.85, 8.0, 0.0, 1.0),
    "conservative": (1.3, 1.4, 0.001, 0.008, 0.70, 8.0, 0.0, 0.75),
    "trusted": (1.33, 1.15, 0.0003, 0.06, 0.88, 9.0, 0.3, 0.6),
    "active": (1.0, 1.0, 0.00005, 0.001, 1.0, 12.0, 0.25, 0.5),
    "limited": (1.25, 1.05, 0.001, 0.001, 0.7, 3.0, 0.3, 0.5),
    "position": (1.0, 1.0, 0.00065, 0.01, 0.8, 7.0, 1.0, 1.2),
    "shrink": (0.6, 1.08, 0.00065, 0.01, 0.78, 7.0, 0.3, 0.8),
    "large": (1.45, 1.1, 0.00025, 0.03, 0.86, 11.0, 0.55, 1.2),
    "down": (0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0),
    "up": (0.0, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0),
}


def shifts(score, opt):
    rec, risk, penalty, minimum, amp, limit, mix, smooth = opt
    if rec == 0:
        return np.full(len(score), amp)
    u = score[:, :, ::2] + rec * score[:, :, 1::2]
    a = u[:, :, 0] - u[:, lv.RADIUS : lv.RADIUS + 1, 0]
    b = u[:, :, 1] - risk * u[:, :, 2]
    value = gaussian_filter1d(mix * a + (1.0 - mix) * b, smooth, axis=1)
    d = np.arange(-lv.RADIUS, lv.RADIUS + 1)
    value -= penalty * d * d
    value[:, abs(d) > limit] = -100.0
    value -= value[:, lv.RADIUS : lv.RADIUS + 1].copy()
    k = value.argmax(1)
    i = np.arange(len(k))
    peak = value[i, k]
    left = value[i, np.maximum(k - 1, 0)]
    right = value[i, np.minimum(k + 1, lv.N - 1)]
    dx = np.clip(
        0.5 * (right - left) / np.maximum(2 * peak - left - right, 1.0e-8), -0.5, 0.5
    )
    best = np.clip(d[k] + dx, -limit, limit)
    return np.where(peak >= minimum, amp * best, 0.0)


def read(a, key, c):
    p, n, s = w.metric._flat(c)
    lim = np.r_[0, n.cumsum()]
    ix = lv.selected(p, lim)
    with np.load(a.data / (key + ".npz")) as f:
        if not np.array_equal(ix, f["table"]):
            raise ValueError("Changed scale transitions")
    pred = np.load(a.pred / (key + ".npy"))
    if pred.shape != (len(ix), lv.N, 6) or not np.isfinite(pred).all():
        raise ValueError("Invalid profiles")
    return p, lim, s, ix, pred


def apply(c, inputs, name):
    p, lim, s, ix, score = inputs
    if not len(ix):
        return c, 0
    dy = np.round(shifts(score, OPTIONS[name]), 2)
    count = int(np.count_nonzero(dy))
    if count == 0:
        return c, 0
    q = p.copy()
    for shift in (0, 1):
        pos = lim[ix] + shift
        q[pos, 1] = np.round(q[pos, 1] + dy, 2)
    return bundle.split(q, lim, s, len(c)), count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    screen.add(parser)
    parser.add_argument("data", type=Path)
    parser.add_argument("pred", type=Path)
    parser.set_defaults(variants=list(OPTIONS))
    a = parser.parse_args()
    screen.execute(a, read, apply)
