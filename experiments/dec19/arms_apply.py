"""Bound the length of a reversal using the inferred support of both arms."""

import argparse
from pathlib import Path
from numba import njit
import numpy as np

import arms as ar
import bundle
import screen
import wells as w

# Recall, uncertainty cost per pixel, reach, retreat, scale, overall recall,
# precision measured at constant depth instead of following the arms.
CONFIG = {
    "cut": (2.0, 0.032, 0, 50, 1.0, 0.15, 0.2),
    "cut_hard": (1.25, 0.007, 0, 60, 1.0, 0.0, 0.0),
    "cut_soft": (3.1, 0.045, 0, 38, 1.0, 0.22, 0.5),
    "cut_both": (2.0, 0.025, 0, 60, 1.0, 0.4, 0.0),
    "center": (2.0, 0.016, 0, 54, 1.0, 0.0, 1.0),
    "more": (2.0, 0.015, 24, 0, 1.0, 0.0, 0.0),
    "cautious": (1.3, 0.03, 22, 0, 1.0, 0.0, 0.0),
    "large": (3.3, 0.008, 24, 0, 1.0, 0.05, 0.0),
    "partial": (2.1, 0.017, 22, 54, 0.70, 0.03, 0.25),
    "balanced": (2.4, 0.02, 22, 52, 1.0, 0.05, 0.4),
    "confident": (2.3, 0.054, 22, 48, 1.0, 0.03, 0.1),
}


def read(a, key, curves):
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, np.cumsum(n)]
    meta = np.load(a.folder / key / "meta.npy")
    y = np.load(a.probs / (key + ".npy")).astype(np.float32)
    if y.shape != (len(meta), ar.N, 6) or not np.isfinite(y).all():
        raise ValueError(f"Invalid prediction for {key}")
    ix, sign = ar.selected(p, lim)
    if not np.array_equal(np.column_stack([ix, sign]), meta[:, :2]):
        raise ValueError(f"Geometry has changed for {key}")
    ok = meta[:, 2] > 0
    return p, lim, s, ix[ok], sign[ok], meta[ok, 3:].min(1), y[ok]


def proposal(pred, ends, variant):
    ratio, cost, plus, minus, scale, mix, level = CONFIG[variant]
    hit, extra, all_, flat, _, _ = np.moveaxis(pred, 2, 0)
    u = np.arange(ar.LEFT, ar.RIGHT + 1, 2, dtype=np.float32)
    delta = ((1 - level) * hit + level * flat - 1) + ratio * (
        (1 - mix) * extra + mix * all_
    )
    gains = np.column_stack((np.zeros(len(hit), np.float32), delta.cumsum(1)))
    gains -= 0.5 * cost * np.abs(u) + 0.000065 * u**2
    gains[:, (u > plus) | (u < -minus)] = -1.0e6
    gains[-0.96 * ends[:, None] > u] = -1.0e6
    return scale * u[gains.argmax(1)]


@njit(cache=True)
def adjust(p, lim, ix, sign, amount):
    result = p.copy()
    part = 0
    changed = 0
    for k, i in enumerate(ix):
        while lim[part + 1] <= i:
            part += 1
        if amount[k] == 0.0:
            continue
        x, y = p[i]
        side = sign[k]
        move = amount[k]
        if i <= lim[part] or i >= lim[part + 1] - 1:
            raise ValueError("Turn at endpoint")
        if move > 0:
            if x + side * move >= 0.0:
                result[i, 0] = round(x + side * move, 2)
                changed += 1
            continue
        # Clip only when both arms still meet the proposed position.
        low = high = i
        valid = True
        for d in (-1, 1):
            j = i
            while side * (p[j, 0] - x) > move:
                if (
                    j <= lim[part]
                    or j >= lim[part + 1] - 1
                    or abs(p[j, 1] - y) > 5.0
                    or side * (p[j, 0] - x) > 0.01
                    or result[j, 0] != p[j, 0]
                ):
                    valid = False
                    break
                low = min(low, j)
                high = max(high, j)
                j += d
        if valid:
            result[low : high + 1, 0] = round(x + move * side, 2)
            changed += 1
    return result, changed


def apply(curves, inputs, variant):
    p, lim, s, ix, sign, ends, pred = inputs
    amount = proposal(pred, ends, variant)
    result, n = adjust(p, lim, ix, sign, amount)
    return bundle.split(result, lim, s, len(curves)), n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    screen.add(parser)
    parser.add_argument("folder", type=Path)
    parser.add_argument("probs", type=Path)
    parser.set_defaults(variants=list(CONFIG))
    a = parser.parse_args()
    adjust(
        np.zeros((3, 2)),
        np.array([0, 3]),
        np.array([1]),
        np.array([1]),
        np.zeros(1, np.float32),
    )
    screen.execute(a, read, apply)


if __name__ == "__main__":
    main()
