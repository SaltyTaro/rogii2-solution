"""Refine the position of a vertex with pen-specific evidence."""

import argparse
from pathlib import Path

import numpy as np

import axis
import bundle
import contour_apply
import paint
import screen
import tent as t
import tent_apply
import wells as w

# Recall weight, loss weight, movement cost, minimum gain, neighbour
# influence, horizontal amplitude, depth amplitude.
RULES = {
    "side": (1.25, 1.08, 0.004, 0.006, 0.25, 0.75, 0.0),
    "depth": (1.25, 1.08, 0.004, 0.006, 0.25, 0.0, 0.55),
    "both": (1.25, 1.08, 0.004, 0.006, 0.25, 0.75, 0.55),
    "firm": (1.3, 1.0, 0.001, 0.001, 0.12, 0.85, 0.72),
    "strong": (1.5, 0.97, 0.0006, 0.001, 0.27, 0.94, 0.64),
    "safe": (1.2, 1.13, 0.007, 0.015, 0.26, 0.64, 0.34),
    "precision": (0.72, 1.04, 0.002, 0.003, 0.18, 0.74, 0.48),
    "recall": (2.0, 1.06, 0.003, 0.004, 0.18, 0.74, 0.47),
    "gentle": (1.3, 1.02, 0.002, 0.002, 0.23, 0.52, 0.34),
    "sharp": (1.22, 1.02, 0.002, 0.005, 0.03, 0.78, 0.39),
    "smooth": (1.3, 1.02, 0.002, 0.003, 0.62, 0.76, 0.57),
    "loose": (1.32, 1.0, 0.001, 0.001, 0.18, 0.9, 0.28),
    "free": (1.24, 0.96, 0.0006, 0.001, 0.24, 1.0, 0.0),
    "thin": (1.18, 1.02, 0.006, 0.008, 0.22, 0.65, 0.18),
}


def read(a, key, curves):
    file = a.inputs / key / "index.npy"
    if not file.exists():
        return
    ix = np.load(file)
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    scores = np.load(a.scores / (key + ".npy"))[: len(ix)].astype(np.float32)
    if scores.shape != (len(ix), 2, 4, t.N) or not np.isfinite(scores).all():
        raise ValueError("Invalid pen scores")
    part, pos = axis.locations(p, lim, ix)
    return p, lim, s, ix, part, pos, scores


def offsets(part, pos, scores, variant):
    *config, xamp, yamp = RULES[variant]
    delta = np.zeros((len(pos), 2))
    for i, scale in enumerate([xamp, yamp]):
        if not scale:
            continue
        direction = np.zeros_like(delta)
        direction[:, i] = 1.0
        shift = tent_apply.offsets(
            pos,
            part,
            direction,
            scores[:, i],
            *config,
            paint.LIMIT,
            6.0,
            paint.MAX[i] / t.SEARCH,
            paint.MAX[i] * 0.88,
            2.65,
        )[:, i]
        delta[:, i] = shift * scale
    return delta


def apply(curves, inp, variant):
    if inp is None:
        return curves, 0
    p, lim, s, ix, part, pos, scores = inp
    if not len(ix):
        return curves, 0
    motion = offsets(part, pos, scores, variant)
    keep = np.abs(motion).max(1) >= 0.006
    if not keep.any():
        return curves, 0
    out = contour_apply.replace(p, ix[keep], motion[keep])
    return bundle.split(out, lim, s, len(curves)), int(keep.sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    screen.add(parser)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("scores", type=Path)
    parser.set_defaults(variants=list(RULES))
    a = parser.parse_args()
    offsets(
        np.zeros(2, np.int64), np.zeros(2), np.zeros((2, 2, 4, t.N), np.float32), "both"
    )
    screen.execute(a, read, apply)
