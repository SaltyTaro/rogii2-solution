"""Apply axis-specific local motions, limiting displacement on unusual scans."""

import argparse
from pathlib import Path

import numpy as np

import axis
import bundle
import contour_apply
import contours
import screen
import tent as t
import tent_apply
import wells as w

# Recall weight, loss weight, motion penalty, minimum gain, neighbour
# coupling, horizontal amplitude, vertical amplitude, guard threshold.
OPTIONS = {
    "lateral": (1.35, 1.04, 0.006, 0.002, 0.32, 0.7, 0.0, 0.3),
    "depth": (1.35, 1.04, 0.006, 0.002, 0.32, 0.0, 0.6, 0.3),
    "joint": (1.35, 1.04, 0.006, 0.002, 0.32, 0.7, 0.6, 0.3),
    "average": (1.4, 1.0, 0.007, 0.002, 0.73, 0.68, 0.55, 0.3),
    "flex": (1.45, 1.0, 0.003, 0.001, 0.18, 0.75, 0.6, 0.3),
    "select": (1.3, 1.15, 0.010, 0.010, 0.17, 0.6, 0.46, 0.3),
    "firm": (1.45, 0.98, 0.002, 0.0, 0.25, 0.94, 0.75, 0.3),
    "small": (1.4, 1.0, 0.005, 0.001, 0.43, 0.44, 0.36, 0.3),
    "recall": (2.2, 1.09, 0.006, 0.002, 0.25, 0.7, 0.6, 0.3),
    "precision": (0.72, 1.04, 0.006, 0.002, 0.25, 0.7, 0.6, 0.3),
    "loose": (1.35, 1.04, 0.006, 0.002, 0.32, 0.7, 0.6, 0.66),
    "sharp": (1.26, 1.01, 0.005, 0.003, 0.03, 0.75, 0.44, 0.3),
    "side": (1.35, 1.13, 0.01, 0.012, 0.26, 0.61, 0.0, 0.22),
    "short": (1.35, 1.04, 0.006, 0.002, 0.32, 0.44, 0.0, 0.22),
    "calm": (1.35, 1.12, 0.008, 0.005, 0.38, 0.56, 0.34, 0.22),
    "nudge": (1.35, 1.08, 0.007, 0.007, 0.34, 0.51, 0.25, 0.19),
    "chosen": (1.43, 1.12, 0.008, 0.016, 0.20, 0.58, 0.24, 0.24),
    "tight": (1.32, 1.23, 0.013, 0.012, 0.22, 0.60, 0.32, 0.24),
    "more": (1.55, 1.12, 0.008, 0.006, 0.27, 0.60, 0.34, 0.25),
    "gentle": (1.35, 1.12, 0.005, 0.003, 0.27, 0.40, 0.25, 0.23),
    "light": (1.35, 1.05, 0.005, 0.002, 0.32, 0.38, 0.22, 0.21),
    "cautious": (1.35, 1.16, 0.009, 0.008, 0.32, 0.46, 0.26, 0.23),
    "peak": (1.42, 1.08, 0.007, 0.008, 0.12, 0.58, 0.20, 0.23),
}


def read(a, key, curves):
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    ix = contours.selected(p, lim)
    if not np.array_equal(ix, np.load(a.inputs / key / "index.npy")):
        raise ValueError("Input mismatch")
    scores = np.load(a.scores / (key + ".npy"))[: len(ix)].astype(np.float32)
    if scores.shape != (len(ix), 2, 4, t.N) or not np.isfinite(scores).all():
        raise ValueError("Invalid model scores")
    part, pos = axis.locations(p, lim, ix)
    return p, lim, s, ix, part, pos, scores


def actions(part, pos, scores, variant):
    *config, xamp, yamp, upper = OPTIONS[variant]
    delta = np.zeros((len(pos), 2))
    for i, scale in enumerate([xamp, yamp]):
        if not scale:
            continue
        direction = np.zeros_like(delta)
        direction[:, i] = 1
        shift = tent_apply.offsets(pos, part, direction, scores[:, i], *config)[:, i]
        scale *= np.clip((upper - (abs(shift) > 1.0).mean()) / 0.12, 0.0, 1.0)
        delta[:, i] = shift * scale
    return delta


def apply(curves, inp, variant):
    p, lim, s, ix, part, pos, scores = inp
    if not len(ix):
        return curves, 0
    move = actions(part, pos, scores, variant)
    keep = np.abs(move).max(1) >= 0.006
    if not np.any(keep):
        return curves, 0
    out = contour_apply.replace(p, ix[keep], move[keep])
    return bundle.split(out, lim, s, len(curves)), int(keep.sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    screen.add(parser)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("scores", type=Path)
    parser.set_defaults(variants=list(OPTIONS))
    a = parser.parse_args()
    actions(
        np.zeros(2, np.int64),
        np.zeros(2),
        np.zeros((2, 2, 4, t.N), np.float32),
        "joint",
    )
    screen.execute(a, read, apply)
