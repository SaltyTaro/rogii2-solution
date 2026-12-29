"""Resolve lateral position near a free endpoint without moving it in depth."""

import argparse
from pathlib import Path
from PIL import Image
from numba import njit
import numpy as np

import bundle
import hinge
import screen
import wells as w


OPTIONS = {
    # Recall weight, adverse weight, distance penalty, evidence, fraction,
    # maximum movement, near edge only (1), interior only (2).
    "regular": (1.0, 1.0, 0.002, 0.02, 0.86, 16.0, 0),
    "small": (1.0, 1.15, 0.005, 0.02, 0.65, 12.0, 0),
    "full": (1.0, 0.92, 0.001, 0.01, 0.98, 20.0, 0),
    "safe": (1.2, 1.22, 0.009, 0.025, 0.65, 14.0, 0),
    "snap": (1.3, 1.0, 0.001, 0.025, 0.91, 20.0, 0),
    "trim": (0.74, 1.0, 0.002, 0.017, 0.92, 18.0, 0),
    "care": (1.05, 1.25, 0.007, 0.12, 0.71, 14.0, 0),
    "short": (1.0, 1.03, 0.006, 0.006, 0.75, 7.0, 0),
    "edge": (1.0, 1.0, 0.002, 0.02, 0.86, 16.0, 1),
    "inner": (1.0, 1.0, 0.002, 0.02, 0.86, 16.0, 2),
    "mild": (1.0, 1.0, 0.002, 0.02, 0.5, 12.0, 0),
}


@njit(cache=True)
def move(p, arc, table, scores, width, rec, risk, penalty, min_gain, amp, limit, rule):
    out = p.copy()
    edits = 0
    for j in range(len(table)):
        a, i, b, s, _, _ = table[j]
        y = p[i, 1]
        near = min(y % 1600, 1600.0 - y % 1600) < 5.0
        if (rule == 1 and not near) or (rule == 2 and near):
            continue
        if near and (p[a, 1] == p[a + 1, 1] if a == i else p[b, 1] == p[b - 1, 1]):
            continue
        best = min_gain
        step = 0.0
        for k in range(1, len(hinge.END_MOVES)):
            dx = hinge.END_MOVES[k, 0]
            if abs(dx) > limit:
                continue
            pr = scores[j, k]
            merit = (
                pr[0] + rec * pr[1] - risk * (pr[2] + rec * pr[3]) - penalty * dx * dx
            )
            if merit > best:
                best, step = merit, amp * dx
        if step == 0.0:
            continue
        valid = True
        for u in range(a, b + 1):
            val, _ = hinge.weights(p, arc, a, i, b, s, arc[u], p[u, 1])
            if val == 0.0:
                continue
            z = np.round(p[u, 0] + val * step, 2)
            if z < 0.0 or z >= width:
                valid = False
                break
            out[u, 0] = z
        for u in range(a, b):
            if (
                p[u + 1, 1] == p[u, 1]
                and (p[u + 1, 0] - p[u, 0]) * (out[u + 1, 0] - out[u, 0]) <= 0
            ):
                valid = False
                break
        if valid:
            edits += 1
        else:
            out[a : b + 1] = p[a : b + 1]
    return out, edits


def read(a, key, curves):
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    table, arc = hinge.anchors(p, lim, True, a.lateral)
    with np.load(a.data / (key + ".npz")) as d:
        if not np.array_equal(d["table"], table):
            raise ValueError("Changed endpoints")
    scores = np.load(a.pred / (key + ".npy")).astype(np.float32)
    if (
        scores.shape != (len(table), len(hinge.END_MOVES), 6)
        or not np.isfinite(scores).all()
    ):
        raise ValueError(key)
    with Image.open(a.paths[key]) as im:
        width = im.width
    return p, lim, s, table, arc, scores, width


def apply(curves, inputs, kind):
    p, lim, s, table, arc, scores, width = inputs
    out, n = move(p, arc, table, scores, width, *OPTIONS[kind])
    return (bundle.split(out, lim, s, len(curves)) if n else curves), n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    screen.add(parser)
    parser.add_argument("data", type=Path)
    parser.add_argument("pred", type=Path)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--lateral", action="store_true")
    parser.set_defaults(variants=list(OPTIONS))
    a = parser.parse_args()
    folders = ("test_images_01", "test_images_02") if a.test else ("train_images_b12",)
    a.paths = {z.stem: z for d in folders for z in (w.DATA / d).glob("*.tif")}
    move(
        np.zeros((2, 2)),
        np.zeros(2),
        np.empty((0, 6), np.int32),
        np.empty((0, len(hinge.END_MOVES), 6), np.float32),
        1000,
        *OPTIONS["regular"],
    )
    screen.execute(a, read, apply)
