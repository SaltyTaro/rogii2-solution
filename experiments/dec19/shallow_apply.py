"""Apply shifts across the short strokes, optionally with vertex predictions."""

import argparse
from pathlib import Path
import numpy as np
from numba import njit
import arc_apply
import archive
import bundle
from experiments.dec19 import lateral
import lateral_apply
import normal
import screen
import shallow
import tent
import tent_apply
import wells as w

# Recall, cost of losing coverage, movement cost, evidence threshold,
# coupling, amplitude, x and y share of the vertex estimate, extra points.
OPTIONS = {
    "tiny": (1.4, 1.1, 0.008, 0.006, 0.28, 0.23, 0.0, 0.0, 2),
    "small": (1.42, 1.09, 0.006, 0.005, 0.31, 0.39, 0.0, 0.0, 2),
    "light": (1.27, 1.05, 0.005, 0.002, 0.12, 0.39, 0.0, 0.0, 2),
    "mid": (1.5, 1.1, 0.005, 0.003, 0.4, 0.54, 0.0, 0.0, 2),
    "flex": (1.45, 1.05, 0.004, 0.002, 0.28, 0.63, 0.0, 0.0, 2),
    "lean": (1.6, 1.16, 0.011, 0.008, 0.24, 0.55, 0.0, 0.0, 1),
    "tight": (1.25, 1.19, 0.011, 0.012, 0.24, 0.47, 0.0, 0.0, 2),
    "paired": (1.6, 1.07, 0.006, 0.006, 0.18, 0.73, 1.0, 0.12, 2),
    "pairedrec": (2.25, 1.08, 0.006, 0.004, 0.23, 0.75, 1.0, 0.0, 2),
    "pairedlow": (1.55, 1.09, 0.008, 0.005, 0.26, 0.65, 0.9, 0.18, 2),
    "pairedsoft": (1.45, 1.15, 0.009, 0.008, 0.24, 0.76, 1.08, 0.16, 2),
    "pairedhigh": (1.75, 1.07, 0.006, 0.004, 0.19, 0.85, 1.08, 0.04, 2),
    "pairedx": (1.65, 1.07, 0.006, 0.004, 0.22, 0.74, 1.29, 0.04, 2),
    "pairedmid": (1.85, 1.07, 0.006, 0.004, 0.23, 0.71, 1.0, 0.33, 2),
    "low": (1.32, 1.09, 0.008, 0.005, 0.28, 0.39, 0.0, 0.0, 0),
    "moderate": (1.42, 1.04, 0.006, 0.003, 0.33, 0.64, 0.0, 0.0, 0),
    "inside": (1.42, 1.04, 0.006, 0.003, 0.33, 0.64, 0.0, 0.0, 1),
    "dense": (1.42, 1.04, 0.006, 0.003, 0.33, 0.64, 0.0, 0.0, 2),
    "focus": (1.45, 1.07, 0.006, 0.004, 0.16, 0.76, 0.0, 0.0, 2),
    "big": (1.4, 1.0, 0.002, 0.001, 0.18, 0.94, 0.0, 0.0, 2),
    "select": (1.35, 1.22, 0.014, 0.029, 0.28, 0.72, 0.0, 0.0, 2),
    "precise": (0.73, 1.08, 0.006, 0.005, 0.24, 0.73, 0.0, 0.0, 2),
    "recovery": (2.45, 1.08, 0.006, 0.005, 0.24, 0.73, 0.0, 0.0, 2),
    "combo": (1.4, 1.06, 0.006, 0.003, 0.3, 0.48, 1.0, 0.5, 2),
    "together": (1.4, 1.06, 0.006, 0.003, 0.3, 0.45, 1.0, 1.0, 2),
    "subset": (1.4, 1.06, 0.006, 0.003, 0.3, 0.36, 1.0, 0.8, 1),
    "lateral": (1.4, 1.06, 0.006, 0.003, 0.3, 0.76, 1.0, 0.0, 2),
    "split": (1.4, 1.05, 0.006, 0.003, 0.3, 0.57, 0.75, 0.56, 2),
    "mild": (1.4, 1.09, 0.009, 0.007, 0.32, 0.25, 1.0, 0.9, 1),
    "wider": (1.4, 1.0, 0.004, 0.001, 0.22, 0.79, 0.9, 0.58, 2),
}


def read(a, key, curves):
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    left, alpha, part, edges, ss = shallow.lattice(p, lim, tent.STEP)
    check = np.load(a.inputs / key / "index.npy")
    if not np.array_equal(left, check):
        raise ValueError("Input differs")
    scores = np.load(a.pred / (key + ".npy"))[: len(left)].astype(np.float32)
    if scores.shape != (len(left), 4, tent.N) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid output {key}")
    pos = ss[left] + (ss[left + 1] - ss[left]) * alpha
    base = np.zeros_like(p)
    if a.anchor:
        q, nn, ss0 = w.metric._flat(archive.load(a.anchor, key))
        if not (np.array_equal(n, nn) and np.array_equal(s, ss0)):
            raise ValueError(f"Changed parts {key}")
        base = q - p
    return (
        p,
        lim,
        s,
        left,
        alpha,
        part,
        edges,
        ss,
        pos,
        normal.axes(p, left),
        scores,
        base,
    )


@njit(cache=True)
def merge(p, lim, raw, left, alpha, move, density, base):
    q = np.empty((len(p) + len(left), 2))
    d = np.empty_like(q)
    ends = np.zeros_like(lim)
    j = k = 0
    for part in range(len(lim) - 1):
        for i in range(lim[part], lim[part + 1]):
            q[j] = p[i]
            d[j] = raw[i] + base[i]
            j += 1
            while k < len(left) and left[k] == i:
                m = k
                k += 1
                if density == 0:
                    continue
                frac = alpha[m]
                dx, dy = p[i + 1, 0] - p[i, 0], p[i + 1, 1] - p[i, 1]
                length = np.hypot(dx, dy)
                if length * min(frac, 1 - frac) < (4.8 if density == 1 else 2.7):
                    continue
                if p[i, 1] // 1600 != p[i + 1, 1] // 1600:
                    continue
                estimate = raw[i] * (1 - frac) + raw[i + 1] * frac
                if np.max(np.abs(estimate - move[m])) < (
                    0.32 if density == 1 else 0.16
                ):
                    continue
                q[j] = p[i] * (1 - frac) + p[i + 1] * frac
                d[j] = move[m] + base[i] * (1 - frac) + base[i + 1] * frac
                j += 1
        ends[part + 1] = j
    return q[:j], d[:j], ends


def apply(curves, data, variant):
    p, lim, s, left, alpha, part, edges, ss, pos, norm, scores, base = data
    if not len(left):
        return curves, 0
    *config, amp, sx, sy, density = OPTIONS[variant]
    move = amp * tent_apply.offsets(pos, part, norm, scores, *config)
    raw = arc_apply.interpolate(p, lim, edges, ss, pos, move, tent.STEP)
    good = np.flatnonzero(np.diff(edges) > 0)
    for offset in (0, 1):
        ix = lim[good + offset] - offset
        near = edges[good + offset] - offset
        take = abs(ss[ix] - pos[near]) <= tent.STEP
        raw[ix[take]] = move[near[take]]
    q, d, ends = merge(
        p, lim, raw, left, alpha, move, density, base * np.array([sx, sy])
    )
    changed = lateral.selected(q, ends)
    group = np.searchsorted(ends[1:], changed, side="right")
    out = lateral_apply.project(q, ends, changed, group, d[changed], 1.0)
    n = int((np.abs(out[changed] - q[changed]).max(1) > 0.001).sum())
    if not n:
        return curves, 0
    result = bundle.split(out, ends, s, len(curves))
    # When projection rejects an update, do not leave extra control points
    # subdividing the old stroke, especially on a section that doubles back.
    for k in np.flatnonzero(np.diff(ends) > np.diff(lim)):
        section = slice(ends[k], ends[k + 1])
        if np.array_equal(out[section], q[section]) or np.any(
            np.diff(out[section, 1]) < -1.0e-7
        ):
            slot = s[k]
            i = k - np.searchsorted(s, slot)
            result[slot][i] = curves[slot][i]
    return result, n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    screen.add(parser)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("pred", type=Path)
    parser.add_argument("--anchor", type=Path)
    parser.set_defaults(variants=list(OPTIONS))
    a = parser.parse_args()
    if not a.anchor:
        a.variants = [k for k in a.variants if not max(OPTIONS[k][-3:-1])]
        if not a.variants:
            raise ValueError("Vertex estimates required")
    p = np.zeros((4, 2))
    merge(p, np.array([0, 4]), p, np.array([2], np.int32), np.array([0.5]), p, 2, p)
    tent_apply.offsets(
        np.ones(1),
        np.ones(1, np.int32),
        np.zeros((1, 2)),
        np.zeros((1, 4, tent.N), np.float32),
        *OPTIONS["low"][:5],
    )
    screen.execute(a, read, apply)
