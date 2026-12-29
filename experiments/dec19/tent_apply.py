"""Move a stroke only with evidence of a favourable change in coverage."""

import argparse
from pathlib import Path

from numba import njit
import numpy as np
import arc
import arc_apply
import bundle
import contour_apply
import normal as nm
import screen
import tent as t
import wells as w

# Relative recall, cost of lost coverage, cost of moving, minimum net
# change, coupling between neighbours, amplitude, control point density.
OPTIONS = {
    "mild": (1.4, 1.12, 0.015, 0.017, 0.18, 0.65, 1),
    "regular": (1.5, 1.0, 0.009, 0.003, 0.17, 0.78, 2),
    "medium": (1.35, 1.02, 0.006, 0.002, 0.33, 0.62, 2),
    "smooth": (1.55, 1.0, 0.008, 0.0, 0.6, 0.71, 2),
    "sparse": (1.25, 1.3, 0.018, 0.048, 0.16, 0.80, 1),
    "pick": (1.5, 1.15, 0.004, 0.025, 0.06, 0.67, 2),
    "firm": (1.5, 1.0, 0.001, 0.0, 0.11, 0.83, 2),
    "recall": (2.4, 1.06, 0.008, 0.004, 0.13, 0.68, 2),
    "precision": (0.72, 1.06, 0.008, 0.004, 0.13, 0.68, 2),
    "light": (1.25, 1.12, 0.004, 0.0, 0.05, 0.43, 2),
    "direct": (1.33, 0.93, 0.001, 0.006, 0.0, 1.0, 2),
    "tip": (1.33, 1.0, 0.012, 0.001, 0.08, 0.73, 0),
    "extra": (1.7, 0.94, 0.012, 0.001, 0.24, 0.88, 2),
    "deep": (1.8, 1.0, 0.002, 0.0, 0.55, 0.73, 2),
    "stable": (1.35, 1.02, 0.006, 0.002, 0.33, 0.62, 2),
    "calm": (1.45, 1.06, 0.004, 0.001, 0.30, 0.54, 2),
    "solid": (1.55, 1.0, 0.008, 0.0, 0.60, 0.71, 2),
    "focus": (1.4, 1.00, 0.004, 0.0, 0.45, 0.62, 2),
    "steadier": (1.35, 1.02, 0.006, 0.002, 0.33, 0.62, 2),
    "looser": (1.35, 1.02, 0.006, 0.002, 0.33, 0.62, 2),
}

# Large corrections distributed across an entire scan can signal a mismatch
# in print style. Reduce the amplitude as the share of large moves rises.
GUARDS = {
    "stable": 0.30,
    "calm": 0.30,
    "solid": 0.30,
    "focus": 0.30,
    "steadier": 0.25,
    "looser": 0.35,
}


@njit(cache=True)
def offsets(
    pos,
    part,
    norm,
    probs,
    rec,
    risk,
    cost,
    minimum,
    smooth,
    limit=t.LIMIT,
    step=t.STEP,
    unit=t.DELTA,
    maximum=3.5,
    depth=2.45,
):
    value = (
        probs[:, 0] + rec * probs[:, 1] - risk * (probs[:, 2] + rec * probs[:, 3])
    ) * limit
    value[:, t.SEARCH] = 0.0
    out = np.zeros((len(pos), 2))
    for j in range(len(pos)):
        v = value[j].copy()
        mass = 1.0
        vx, vy = norm[j]
        if smooth:
            for k in (j - 1, j + 1):
                if (
                    k < 0
                    or k >= len(pos)
                    or part[k] != part[j]
                    or abs(pos[k] - pos[j]) > step + 1
                ):
                    continue
                dot = vx * norm[k, 0] + vy * norm[k, 1]
                weight = smooth * dot**2
                mass += weight
                for i in range(t.N):
                    v[i] += weight * value[k, i if dot > 0 else t.N - i - 1]
        # Suppress a single-bin optimum at the edge of the search range.
        gain = np.zeros(t.N)
        for i in range(t.N):
            shift = (i - t.SEARCH) * unit
            merit = 0.68 * v[i] + 0.16 * (v[max(0, i - 1)] + v[min(t.N - 1, i + 1)])
            gain[i] = (
                merit / mass
                - cost * shift**2 * (1 + vy * vy)
                - 0.18 * max(0.0, abs(shift) - maximum) ** 2
            )
        peak = np.argmax(gain)
        dv = gain[peak] - gain[t.SEARCH]
        if minimum > 0.0 and dv < minimum * 0.14:
            continue
        z = peak - t.SEARCH
        offset = 0.0
        if 0 < peak < t.N - 1:
            slope = gain[peak + 1] - gain[peak - 1]
            denom = max(1.0e-8, 2 * gain[peak] - gain[peak - 1] - gain[peak + 1])
            offset = min(0.5, max(-0.5, 0.5 * slope / denom))
        d = unit * (z + offset)
        if minimum > 0.0:
            d *= min(1.0, dv / minimum)
        out[j, 0] = vx * d
        out[j, 1] = min(depth, max(-depth, vy * d))
    return out


def read(a, key, curves, step=t.STEP):
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    left, alpha, part, edges, ss = arc.lattice(p, lim, step)
    check = np.load(a.inputs / key / "index.npy")
    if not np.array_equal(left, check):
        raise ValueError("Input mismatch")
    scores = np.load(a.scores / (key + ".npy"))[: len(left)].astype(np.float32)
    if scores.shape != (len(left), 4, t.N) or not np.isfinite(scores).all():
        raise ValueError("Invalid scores")
    pos = ss[left] + (ss[left + 1] - ss[left]) * alpha
    return p, lim, s, left, alpha, part, edges, ss, pos, nm.axes(p, left), scores


def apply(curves, inp, variant):
    p, lim, s, left, alpha, part, edges, ss, pos, norm, scores = inp
    if not len(left):
        return curves, 0
    *option, amp, density = OPTIONS[variant]
    move = offsets(pos, part, norm, scores, *option)
    if variant in GUARDS:
        share = (np.abs(move).max(1) > 1.0).mean()
        amp *= np.clip((GUARDS[variant] - share) / 0.12, 0.0, 1.0)
        if amp == 0:
            return curves, 0
    raw = arc_apply.interpolate(p, lim, edges, ss, pos, move)
    points, shift, ends = arc_apply.insert(p, lim, raw, left, alpha, move, density, amp)
    ix = np.flatnonzero(np.abs(shift).max(1) >= 0.006)
    if not len(ix):
        return curves, 0
    out = contour_apply.replace(points, ix, shift[ix])
    return bundle.split(out, ends, s, len(curves)), len(ix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    screen.add(parser)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("scores", type=Path)
    parser.set_defaults(variants=list(OPTIONS))
    a = parser.parse_args()
    offsets(
        np.zeros(1),
        np.zeros(1, np.int32),
        np.ones((1, 2)),
        np.zeros((1, 4, t.N), np.float32),
        *OPTIONS["regular"][:5],
    )
    screen.execute(a, read, apply)
