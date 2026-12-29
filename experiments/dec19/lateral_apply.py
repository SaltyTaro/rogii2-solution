"""Move vertices of short strokes while preserving order and length limits."""

import argparse
from pathlib import Path
from numba import njit
import numpy as np
import axis
import bundle
from experiments.dec19 import lateral
import screen
import tent as t
import tent_apply
import wells as w


# recall, loss weight, movement cost, gain threshold, coupling, x and y
# amplitude, movement share guard, adjustment at free ends
OPTIONS = {
    "gentle": (1.38, 1.14, 0.012, 0.015, 0.23, 0.55, 0.34, 0.29, 0.75),
    "guard": (1.35, 1.07, 0.007, 0.004, 0.25, 0.79, 0.5, 0.32, 0.82),
    "offset": (1.38, 1.03, 0.005, 0.003, 0.25, 0.72, 0.59, 1.5, 1.0),
    "weak": (1.15, 1.06, 0.008, 0.003, 0.3, 0.45, 0.38, 1.5, 0.7),
    "full": (1.40, 1.01, 0.003, 0.001, 0.2, 0.95, 0.92, 1.5, 1.0),
    "precision": (0.70, 1.07, 0.007, 0.004, 0.28, 0.8, 0.58, 1.5, 1.0),
    "recall": (2.5, 1.07, 0.007, 0.004, 0.28, 0.8, 0.58, 1.5, 1.0),
    "xonly": (1.4, 1.05, 0.006, 0.004, 0.27, 0.86, 0.0, 1.5, 1.0),
    "yonly": (1.4, 1.05, 0.006, 0.004, 0.27, 0.0, 0.82, 1.5, 1.0),
    "emphasis": (1.4, 1.06, 0.006, 0.007, 0.23, 0.94, 0.21, 1.5, 0.92),
    "turn": (1.4, 1.12, 0.01, 0.01, 0.09, 0.76, 0.32, 0.4, 0.72),
    "held": (1.4, 1.05, 0.006, 0.004, 0.28, 0.84, 0.7, 1.5, 0.0),
    "smooth": (1.4, 1.04, 0.006, 0.004, 0.58, 0.90, 0.68, 1.5, 0.93),
    "local": (1.4, 1.0, 0.001, 0.001, 0.0, 0.83, 0.64, 1.5, 1.0),
    "select": (1.35, 1.23, 0.015, 0.025, 0.20, 0.8, 0.68, 1.5, 1.0),
    "sparse": (1.15, 1.3, 0.017, 0.06, 0.16, 0.66, 0.54, 0.18, 0.65),
    "wide": (1.35, 0.97, 0.001, 0.001, 0.33, 1.12, 0.97, 1.5, 1.0),
}


def read(a, key, curves):
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    ix = lateral.selected(p, lim)
    if not np.array_equal(np.load(a.inputs / key / "index.npy"), ix):
        raise ValueError(f"Different short strokes in {key}")
    scores = np.load(a.pred / (key + ".npy"))[: len(ix)].astype(np.float32)
    if scores.shape != (len(ix), 2, 4, t.N) or not np.isfinite(scores).all():
        raise ValueError("Invalid scores")
    part, pos = axis.locations(p, lim, ix)
    return p, lim, s, ix, part, pos, scores


@njit(cache=True)
def project(p, lim, ix, part, change, end_weight):
    # Isotonic projection is limited to the affected interval in each
    # part. Endpoints can move slightly within their original window.
    q = p.copy()
    i = 0
    while i < len(ix):
        k = part[i]
        a, b = lim[k], lim[k + 1]
        lo, hi = ix[i], ix[i]
        j = i + 1
        while j < len(ix) and part[j] == k and ix[j] == ix[j - 1] + 1:
            hi = ix[j]
            j += 1
        lower = p[lo - 1, 1] if lo > a else max(0.0, p[lo, 1] - 2.5 * end_weight)
        upper = p[hi + 1, 1] if hi + 1 < b else p[hi, 1] + 2.5 * end_weight
        depth = np.empty(j - i)
        n = np.zeros(j - i, np.int32)
        r = 0
        for t0 in range(i, j):
            h = ix[t0]
            rate = end_weight if h == a or h == b - 1 else 1.0
            q[h, 0] = round(max(0.0, p[h, 0] + rate * change[t0, 0]), 2)
            depth[r] = p[h, 1] + rate * change[t0, 1]
            n[r] = 1
            while r > 0 and depth[r] < depth[r - 1]:
                depth[r - 1] = (depth[r] * n[r] + depth[r - 1] * n[r - 1]) / (
                    n[r] + n[r - 1]
                )
                n[r - 1] += n[r]
                r -= 1
            r += 1
        h = lo
        for ind in range(r):
            val = max(lower, min(upper, round(depth[ind], 2)))
            for _ in range(n[ind]):
                q[h, 1] = val
                h += 1
        d = 0.0
        bad = False
        for h in range(a + 1, b):
            d += np.hypot(q[h, 0] - q[h - 1, 0], q[h, 1] - q[h - 1, 1])
            if q[h, 1] < q[h - 1, 1]:
                bad = True
        if bad or d < 55.0:
            q[a:b] = p[a:b]
        i = j
    return q


def apply(curves, data, variant):
    p, lim, s, ix, part, pos, scores = data
    if not len(ix):
        return curves, 0
    *config, xscale, yscale, guard, end_weight = OPTIONS[variant]
    move = np.zeros((len(ix), 2))
    for j, scale in enumerate((xscale, yscale)):
        if not scale:
            continue
        unit = np.zeros_like(move)
        unit[:, j] = 1.0
        d = tent_apply.offsets(pos, part, unit, scores[:, j], *config)[:, j]
        scale *= np.clip((guard - (np.abs(d) > 1.0).mean()) / 0.11, 0.0, 1.0)
        move[:, j] = scale * d
    out = project(p, lim, ix, part, move, end_weight)
    n = int((np.abs(out[ix] - p[ix]).max(1) > 0.001).sum())
    return (bundle.split(out, lim, s, len(curves)), n) if n else (curves, 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    screen.add(parser)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("pred", type=Path)
    parser.set_defaults(variants=list(OPTIONS))
    a = parser.parse_args()
    tent_apply.offsets(
        np.zeros(1),
        np.zeros(1, np.int64),
        np.ones((1, 2)),
        np.zeros((1, 4, t.N), np.float32),
        *OPTIONS["guard"][:5],
    )
    project(
        np.zeros((4, 2)),
        np.array([0, 4]),
        np.array([2], np.int32),
        np.array([0]),
        np.zeros((1, 2)),
        1.0,
    )
    screen.execute(a, read, apply)
