"""Score closely spaced normal displacements with a short falloff."""

import argparse
from pathlib import Path

import numpy as np
import archive
import arc_apply
import bundle
import contour_apply
import fine
import screen
import tent
import tent_apply
import wells as w


# Recall weight, cost of lost score, penalty on movement, gain threshold,
# local smoothing, amplitude and density of added control points.
OPTIONS = {
    "tiny": (1.30, 1.06, 0.005, 0.001, 0.26, 0.20, 2),
    "partial": (1.30, 1.06, 0.005, 0.001, 0.26, 0.32, 2),
    "mild": (1.22, 1.09, 0.008, 0.006, 0.4, 0.29, 2),
    "low": (1.12, 1.04, 0.003, 0.003, 0.12, 0.32, 2),
    "smallrec": (1.8, 1.03, 0.004, 0.001, 0.28, 0.30, 2),
    "slight": (1.33, 1.01, 0.001, 0.000, 0.02, 0.24, 2),
    "small": (1.30, 1.06, 0.005, 0.001, 0.26, 0.45, 2),
    "local": (1.35, 1.03, 0.003, 0.002, 0.15, 0.62, 2),
    "safe": (1.35, 1.06, 0.007, 0.009, 0.30, 0.63, 2),
    "medium": (1.48, 1.02, 0.004, 0.002, 0.36, 0.70, 2),
    "firm": (1.50, 1.00, 0.001, 0.001, 0.14, 0.80, 2),
    "large": (1.50, 0.98, 0.0005, 0.000, 0.02, 0.88, 2),
    "recall": (2.50, 1.06, 0.004, 0.002, 0.18, 0.66, 2),
    "precision": (0.78, 1.04, 0.004, 0.002, 0.16, 0.65, 2),
    "move": (1.45, 1.03, 0.003, 0.001, 0.16, 0.67, 0),
    "narrow": (1.35, 1.09, 0.007, 0.011, 0.36, 0.64, 1),
    "smooth": (1.45, 1.03, 0.003, 0.001, 0.60, 0.68, 2),
    "direct": (1.32, 1.01, 0.002, 0.002, 0.0, 0.77, 2),
    "calibrated": (1.50, 0.98, 0.006, 0.005, 0.22, 0.52, 2),
}


def read(a, key, curves):
    return tent_apply.read(a, key, curves, fine.STEP)


def apply(curves, inp, variant):
    p, lim, s, left, alpha, part, edges, ss, pos, norm, scores = inp
    if not len(left):
        return curves, 0
    *options, amp, density = OPTIONS[variant]
    move = tent_apply.offsets(
        pos,
        part,
        norm,
        scores,
        *options,
        fine.LIMIT,
        fine.STEP,
        fine.MAXMOVE / tent.SEARCH,
        2.9,
        1.85,
    )
    share = (np.abs(move).max(1) > 0.80).mean()
    amp *= np.clip((0.25 - share) / 0.12, 0.0, 1.0)
    if amp == 0.0:
        return curves, 0
    raw = arc_apply.interpolate(p, lim, edges, ss, pos, move, fine.STEP)
    points, shift, ends = arc_apply.insert(p, lim, raw, left, alpha, move, density, amp)
    ix = np.flatnonzero(np.abs(shift).max(1) >= 0.006)
    if not len(ix):
        return curves, 0
    out = contour_apply.replace(points, ix, shift[ix])
    return bundle.split(out, ends, s, len(curves)), len(ix)


def batch_one(key):
    a = screen.JOB["args"]
    if (a.cache / (key + ".npz")).exists():
        raise FileExistsError(key)
    c = archive.load(a.source, key)
    out, n = apply(c, read(a, key, c), a.variants[0])
    archive.put(a.cache, key, out)
    return n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("inputs", type=Path)
    p.add_argument("scores", type=Path)
    p.add_argument("--batch-test", action="store_true")
    p.set_defaults(variants=list(OPTIONS))
    a = p.parse_args()
    tent_apply.offsets(
        np.zeros(1),
        np.zeros(1, np.int32),
        np.ones((1, 2)),
        np.zeros((1, 4, tent.N), np.float32),
        *OPTIONS["local"][:5],
        fine.LIMIT,
        fine.STEP,
        fine.MAXMOVE / tent.SEARCH,
        2.9,
        1.85,
    )
    if a.batch_test:
        if a.truth or not a.cache or len(a.variants) != 1:
            raise ValueError("Use a single setting and supply the test destination")
        keys = sorted(f.stem for f in a.scores.glob("*.npy"))
        if keys != sorted(d.parent.name for d in a.inputs.glob("*/index.npy")):
            raise ValueError("Incomplete predictions")
        screen.JOB.update(args=a)
        with w.fork().Pool(a.jobs) as pool:
            count = sum(pool.map(batch_one, keys, chunksize=1))
        print(f"{count} edits on a batch of {len(keys)} wells")
    else:
        screen.execute(a, read, apply)
