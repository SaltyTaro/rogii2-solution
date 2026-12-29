"""Score and apply two-way coverage predictions to interior vertices."""

import argparse
import json
from pathlib import Path
import time

from numba import njit
import numpy as np
import pandas as pd

import contours as c
import sweeps
import bundle
import vertical
import wells as w

# maximum move, squared cost, neighbour weight, recall weight, x/y policy
RECIPES = {
    "fine": (1.5, 0.009, 0.40, 0.50, 0),
    "mid": (2.5, 0.004, 0.38, 0.50, 0),
    "strong": (4.5, 0.0012, 0.38, 0.50, 0),
    "smooth": (3.5, 0.0025, 0.70, 0.50, 0),
    "sharp": (2.5, 0.004, 0.06, 0.50, 0),
    "recall": (2.5, 0.004, 0.38, 0.79, 0),
    "precision": (2.5, 0.004, 0.38, 0.18, 0),
    "joint": (2.5, 0.004, 0.38, 0.50, 1),
    "lateral": (2.5, 0.004, 0.38, 0.50, 2),
    "depth": (2.5, 0.004, 0.38, 0.50, 3),
    "blend": (4.0, 0.002, 0.54, 0.54, 4),
    # Optional separate limits, quadratic cost and recall weight in depth.
    "both": (4.0, 0.0015, 0.19, 0.50, 1),
    "balanced": (4.0, 0.0013, 0.25, 0.52, 1, 1.8, 0.007, 0.46),
    "soft": (3.0, 0.002, 0.47, 0.52, 1, 1.6, 0.007, 0.36),
    "extent": (5.0, 0.0007, 0.28, 0.55, 1, 1.75, 0.009, 0.40),
    "flat": (4.0, 0.0013, 0.12, 0.52, 1, 2.5, 0.0036, 0.35),
    "vigorous": (5.0, 0.0006, 0.22, 0.51, 1, 3.0, 0.0025, 0.46),
    "conservative": (2.25, 0.003, 0.24, 0.48, 1, 1.25, 0.011, 0.50),
    "close": (3.5, 0.0015, 0.18, 0.45, 1, 2.25, 0.004, 0.45),
    "separate": (4.0, 0.0012, 0.33, 0.60, 1, 1.9, 0.005, 0.40),
}
JOB = {}

# Movement and costs in the sweep model use half-pixels.
DEPTH = {
    "limited": (1.5, 0.006, 0.35, 0.4, 3),
    "small": (2.4, 0.004, 0.30, 0.45, 3),
    "soft": (3.0, 0.002, 0.42, 0.45, 3),
    "more": (5.5, 0.001, 0.32, 0.45, 3),
    "max": (6.0, 0.0005, 0.30, 0.45, 3),
    "local": (4.0, 0.002, 0.03, 0.42, 3),
    "average": (3.5, 0.0016, 0.90, 0.36, 3),
    "p": (3.5, 0.002, 0.42, 0.20, 3),
    "r": (3.5, 0.002, 0.42, 0.70, 3),
}


@njit(cache=True)
def corrections(
    ix, p, max_move, penalty, smooth, recall, policy, dy=-1.0, ycost=-1.0, yrecall=-1.0
):
    n = len(ix)
    out = np.zeros((n, 2), np.float64)
    benefit = np.zeros((n, 2), np.float32)
    for u in range(2):
        limit = dy if (u and dy > 0.0) else max_move
        cost = ycost if (u and ycost > 0.0) else penalty
        rweight = yrecall if (u and yrecall >= 0.0) else recall
        if (policy == 2 and u == 1) or (policy == 3 and u == 0):
            continue
        value = np.zeros((n, c.N), np.float32)
        axis = 0 if p.shape[2] == 1 else u
        for i in range(n):
            for j in range(c.N):
                value[i, j] = (1.0 - rweight) * p[i, 0, axis, j] + rweight * p[
                    i, 1, axis, j
                ]
        for i in range(n):
            left = i > 0 and ix[i - 1] + 1 == ix[i]
            right = i + 1 < n and ix[i + 1] == ix[i] + 1
            total = 1 + smooth * (int(left) + int(right))
            merit = np.empty(c.N)
            for j in range(c.N):
                v = value[i, j]
                if left:
                    v += smooth * value[i - 1, j]
                if right:
                    v += smooth * value[i + 1, j]
                merit[j] = v / total
            score = np.empty(c.N)
            for j in range(c.N):
                d = j - c.SEARCH
                opt = merit[j]
                if 0 < j < c.N - 1:
                    opt = 0.18 * (merit[j - 1] + merit[j + 1]) + 0.64 * merit[j]
                score[j] = opt - cost * d * d - 0.12 * max(0.0, abs(d) - limit) ** 2
            k = np.argmax(score)
            sub = 0.0
            if 0 < k < c.N - 1:
                den = max(1.0e-6, 2.0 * score[k] - score[k - 1] - score[k + 1])
                sub = max(-0.5, min(0.5, 0.5 * (score[k + 1] - score[k - 1]) / den))
            d = max(-limit, min(limit, k + sub - c.SEARCH))
            out[i, u] = d
            benefit[i, u] = score[k] - score[c.SEARCH] + cost * d**2
    if policy in (0, 4):
        for i in range(n):
            best = max(benefit[i, 0], benefit[i, 1])
            if best > 1.0e-8:
                power = 1.55 if policy == 0 else 0.72
                a, b = benefit[i, 0] ** power, benefit[i, 1] ** power
                out[i, 0] *= a / (a + b)
                out[i, 1] *= b / (a + b)
    return out


def replace(points, ix, delta):
    if not np.isfinite(delta).all() or len(ix) != len(delta):
        raise ValueError("Invalid path displacement")
    result = points.copy()
    result[ix, 0] = np.round(points[ix, 0] + delta[:, 0], 2)
    # Depth order is constrained by unchanged vertices on either side.
    keep = delta[:, 1] != 0.0
    if keep.any():
        result[:, 1] = vertical.constrain(points[:, 1], ix[keep], delta[keep, 1])
    if np.any((np.diff(points[:, 1]) >= 0) & (np.diff(result[:, 1]) < 0)):
        raise ValueError("Reversed depth order")
    return result


def load_score(a, key):
    ix = np.load(a.folder / key / "index.npy")
    scores = [np.load(path / (key + ".npy")).astype(np.float32) for path in a.probs]
    prob = scores[0]
    for q in scores[1:]:
        prob += q
    prob /= len(scores)
    axes = 1 if a.sweeps else 2
    if prob.shape != (len(ix), 2, axes, c.N) or not np.isfinite(prob).all():
        raise ValueError(f"Invalid contour estimates in {key}")
    return ix, prob


def changes(ix, prob, recipe):
    if prob.shape[2] == 1:
        return corrections(ix, prob, *DEPTH[recipe]) * 0.5
    return corrections(ix, prob, *RECIPES[recipe])


def evaluate(key):
    sol, a = JOB["gt"], JOB["args"]
    gt = w.metric._parse_curves(sol.at[key, "curves"], ValueError, key)
    z = np.asarray(json.loads(sol.at[key, "zone"]), float)
    curves = w.parse(JOB["pred"][key])
    pts, length, sid = w.metric._flat(curves)
    lim = np.r_[0, np.cumsum(length)]
    ix, prob = load_score(a, key)
    if not np.array_equal(ix, a.src.selected(pts, lim)):
        raise ValueError(f"Changed source geometry for {key}")
    d = {"id": key, "base": w.measure(gt, curves, z)}
    for recipe in a.recipes:
        change = changes(ix, prob, recipe)
        q = replace(pts, ix, change)
        d[recipe] = w.measure(gt, bundle.split(q, lim, sid, len(curves)), z)
    return d


def write(task):
    key, cell = task
    args = JOB["args"]
    curves = w.parse(cell)
    pts, sizes, sid = w.metric._flat(curves)
    lim = np.r_[0, np.cumsum(sizes)]
    ix, prob = load_score(args, key)
    if not np.array_equal(ix, args.src.selected(pts, lim)):
        raise ValueError("Prediction does not belong to input")
    d = changes(ix, prob, args.recipes[0])
    new = bundle.split(replace(pts, ix, d), lim, sid, len(curves))
    return key, w.pack(new)


def warmup():
    ix = np.array([1], np.int32)
    prob = np.zeros((1, 2, 2, c.N), np.float32)
    corrections(ix, prob, *RECIPES["mid"])
    corrections(ix, prob, *RECIPES["balanced"])
    vertical.constrain(np.arange(6.0).reshape(3, 2)[:, 1], ix, np.ones(1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("folder", type=Path)
    p.add_argument("probs", nargs="+", type=Path)
    p.add_argument("--recipes", nargs="+")
    p.add_argument("--sweeps", action="store_true")
    p.add_argument("--save", required=True, type=Path)
    p.add_argument("--jobs", type=int, default=24)
    p.add_argument("--test", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    a.src = sweeps if a.sweeps else c
    choices = DEPTH if a.sweeps else RECIPES
    if not a.recipes:
        a.recipes = list(choices)
    elif not set(a.recipes).issubset(choices):
        p.error(f"Select from {list(choices)}")
    JOB["args"] = a
    warmup()
    if a.write:
        if len(a.recipes) != 1:
            p.error("One recipe required")
        with w.fork().Pool(a.jobs) as pool:
            w.dump_zip(
                pool.imap(write, w.read_zip(a.name, a.test), chunksize=1), a.save
            )
        return
    if a.test:
        p.error("Use --write for test inference")
    start = time.monotonic()
    gt = w.truth()
    roster = w.roster(gt.index)
    dev = roster[~roster.reserved]
    pred = {k: v for k, v in w.read_zip(a.name) if k in dev.index}
    JOB.update(gt=gt, pred=pred)
    with w.fork().Pool(a.jobs) as pool:
        rows = pool.map(
            evaluate, sorted(pred, key=lambda k: -len(pred[k])), chunksize=1
        )
    summary = dev.join(pd.DataFrame(rows).set_index("id"))
    summary.to_csv(a.save)
    w.report(summary, a.recipes)
    print(f"Finished in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
