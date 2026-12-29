"""Check how much retracing of the same stroke can be removed at the current resolution.

Evaluate simplification on development wells, keeping every part and both
endpoints. Constrained smoothing also leaves all sampled depths in place.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from numba import njit
import pandas as pd

import bundle
import wells as w

JOB = {}
METHODS = {
    "tiny": (0, 0.38, 0),
    "sketch": (0, 1.0, 0),
    "corners": (0, 2.2, 0),
    "major": (0, 3.6, 0),
    "short": (1, 0.9, 3.3),
    "steep": (1, 1.75, 4.2),
    "curved": (1, 2.8, 5.5),
    "reduce": (2, 1.0, 2.5),
    "deepen": (2, 2.3, 6.0),
    "shrink": (2, 0.35, 1.0),
}


@njit(cache=True)
def simplify(p, lim, policy, epsilon, span):
    out = p.copy()
    # Iterative RDP with distance to a finite line segment so a real
    # peak cannot disappear just because it has nearly constant depth.
    stack = np.empty((len(p) + 1, 2), np.int64)
    for part in range(len(lim) - 1):
        start = lim[part]
        end = lim[part + 1] - 1
        if end - start < 4 or p[end, 1] - p[start, 1] < 40:
            continue
        stack[0, 0] = start
        stack[0, 1] = end
        size = 1
        while size:
            size -= 1
            i, j = stack[size, 0], stack[size, 1]
            if j <= i + 1:
                continue
            x, y = p[i, 0], p[i, 1]
            a = p[j, 0] - x
            b = p[j, 1] - y
            length = a * a + b * b + 1.0e-18
            worst = 0.0
            cut = -1
            for k in range(i + 1, j):
                dx, dy = p[k, 0] - x, p[k, 1] - y
                t = max(0.0, min(1.0, (dx * a + dy * b) / length))
                r = (dx - a * t) ** 2 + (dy - b * t) ** 2
                if r > worst:
                    cut = k
                    worst = r
            if cut < 0:
                continue
            if worst > epsilon**2:
                stack[size, 0] = i
                stack[size, 1] = cut
                stack[size + 1, 0] = cut
                stack[size + 1, 1] = j
                size += 2
                continue
            if policy == 1:
                # Only change a short traversal with backtracking.
                if b > span or abs(a) < 5 or b < 0:
                    continue
                travel = 0.0
                for k in range(i + 1, j + 1):
                    travel += abs(p[k, 0] - p[k - 1, 0])
                if travel < 1.65 * abs(a):
                    continue
            for k in range(i + 1, j):
                # Collinear interior vertices keep the sampled endpoints
                # and prevent a point moving into another depth window.
                t = (p[k, 1] - y) / b if b > 0.01 else (k - i) / (j - i)
                t = min(1.0, max(0.0, t))
                out[k, 0] = np.round(x + t * a, 2)
    return out


@njit(cache=True)
def smooth(p, lim, scale, limit):
    # Horizontal total variation regularization, respecting unchanged endpoints.
    out = p.copy()
    for _ in range(2):
        for j in range(len(lim) - 1):
            i0, i1 = lim[j], lim[j + 1]
            if p[i1 - 1, 1] - p[i0, 1] < 40:
                continue
            for i in range(i0 + 1, i1 - 1):
                a, b, c = out[i - 1, 0], out[i, 0], out[i + 1, 0]
                d = max(min(a, c) - b, 0.0) + min(max(a, c) - b, 0.0)
                v = scale / (1.0 + max(0.0, p[i + 1, 1] - p[i - 1, 1] - 2.5))
                u = b + min(v, max(-v, d)) - p[i, 0]
                out[i, 0] = np.round(p[i, 0] + min(limit, max(-limit, u)), 2)
    return out


def adjust(p, lim, method):
    policy, epsilon, span = METHODS[method]
    if policy == 2:
        return smooth(p, lim, epsilon, span)
    return simplify(p, lim, policy, epsilon, span)


def measure(key):
    gt = JOB["truth"]
    y = w.metric._parse_curves(gt.at[key, "curves"], ValueError, key)
    zone = np.asarray(json.loads(gt.at[key, "zone"]), float)
    c = w.parse(JOB["pred"][key])
    p, n, s = w.metric._flat(c)
    lim = np.r_[0, np.cumsum(n)]
    row = {"id": key, "base": w.measure(y, c, zone)}
    for name in JOB["args"].methods:
        q = adjust(p, lim, name)
        row[name] = w.measure(y, bundle.split(q, lim, s, len(c)), zone)
        row["dx_" + name] = np.abs(q[:, 0] - p[:, 0]).sum() / len(p)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument(
        "--methods", nargs="+", choices=list(METHODS), default=list(METHODS)
    )
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=18)
    a = parser.parse_args()
    start = time.monotonic()
    sol = w.truth()
    frame = w.roster(sol.index)
    frame = frame[~frame.reserved]
    for method in a.methods:
        adjust(np.zeros((6, 2)), np.array([0, 6]), method)
    pred = {k: v for k, v in w.read_zip(a.name) if k in frame.index}
    JOB.update(pred=pred, truth=sol.loc[frame.index], args=a)
    with w.fork().Pool(a.jobs) as pool:
        stats = pool.map(
            measure, sorted(pred, key=lambda k: -len(pred[k])), chunksize=1
        )
    results = frame.join(pd.DataFrame(stats).set_index("id"))
    results.to_csv(a.save)
    w.report(results, a.methods)
    print(f"Finished in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
