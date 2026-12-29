"""Infer the order of sector pens from the labelled strokes in one well.

The circular sensor positions give a second source of identity beyond colour.
In the two common print layouts the pens opposite one another are different.
The grey layout sometimes omits the grey stroke.
"""

import argparse
from itertools import permutations
from pathlib import Path
import time
import warnings
import numpy as np
from numba import njit
import pandas as pd
import wells as w

# Entry i gives the output channel for sensor i in angular order.
ORDERS = np.array([[0, 7, 4, 3, 6, 2, 1, 5], [0, 4, 2, 7, 1, 5, 3, 6]])
COS = np.cos((np.arange(8)[None, :] - np.arange(8)[:, None]) * np.pi / 4)
CHOICES = {k: np.array(list(permutations(range(k))), np.int32) for k in (7, 8)}
JOB = {}


def layout(r):
    if r.mean_G11 > 0.025:
        return 2
    if r.mean_L2 > 0.05:
        return 1
    return 0


def expected(family):
    inv = ORDERS[int(family == 2)].argsort()
    return COS[inv[:, None], inv[None, :]]


@njit(cache=True)
def optimal(likelihood, similarity, prior, perms):
    # Score a proposed correspondence between physical pen and input curve.
    best = -1.0e10
    second = -1.0e10
    sol = 0
    n = len(likelihood)
    for j in range(len(perms)):
        x = perms[j]
        score = 0.0
        for a in range(n):
            score += likelihood[x[a], a]
            for b in range(a):
                score += 0.15 * similarity[x[a], x[b]] * prior[a, b]
        if score > best:
            sol = j
            second = best
            best = score
        elif score > second:
            second = score
    return sol, best - second, best / n


def identify(x, sig, family):
    n = len(sig)
    s = sig[:, :, 2] + 0.13 * sig[:, :, 1] + 0.012 * sig[:, :, 0]
    s /= s[:, :, :1].clip(1)
    rate = 0.2 * s[:, :, 1] + 0.56 * s[:, :, 2] + 0.24 * s[:, :, 3]
    width = s[:, :, 6] + 0.14 * s[:, :, 5]
    scores = np.zeros((n, n))
    for j, c in enumerate([0, 0, 1, 1, 3, 3, 2, 2][:n]):
        v = rate[:, c]
        b = width[:, c]
        if j == 7 and family != 2:
            scores[:, j] = -0.45 * rate.max(1)
            continue
        scores[:, j] = 2.3 * v
        if family == 2:
            if j in (0, 2, 4, 7):
                scores[:, j] -= 0.22 * b
            else:
                scores[:, j] += 0.22 * b
        elif j == 0:
            scores[:, j] += 0.52 * v
        elif j in (3, 5):
            scores[:, j] += 0.14 * b + 0.2 * v
    z = x[:, ::3]
    z = z[:, np.isfinite(z).all(0)]
    if z.shape[1] < 50:
        return
    dif = z - z.mean(0)
    corr = np.nan_to_num(np.corrcoef(dif))
    if n == 8:
        i, j = np.triu_indices(8, 1)
        match = (abs(z[i] - z[j]) < 0.05).mean(-1)
        if match.max() > 0.91:
            return
    prior = expected(family)
    k, confidence, quality = optimal(scores, corr, prior, CHOICES[n])
    ids = CHOICES[n][k]
    angle = (corr[ids[:, None], ids[None, :]] * prior[:n, :n]).mean()
    return ids, confidence, angle, quality


def groups(root, key, style):
    f = root / (key + ".npz")
    with np.load(f) as data:
        if str(data["tag"]) not in {f"b{i:02d}" for i in range(1, 12)}:
            raise ValueError("Calibration requires training data only")
        s, y, sig = data["slots"], data["labels"], data["sig"]
    records = []
    for i, slots in enumerate(np.unique(s, axis=0)):
        n = (slots >= 0).sum()
        if n < 7 or n > 8 or (n == 8 and style == 0):
            continue
        mask = np.flatnonzero((s == slots).all(1))
        if len(mask) < 3:
            continue
        x = y[mask, :n].transpose(1, 0, 2).reshape(n, -1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            v = identify(x, sig[mask, :n].sum(0), style)
        if v is None:
            continue
        ids, margin, angle, q = v
        records.extend(
            (
                key,
                i,
                m,
                style,
                n,
                margin,
                angle,
                q,
                *np.pad(ids, (0, 8 - n), constant_values=-1),
            )
            for m in mask
        )
    return records


def one(k):
    return groups(JOB["root"], k, JOB["mode"][k])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("measure", type=Path)
    p.add_argument("save", type=Path)
    p.add_argument("--jobs", type=int, default=11)
    a = p.parse_args()
    start = time.monotonic()
    z = pd.read_parquet(a.measure)
    t = z[z.split.str.startswith("b") & (z.pure > 0.935) & (z.n >= 4)]
    mode = {r.id: layout(r) for r in t.itertuples()}
    JOB.update(root=a.root, mode=mode)
    keys = sorted(mode)
    one(keys[0])
    with w.fork().Pool(a.jobs) as pool:
        rows = pool.map(one, keys, chunksize=2)
    df = pd.DataFrame(
        [v for r in rows for v in r],
        columns="id block row style n margin angle quality p0 p1 p2 p3 p4 p5 p6 p7".split(),
    )
    df.to_parquet(a.save, index=False)
    print(
        f"{len(df)} strips {df.id.nunique()} wells in {time.monotonic() - start:.1f}s"
    )
    print(
        df.groupby(["style", "n"])
        .agg(
            {
                "id": ["size", "nunique"],
                "margin": "median",
                "angle": ["min", "median"],
                "quality": "median",
            }
        )
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
