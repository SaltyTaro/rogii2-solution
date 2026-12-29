"""Change in the matched score when a given pen is present or absent.

Train on the marginal value in total matched F. Score changes below are
computed after clipping and optimally reassigning the entire window.
"""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import linear_sum_assignment

import agreement
import archive
import multiplicity as mu
import secwin
import wells as w

JOB = {}


def crop(parts, win):
    a = win * w.W
    # Clip once, including interpolated vertices on long segments.
    return [
        np.round(v, 2)
        for v in secwin.clip(parts, a + 0.05, a + w.W - 0.05)
        if len(v) > 1 and np.hypot(*np.diff(v, axis=0).T).sum() > 48.0
    ]


@njit(cache=True)
def common(q, p):
    # Both arrays have ascending depths. Track all covered points on
    # both paths, including at crossings and horizontal returns.
    n, m = len(q), len(p)
    hit = np.zeros(m, np.bool_)
    lo = 0
    num = 0
    for i in range(n):
        x, y = q[i]
        while lo < m and p[lo, 1] < y - 4.00000001:
            lo += 1
        ok = False
        for j in range(lo, m):
            if p[j, 1] > y + 4.00000001:
                break
            if (p[j, 0] - x) ** 2 + (p[j, 1] - y) ** 2 <= 16.00000001:
                hit[j] = True
                ok = True
        num += ok
    a = num / n
    b = np.sum(hit) / m
    return 2.0 * a * b / max(a + b, 1.0e-12)


def prep(q):
    return q.pts[np.argsort(q.pts[:, 1], kind="stable")], q.bbox


def matrix(rows, gt):
    out = np.zeros((len(rows), len(gt)))
    for i, r in enumerate(rows):
        a, (x, y, u, v) = prep(r)
        for j, (g, (left_x, t, h, b)) in enumerate(gt):
            if x > h + 4.001 or y > b + 4.001 or u < left_x - 4.001 or v < t - 4.001:
                continue
            out[i, j] = common(a, g)
    out[out < 0.5] = 0
    return out


def total(f):
    return f[linear_sum_assignment(-f)].sum()


def measure(key):
    a = JOB["a"]
    gt, zones = archive.load(a.truth, key, True)
    g = w.metric._Parts(gt)
    c = archive.load(a.source, key, allow_empty=True)
    p = w.metric._Parts(c)
    records = pd.read_parquet(
        a.features / (key + ".parquet"), columns=["id", "ya", "view", "slot", "closest"]
    )
    cols = ["ya", "view", "slot", "closest"]
    groups = {ya: d[cols].to_numpy() for ya, d in records.groupby("ya")}
    sources = [None] + [
        archive.load(a.views / v, key, allow_empty=True)
        for v in agreement.VIEWS[: a.donors]
    ]
    results = []
    nw = 0
    for ya, z in mu.zone_windows(zones):
        ref = [prep(r) for _, r in mu.wcurves(g, z)]
        if not ref:
            continue
        nw += 1
        if ya not in groups:
            continue
        q = mu.wcurves(p, z)
        n = len(q)
        m = len(ref)
        pos = {slot: i for i, (slot, _) in enumerate(q)}
        f = matrix([r for _, r in q], ref)
        base = total(f)
        den = 0.5 * (n + m)
        old = base / den
        alt = []
        values = []
        for _, view, s, j in groups[ya]:
            if view == 0:
                if s in pos:
                    after = total(np.delete(f, pos[s], axis=0))
                    gain = after / (den - 0.5) - old
                    results.append(
                        (
                            key,
                            ya,
                            view,
                            s,
                            n,
                            m,
                            old,
                            base - after,
                            gain,
                            np.nan,
                            f[pos[s]].max(),
                        )
                    )
            else:
                parts = crop(sources[view][s], ya // w.W)
                if not parts:
                    continue
                x = w.metric._prepare(parts, z)
                if x is not None:
                    alt.append(x)
                    values.append((view, s, j))
        other = matrix(alt, ref)
        for i, (view, s, j) in enumerate(values):
            group = np.vstack([f, other[i]])
            after = total(group) if other[i].max() > 0 else base
            gain = after / (den + 0.5) - old
            change = (
                total(np.delete(group, pos[j], axis=0)) / den - old
                if j in pos
                else np.nan
            )
            results.append(
                (
                    key,
                    ya,
                    view,
                    s,
                    n,
                    m,
                    old,
                    after - base,
                    gain,
                    change,
                    other[i].max(),
                )
            )
    return [(*r, nw) for r in results]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["source", "views", "features", "truth", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--jobs", type=int, default=19)
    p.add_argument("--donors", type=int, default=4)
    a = p.parse_args()
    JOB.update(a=a)
    t = time.monotonic()
    keys = archive.development(a.source)
    common(np.ones((2, 2)), np.ones((2, 2)))
    keys.sort(key=lambda k: -(a.source / (k + ".npz")).stat().st_size)
    with w.fork().Pool(a.jobs) as pool:
        groups = pool.map(measure, keys, chunksize=1)
    d = pd.DataFrame(
        [r for g in groups for r in g],
        columns="id ya view slot n_p n_g original contribution delta swap best_f nwin".split(),
    )
    d.to_parquet(a.out, index=False)
    print(len(d), len(keys), "wells", round(time.monotonic() - t, 2), "s")
    d["benefit"] = 1e6 * d.delta / d.nwin / len(keys)
    print(d.groupby("view").benefit.describe().round(3))
    y = d[d.delta > 1e-8]
    print(y.groupby("view").agg({"id": ["size", "nunique"], "benefit": "sum"}))


if __name__ == "__main__":
    main()
