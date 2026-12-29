"""Upper bounds for cutting detached parts and trimming free ends.

Use development matches and measure how much recall would survive losing
each part, prefix or suffix. Truth never enters the inference pipeline.
"""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from numba import njit

import archive
import multiplicity as mu
import wells as w

JOB = {}


def clipped(sp, z):
    # As in the official clipper, retaining the part index of every sample.
    lo = np.searchsorted(sp.ys, z[:, 1].min(), "left")
    hi = np.searchsorted(sp.ys, z[:, 3].max(), "right")
    idx = np.sort(sp.order[lo:hi])
    pts = sp.pts[idx]
    part = sp.part[idx]
    inside = np.zeros(len(pts), bool)
    for x, y, r, b in z:
        inside |= (
            (pts[:, 0] >= x) & (pts[:, 0] <= r) & (pts[:, 1] >= y) & (pts[:, 1] <= b)
        )
    if not inside.any():
        return pts[:0], part[:0]
    continuous = np.r_[False, (np.diff(idx) == 1) & (np.diff(part) == 0)]
    run = np.cumsum(inside & ~(np.r_[False, inside[:-1]] & continuous))
    n = np.bincount(run[inside], minlength=run[-1] + 1)
    mask = inside & (n[run] >= w.metric.MIN_LEN / w.metric.STEP)
    seq = np.argsort(pts[mask, 1], kind="stable")
    return pts[mask][seq], part[mask][seq]


@njit(cache=True)
def costs(q, part, gt):
    n = len(q)
    bits = np.zeros(n, np.int64)
    first = np.zeros(n, np.int64)
    last = np.zeros(n, np.int64)
    count = np.zeros(part.max() + 1, np.int64)
    j = 0
    for x, y in gt:
        while j < n and q[j, 1] < y - 4.00001:
            j += 1
        lo = -1
        hi = -1
        k0 = -1
        for k in range(j, n):
            if q[k, 1] > y + 4.00001:
                break
            if (q[k, 0] - x) ** 2 + (q[k, 1] - y) ** 2 <= 16.00000001:
                bits[k] = 1
                if lo < 0:
                    lo = k
                    k0 = part[k]
                if part[k] != k0:
                    k0 = -2
                hi = k
        if lo >= 0:
            first[lo] += 1
            last[hi] += 1
            if k0 >= 0:
                count[k0] += 1
    return bits, first, last, count


def compute(key):
    a = JOB["a"]
    c = archive.load(a.source, key)
    gt, zone = archive.load(a.truth, key, True)
    g = w.metric._Parts(gt)
    p = w.metric._Parts(c)
    bounds = dict(mu.zone_windows(zone))
    results = []
    parts = []
    for r in JOB["records"][key].itertuples():
        z = bounds[r.ya]
        q, part = clipped(p.curves[r.pi], z)
        t = w.metric._clip_window(g.curves[r.gi], z)
        if len(q) < 130 or not len(t):
            continue
        t = t[np.argsort(t[:, 1], kind="stable")]
        hit, first, last, count = costs(q, part, t)
        h, b = hit.sum(), first.sum()

        def score(i, j, nn):
            pre = i / np.maximum(1.0, nn)
            rec = j / len(t)
            f = 2 * pre * rec / np.maximum(1.0e-8, pre + rec)
            return np.where(f >= 0.5, f, 0.0)

        f = score(h, b, len(q))
        if f < 0.5:
            continue
        meta = [key, r.ya, r.pi, len(q), float(f), r.D, r.nwin]
        if part.max() != part.min():
            n = np.bincount(part)
            tp = np.bincount(part, weights=hit)
            delta = score(h - tp, b - count, len(q) - n) - f
            for j in np.flatnonzero((n >= 50) & (n <= len(q) - 55)):
                pp = c[r.pi][j]
                parts.append(
                    meta
                    + [
                        j,
                        n[j],
                        len(pp),
                        pp[-1, 1] - pp[0, 1],
                        pp[0, 1] - r.ya,
                        r.ya + 1600 - pp[-1, 1],
                        delta[j],
                    ]
                )
        for side in range(2):
            step = -1 if side else 1
            tp = np.cumsum(hit[::step])
            fn = np.cumsum(first[::-1] if side else last)
            amt = np.arange(1, len(q) + 1)
            delta = score(h - tp, b - fn, len(q) - amt) - f
            delta[amt > len(q) - 80] = -1
            y = q[::step, 1]
            row = np.flatnonzero(np.abs(np.diff(y)) > 0.02)
            if not len(row):
                continue
            i = row[delta[row].argmax()]
            results.append(
                meta
                + [
                    side,
                    i + 1,
                    abs(y[i] - y[0]),
                    min(y[0] - r.ya, r.ya + 1600 - y[0]),
                    delta[i],
                ]
            )
    return results, parts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("truth", type=Path)
    p.add_argument("audit", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--jobs", type=int, default=23)
    a = p.parse_args()
    start = time.monotonic()
    ids = archive.development(a.source)
    table = pd.read_parquet(a.audit / "pred.parquet")
    wins = pd.read_parquet(a.audit / "win.parquet")
    table = table[(table.gi >= 0) & table.id.isin(ids)]
    table = table.merge(wins[["id", "ya", "nwin"]], on=["id", "ya"])
    JOB.update(a=a, records=dict(list(table.groupby("id"))))
    keys = sorted(
        JOB["records"], key=lambda k: -(a.source / (k + ".npz")).stat().st_size
    )
    costs(np.zeros((1, 2)), np.zeros(1, np.int64), np.zeros((1, 2)))
    with w.fork().Pool(a.jobs) as pool:
        r = pool.map(compute, keys, chunksize=1)
    for j, (tag, cols) in enumerate(
        [
            ("ends", "side length depth shift delta"),
            ("parts", "part length vertices depth start end delta"),
        ]
    ):
        df = pd.DataFrame(
            [v for x in r for v in x[j]],
            columns=("id ya slot n F D nwin " + cols).split(),
        )
        df["benefit"] = 1.0e6 * df.delta / df.D / df.nwin / len(ids)
        df.to_parquet(a.root / (tag + ".parquet"), index=False)
        print(
            f"{tag} {len(df)} examples, best positive sum {df.benefit.clip(lower=0).sum():.1f}"
        )
    print(f"Finished in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
