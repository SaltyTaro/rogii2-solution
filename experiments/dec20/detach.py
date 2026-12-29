"""Inspect existing scale connectors on the submitted geometry.

The image predictions are joined by location. They may carry a different
slot number after the window-level decisions. Optional training labels
measure full assignment changes only on development wells.
"""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

import archive
import balance
import cross_detail as cd
import multiplicity as mu
import wells as w

JOB = {}


def table(key, c):
    records = []
    for slot, parts in enumerate(c):
        if len(parts) < 2:
            continue
        for j, p in enumerate(parts):
            if len(p) > 7:
                continue
            x, y = p[0]
            u, v = p[-1]
            if abs(x - u) < 72 or abs(y - v) > 16:
                continue
            left_x, r, yl, yr = (x, u, y, v) if x < u else (u, x, v, y)
            t = 0.5 * (yl + yr)
            ya = int(t // 1600) * 1600
            if min(yl, yr) < ya + 0.5 or max(yl, yr) >= ya + 1599.5:
                continue
            records.append((slot, j, len(p), ya, left_x, r, yl, yr, t))
    cols = "slot part npoint ya l r yl yr y".split()
    d = pd.DataFrame(records, columns=cols)
    if d.empty:
        return d
    d["id"] = key
    m = JOB["heat"].get(key)
    # Measure the nearest original predicted transition at this scale.
    if m is not None:
        x = m[["l", "r", "y", "slot", "prior", "old_selected"]].to_numpy()
        best = []
        scores = []
        for left_x, r, t, s in d[["l", "r", "y", "slot"]].to_numpy():
            dist = (np.abs(x[:, 0] - left_x) + np.abs(x[:, 1] - r)) * 0.26 + abs(
                x[:, 2] - t
            )
            value = dist - (s == x[:, 3]) * 0.25 - 0.08 * x[:, 4] - 0.4 * x[:, 5]
            i = np.argmin(value)
            best.append(i)
            scores.append(dist[i])
        d["near"] = scores
        d = d.join(
            m.iloc[best]
            .reset_index(drop=True)
            .drop(columns="id ya l r y slot yl yr".split())
            .add_prefix("source_")
        )
    else:
        d["near"] = 10000.0
    inputs = d[["l", "r", "yl", "yr", "ya"]].values
    geom = np.zeros((len(d), len(cd.LIM) * 2 + 7))
    for slot, idx in d.groupby("slot").indices.items():
        parts = c[slot]
        others = [p for j, p in enumerate(parts) if j not in set(d.part.values[idx])]
        if not others:
            continue
        q = w.metric._Parts([others]).curves[0]
        coords = q.pts[q.order]
        for i in idx:
            left_x, r, yl, yr, ya = inputs[i]
            a = cd.around(coords, left_x, yl, 1.0)
            b = cd.around(coords, r, yr, -1.0)
            conf = 0
            far = 0
            prev = 1e4
            for j in idx:
                if i == j:
                    continue
                v = inputs[j]
                dt = abs(yl - v[2])
                if abs(left_x - v[0]) + abs(r - v[1]) < 0.20 * (r - left_x):
                    prev = min(dt, prev)
                    if v[4] == ya:
                        conf += 1
                elif v[4] == ya:
                    far += 1
            q = coords[
                np.searchsorted(coords[:, 1], ya) : np.searchsorted(
                    coords[:, 1], ya + 1600
                )
            ]
            if len(q):
                extra = [
                    len(q),
                    q[-1, 1] - q[0, 1],
                    np.mean((q[:, 0] >= left_x - 20) & (q[:, 0] <= r + 20)),
                    min(yl - q[0, 1], q[-1, 1] - yr),
                ]
            else:
                extra = [0.0, 0.0, 0.0, -1.0e4]
            geom[i] = np.r_[a, b, conf, far, prev, extra]
    names = [
        side + name for side in ("L_", "R_") for name in cd.LIM
    ] + "same different closest length span inside depth".split()
    return pd.concat([d, pd.DataFrame(geom, columns=names)], axis=1)


def assess(key, c, d):
    true, zone = archive.load(JOB["a"].truth, key, True)
    p = w.metric._Parts(c)
    g = w.metric._Parts(true)
    options = {ya: z for ya, z in d.groupby("ya")}
    value = np.full((len(d), 6), np.nan)
    nwin = 0
    for ya, z in mu.zone_windows(zone):
        ref = [balance.prep(i) for _, i in mu.wcurves(g, z)]
        if not ref:
            continue
        nwin += 1
        q = options.get(ya)
        if q is None:
            continue
        pts = mu.wcurves(p, z)
        pos = {s: k for k, (s, _) in enumerate(pts)}
        f = balance.matrix([r for _, r in pts], ref)
        old = balance.total(f)
        den = 0.5 * (len(pts) + len(ref))
        for row in q.itertuples():
            s = row.slot
            if s not in pos:
                continue
            k = pos[s]
            arr = c[s][: row.part] + c[s][row.part + 1 :]
            x = w.metric._prepare(arr, z)
            if x is not None:
                before = f[k].copy()
                f[k] = balance.matrix([x], ref)[0]
                after = balance.total(f) / den
                f[k] = before
            else:
                after = balance.total(np.delete(f, k, axis=0)) / (den - 0.5)
            value[row.Index] = [
                old / den,
                after,
                after - old / den,
                den,
                f[k].max(),
                x is None,
            ]
    out = pd.DataFrame(value, columns="before after delta den fmax empty".split())
    out["nwin"] = nwin
    return out


def make(key):
    c = archive.load(JOB["a"].source, key)
    d = table(key, c)
    if len(d) and key in JOB["dev"]:
        d = pd.concat([d, assess(key, c, d)], axis=1)
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["source", "predictions", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--truth", type=Path)
    p.add_argument("--jobs", type=int, default=16)
    a = p.parse_args()
    t = time.monotonic()
    d = pd.read_parquet(a.predictions)
    dev = set(archive.development(a.source)) if a.truth else set()
    JOB.update(a=a, dev=dev, heat=dict(list(d.groupby("id"))))
    ids = archive.ids(a.source)
    balance.common(np.ones((2, 2)), np.ones((2, 2)))
    cd.around(np.ones((2, 2)), 1.0, 1.0, 1.0)
    with w.fork().Pool(a.jobs) as pool:
        pieces = pool.map(make, ids, chunksize=1)
    z = pd.concat([v for v in pieces if len(v)], ignore_index=True)
    z["event"] = np.arange(len(z))
    print(z.shape, z.id.nunique(), "wells", round(time.monotonic() - t, 1), "s")
    if a.truth:
        z["effect"] = z.delta * 1.0e6 / len(dev) / z.nwin
        z["plus"] = z.effect.clip(lower=0)
        print(
            z.groupby(pd.cut(z.near, [-1, 2, 5, 10, 25, 1e6]), observed=True)
            .agg(n=("id", "size"), gain=("effect", "sum"), help=("plus", "sum"))
            .round()
        )
    z.to_parquet(a.out, index=False)


if __name__ == "__main__":
    main()
