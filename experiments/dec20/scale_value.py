"""Measure whether a proposed connector improves the official assignment."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import archive
import balance
import multiplicity as mu
import wells as w


JOB = {}


def line(left_x, r, yl, yr):
    return np.round(
        np.array([[left_x + 1.5, yl], [r - 1.5, yr]])[:: 1 if yl <= yr else -1], 2
    )


def measure(key):
    a = JOB["a"]
    c = archive.load(a.source, key)
    truth, zones = archive.load(a.truth, key, True)
    p = w.metric._Parts(c)
    g = w.metric._Parts(truth)
    events = {ya: q for ya, q in JOB["data"][key].groupby("ya")}
    out = []
    nw = 0
    for ya, z in mu.zone_windows(zones):
        ref = mu.wcurves(g, z)
        if not len(ref):
            continue
        nw += 1
        if ya not in events:
            continue
        gt = [balance.prep(q) for _, q in ref]
        pts = mu.wcurves(p, z)
        num = len(pts)
        f = balance.matrix([r for _, r in pts], gt)
        match = dict(zip(*linear_sum_assignment(-f)))
        base = balance.total(f)
        den = 0.5 * (len(gt) + num)
        before = base / den
        pos = {k: j for j, (k, v) in enumerate(pts)}
        old = {k: balance.prep(v)[0] for k, v in pts}
        for row in events[ya].itertuples():
            arr = line(row.l, row.r, row.yl, row.yr)
            extra = w.metric._prepare([arr], z)
            if extra is None:
                continue
            slot = row.slot
            idx = pos.get(slot)
            if idx is None:
                scores = balance.matrix([extra], gt)
                after = balance.total(np.vstack([f, scores]))
                change = after / (den + 0.5) - before
                pair = -2
                origin = 0.0
            else:
                x, y, u, v = extra.bbox
                hit = [
                    i
                    for i, (_, (left_x, t, r, b)) in enumerate(gt)
                    if x <= r + 4.001
                    and y <= b + 4.001
                    and left_x <= u + 4.001
                    and t <= v + 4.001
                ]
                q = old[slot]
                q1 = np.vstack([q, extra.pts])
                q1 = q1[q1[:, 1].argsort(kind="stable")]
                rank = f.copy()
                c0 = f[idx]
                # A curve already matched to a distant pen can lose
                # precision. Include every previously eligible pair.
                for j in set(hit) | set(np.flatnonzero(c0)):
                    val = balance.common(q1, gt[j][0])
                    rank[idx, j] = val if val >= 0.5 else 0.0
                after = balance.total(rank)
                change = (after - base) / den
                origin = c0[match[idx]] if idx in match else 0.0
                pair = int(origin >= 0.5)
            out.append(
                (key, row.event, before, origin, pair, change, den, len(extra.pts))
            )
    return [(*v, nw) for v in out]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "truth", "events", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--jobs", type=int, default=26)
    a = p.parse_args()
    dev = set(archive.development(a.source))
    t = time.monotonic()
    d = pd.read_parquet(a.events)
    groups = dict(list(d[d.id.isin(dev)].groupby("id")))
    JOB.update(a=a, data=groups)
    keys = sorted(groups, key=lambda k: -len(groups[k]))
    balance.common(np.ones((2, 2)), np.ones((2, 2)))
    with w.fork().Pool(a.jobs) as pool:
        records = pool.map(measure, keys, chunksize=1)
    lab = pd.DataFrame(
        [x for rows in records for x in rows],
        columns="id event before original pair delta den npix nwin".split(),
    )
    lab.to_parquet(a.out, index=False)
    print(len(lab), "visible after clipping", round(time.monotonic() - t, 1), "s")
    z = d.merge(lab, on=["id", "event"], validate="1:1")
    z["gain"] = 1.0e6 * z.delta / z.nwin / 313
    z["help"] = z.gain.clip(lower=0)
    z["harm"] = z.gain.clip(upper=0)
    z["page"] = (z.jl == 2) | (z.jr == 2)
    print(
        z.groupby(
            ["pair", "page", pd.cut(z.joint, [0, 0.2, 0.4, 0.6, 0.75, 0.85, 1])],
            observed=True,
        )
        .agg({"id": "size", "help": "sum", "harm": "sum"})
        .round()
    )


if __name__ == "__main__":
    main()
