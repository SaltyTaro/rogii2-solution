"""Estimate whether a proposed connection crosses another track or a blank area."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

import archive
import wells as w
import zonecut

JOB = {}


def one(key):
    a = JOB["a"]
    d = JOB["data"][key]
    z = zonecut.Zone(key, "v1", "test" if a.test else "b12")
    p = w.metric._Parts(archive.load(a.source, key))
    result = []
    for (slot, ya), df in d.groupby(["slot", "ya"]):
        q = p.curves[slot]
        j, k = np.searchsorted(q.ys, [ya, ya + w.W])
        path = q.pts[q.order[j:k]]
        center = float(np.median(path[:, 0]))
        for (left_x, r), g in df.groupby(["l", "r"]):
            x = np.linspace(left_x + 10, r - 10, 80)
            mean = g.y.mean()
            maps = z.section(mean)[3]
            meanwin = z.mean(ya, min(z.H, ya + w.W))
            base = z.at(maps[0], x)
            window = z.at(meanwin[0], x)
            qi = np.linspace(0, len(path) - 1, min(400, len(path))).astype(int)
            u = path[qi, 0]
            prior = z.at(maps[0], u)
            pr = z.at(meanwin[0], u)
            interior = (x > left_x + 50.0) & (x < r - 50.0)
            floor = np.min(base[interior]) if interior.any() else 0.0
            extra = (x > left_x + 63.0) & (x < r - 63.0)
            hidden = inside = ch = 0.0
            for m in (maps, meanwin):
                for side in (1, 2):
                    sep = z.at(m[side], x)
                    inside = max(inside, sep[extra].max(initial=0.0))
                    new = (
                        x > np.percentile(u, 99.0) + 6
                        if side == 1
                        else x < np.percentile(u, 1.0) - 6
                    )
                    gap = (x < r - 48.0) if side == 1 else (x > left_x + 48.0)
                    hidden = max(hidden, sep[new & gap].max(initial=0.0))
                    risk = (x > center + 35.0) if side == 1 else (x < center - 35.0)
                    ch = max(ch, sep[risk & gap].max(initial=0.0))
            stats = (
                base.mean(),
                base.min(),
                window.mean(),
                window.min(),
                floor,
                prior.mean(),
                pr.mean(),
                np.min(prior),
                float(z.at(maps[0], center)),
                z.curve(path[qi]),
                inside,
                hidden,
                ch,
            )
            for event in g.event:
                result.append((event, *stats))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("source", "table", "out"):
        p.add_argument(label, type=Path)
    p.add_argument("--test", action="store_true")
    p.add_argument("--jobs", type=int, default=20)
    a = p.parse_args()
    t = time.monotonic()
    df = pd.read_parquet(a.table)
    data = dict(list(df.groupby("id")))
    JOB.update(a=a, data=data)
    keys = sorted(data, key=lambda k: -len(data[k]))
    with w.fork().Pool(a.jobs) as pool:
        groups = pool.map(one, keys, chunksize=1)
    d = pd.DataFrame(
        [r for g in groups for r in g],
        columns="""
          event linep linemin windowp winmin floor pw pc pmin central coarse inside hidden risk""".split(),
    )
    if len(d) != len(df) or d.event.duplicated().any():
        raise ValueError("Mismatch")
    d.to_parquet(a.out, index=False)
    print(f"{len(d)} lines in {time.monotonic() - t:.1f}s")


if __name__ == "__main__":
    main()
