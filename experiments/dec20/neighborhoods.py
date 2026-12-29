"""Find changes in the number of visible trajectories through a printed track."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

import track_data
import wells as w
import wrap
import zonecut


def ranges(item):
    key, test = item
    z = zonecut.Zone(key, "v1", "test" if test else "b12")
    rows = track_data.clean_ranges(wrap.net_ranges(z))
    return [
        (key, i, left_x, r, a, b, pl, pr)
        for i, (left_x, r, a, b, pl, pr) in enumerate(rows)
    ]


def table(candidates, rect):
    k = ["id", "ya", "view", "slot"]
    c = candidates[k + ["mid", "sd", "rows", "start", "end"]].merge(rect, on="id")
    c["center"] = c.ya + (0.5 * c.start + 800.0 - 0.5 * c.end)
    c = c[
        (c.center > c.top)
        & (c.center < c.bot)
        & (c.mid >= c.xlow - 12)
        & (c.mid <= c.xhigh + 12)
    ].copy()
    room = np.minimum(c.mid - c.xlow, c.xhigh - c.mid) / c.sd.clip(lower=12)
    c["credibility"] = (
        room.clip(-0.5, 1.5) + np.sqrt(c.p0 * c.p1) - 0.0003 * (c.xhigh - c.xlow)
    )
    c = (
        c.sort_values("credibility", ascending=False)
        .drop_duplicates(k)
        .merge(candidates, how="left", validate="1:1")
    )
    c["span"] = np.minimum(c.bot - c.ya, 1600) - np.maximum(c.top - c.ya, 0)
    c["full"] = c.rows * 1600 > c.span * 0.80
    group = ["id", "region"]
    records = []
    for (key, i), a, b in rect.set_index(group)[["top", "bot"]].itertuples():
        for y in range(int(a // 1600) * 1600, int(b), 1600):
            span = min(b, y + 1600) - max(a, y)
            records.append((key, i, y, span))
    v = pd.DataFrame(records, columns=[*group, "ya", "height"])
    own = c[c.view == 0]
    pivot = (
        own.groupby([*group, "ya"])
        .agg(
            visible=("rows", "size"),
            whole=("full", "sum"),
            mass=("rows", "sum"),
            uncertain=("strength", "min"),
        )
        .reset_index()
    )
    v = v.merge(pivot, on=[*group, "ya"], how="left").fillna(0.0)
    result = []
    for _, g in v.groupby(group):
        keep = g.height > 1400
        n = g[keep]
        if len(n) < 2:
            continue
        q = {"total": len(n)}
        for feature in ("visible", "whole", "mass"):
            vec = n[feature]
            q[feature + "_common"] = vec.median()
            q[feature + "_mean"] = vec.mean()
            q[feature + "_std"] = vec.std()
            q[feature + "_hi"] = vec.max()
            q[feature + "_lo"] = vec.min()
            for delta, name in [
                (1, "before"),
                (-1, "after"),
                (2, "before2"),
                (-2, "after2"),
            ]:
                q[feature + "_" + name] = g[feature].shift(delta)
        result.append(pd.concat([g, pd.DataFrame(q, index=g.index)], axis=1))
    meta = pd.concat(result).drop(columns="height")
    d = c.merge(meta, on=[*group, "ya"])
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidates", type=Path)
    p.add_argument("save", type=Path)
    p.add_argument("--test", action="store_true")
    p.add_argument("--jobs", type=int, default=17)
    a = p.parse_args()
    t = time.monotonic()
    d = pd.read_parquet(a.candidates)
    keys = [(key, a.test) for key in d.id.unique()]
    with w.fork().Pool(a.jobs) as pool:
        vals = pool.map(ranges, keys, chunksize=2)
    rect = pd.DataFrame(
        [q for items in vals for q in items],
        columns="id region xlow xhigh top bot p0 p1".split(),
    )
    v = table(d, rect)
    v.to_parquet(a.save, index=False)
    print(len(v), v.id.nunique(), time.monotonic() - t)


if __name__ == "__main__":
    main()
