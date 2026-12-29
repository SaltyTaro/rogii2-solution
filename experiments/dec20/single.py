"""Join fragments assigned to one likely pen at complementary depths.

Combinations are permitted only when the sections occupy separate rows.
Do not draw through an unobserved gap or across a page boundary.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import balance
import screen
import sector
import secwin

SETTINGS = ("one", "sure", "main", "bright", "minimal", "flex", "multiple", "check")


def roster(base, matching):
    keys = ["id", "ya", "region", "slot", "view"]
    x = base[base.view == 0].merge(matching, on=keys, validate="1:1")
    good = (
        (x.area2_valid == 1)
        & (x.current >= 2)
        & (x.current <= 6)
        & (x.rows < 0.935)
        & (x.rows > 0.054)
    )
    x = x[good & (x.visible_common < x.current)]
    z = x.merge(x, on=["id", "tile", "ya"], suffixes=["", "_b"])
    z = z[(z.slot < z.slot_b)].copy()
    z["cap"] = z.rows + z.rows_b
    z = z[
        (z.cap >= 0.72)
        & (z.cap < 1.11)
        & (z.amount < z.current - 0.64)
        & (z.vlower > 0.15)
    ]
    return {k: g for k, g in z.groupby("id")}


def signature(parts, ya):
    mask = np.zeros(1600, bool)
    for q in parts:
        y = q[:, 1] - ya
        mask[max(0, int(y.min())) : int(y.max() + 1)] = True
    return mask


def unite(p, q, ya, limit):
    a, b = signature(p, ya), signature(q, ya)
    if (a & b).sum() > limit or (a | b).sum() < 1150:
        return []
    paths = []
    # Resolve a few rows of overlap by splitting the difference.
    for u, v in [(q, p), (p, q)]:
        for z in u:
            start_y, r = z[:, 1].min(), z[:, 1].max()
            for t in v:
                j, k = t[:, 1].min(), t[:, 1].max()
                if max(start_y, j) > min(r, k):
                    continue
                if start_y < j and r < k:
                    r = 0.5 * (j + r) - 0.01
                elif j < start_y and k < r:
                    start_y = 0.5 * (k + start_y) + 0.01
                else:
                    return []
            if r < start_y:
                continue
            paths.extend(
                np.round(h, 2) for h in secwin.clip([z], start_y, r) if len(h) > 1
            )
    return sorted(paths, key=lambda u: u[0, 1])


def read(a, key, curves):
    d = a.roster.get(key)
    if d is None:
        return []
    out = []
    for row in d.itertuples():
        p, q = [balance.crop(curves[k], row.win) for k in (row.slot, row.slot_b)]
        if not p or not q:
            continue
        m, n = signature(p, row.ya), signature(q, row.ya)
        overlap = (m & n).sum()
        if overlap > 80 or (m | n).sum() < 1150:
            continue
        text = unite(p, q, row.ya, 80)
        if not text:
            continue
        same = row.current == row.visible_common + 1
        one = row.current == 2
        above = min(row.strength, row.strength_b)
        names = []
        if same and one:
            names.append("one")
        if same and one and row.vlower > 0.8:
            names.append("sure")
        if same and (row.vlower > 0.72 or one):
            names.append("main")
        if same and row.vlower > 0.90:
            names.append("bright")
        if same and overlap < 12 and (row.vlower > 0.64 or one):
            names.append("minimal")
        if same and (row.vlower > 0.42 or one):
            names.append("flex")
        if row.vlower > 0.8 and above < 0.87:
            names.append("multiple")
        if same and (row.vlower > 0.70 or one) and above < 0.82:
            names.append("check")
        s = row.vlower - abs(row.cap - 1.0) - 0.002 * overlap
        out.append((s, names, row.win, row.slot, row.slot_b, text))
    out.sort(key=lambda r: -r[0])
    return out


def apply(curves, options, name):
    remove = defaultdict(set)
    extra = defaultdict(list)
    done = set()
    for _, names, win, i, j, parts in options:
        if name not in names or win in done:
            continue
        remove[i].add(win)
        remove[j].add(win)
        extra[i].extend(parts)
        done.add(win)
    if not done:
        return curves, 0
    return sector.rebuild(curves, remove, extra, []), len(done)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("features", type=Path)
    p.add_argument("match", type=Path)
    p.set_defaults(variants=list(SETTINGS))
    a = p.parse_args()
    a.roster = roster(pd.read_parquet(a.features), pd.read_parquet(a.match))
    screen.execute(a, read, apply)
