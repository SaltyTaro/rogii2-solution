"""Disconnect unsupported inferred jumps when both borders are uncertain."""

import argparse
from pathlib import Path
from collections import defaultdict

import pandas as pd

import screen

SETTINGS = {
    "guarded": 0.14,
    "strict": 0.23,
    "moderate": 0.30,
    "medium": 0.36,
    "roomy": 0.39,
    "any": 0.31,
    "intact": 0.35,
}


def read(a, key, curves):
    return a.options.get(key, {})


def apply(curves, opt, name):
    remove = opt.get(name)
    if not remove:
        return curves, 0
    result = list(curves)
    num = 0
    for i, ids in remove.items():
        parts = curves[i]
        rem = set(ids)
        if len(rem) >= len(parts):
            continue
        for k in rem:
            if len(parts[k]) > 7 or abs(parts[k][0, 0] - parts[k][-1, 0]) < 72.0:
                raise ValueError("Incorrect transition")
        result[i] = [p for j, p in enumerate(parts) if j not in rem]
        num += len(rem)
    return result, num


def options(d, names):
    v = d[(d.near < 6.0) & (d.length > 620) & (d.span > 170) & (d.inside > 0.90)]
    out = defaultdict(dict)
    for name in names:
        q = v[v.source_joint < SETTINGS[name]]
        if name != "any":
            q = q[q.npoint == 2]
        if name == "intact":
            q = q[(q.span >= 710) & (q.depth > 30.0) & (q.length > 6 * (q.r - q.l))]
        for key, z in q.groupby("id"):
            out[key][name] = {slot: list(g.part) for slot, g in z.groupby("slot")}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("events", type=Path)
    p.set_defaults(variants=list(SETTINGS))
    a = p.parse_args()
    table = pd.read_parquet(
        a.events,
        columns="id slot part near npoint length span inside source_joint depth l r".split(),
    )
    a.options = options(table, a.variants)
    screen.execute(a, read, apply)
