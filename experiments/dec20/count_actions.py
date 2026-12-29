"""Correct the weakest stroke where the print indicates a smaller number of pens."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import screen
import sector
import single


SINGLES = ("solo", "local", "consensus", "safe", "robust", "strict", "mono", "wide")
SETTINGS = (
    "flex",
    "unique",
    "general",
    "medium",
    "intact",
    "soft",
    "clean",
    "very",
    "stable",
    "roomy",
    "narrow",
    *SINGLES,
)


def options(d):
    base = d[
        (d.view == 0)
        & (d.area2_valid > 0)
        & (d.visible >= 2)
        & (d.current >= 2)
        & (d.current <= 9)
        & (d.strength == d.uncertain)
    ].copy()
    values = base[[f"v{i}" for i in range(10)]].to_numpy()
    one = values[np.arange(len(values)), (base.current - 1).astype(int)]
    extra = base.visible > base.visible_common
    faint = base.strength < 0.80
    lower = base.vlower > 0.9
    exact = one > 0.80
    solid = extra & faint
    stable = (base.strength < 0.73) & exact
    high = (solid & (base.vlower > 0.92)) | ((base.strength < 0.70) & (one > 0.84))
    conservative = (base.family == 2) | (one > 0.70)
    output = defaultdict(list)
    for name in SETTINGS:
        if name == "flex":
            continue
        keep = {
            "unique": solid & exact,
            "general": solid & lower,
            "medium": (solid & lower) | stable,
            "intact": (solid & exact) | stable,
            "soft": (solid & (base.vlower > 0.85)) | stable,
            "clean": (solid & (base.vlower > 0.92))
            | ((base.strength < 0.70) & (one > 0.84)),
            "very": (solid & (one > 0.9)),
            "stable": faint & exact,
            "roomy": (extra & (base.strength < 0.825) & (base.vlower > 0.90)) | stable,
            "narrow": ((base.strength < 0.76) & extra & lower) | stable,
            "solo": high,
            "local": extra & high,
            "consensus": high & conservative,
            "safe": (solid & exact) | ((base.strength < 0.70) & (one > 0.84)),
            "robust": (solid & lower) | stable,
            "strict": solid & exact,
            "mono": high & (base.family == 2),
            "wide": faint & exact,
        }[name]
        q = base[keep].copy()
        q["rank"] = q.vlower - q.strength + 0.15 * (q.visible > q.visible_common)
        q = q.sort_values("rank", ascending=False, kind="stable").drop_duplicates(
            ["id", "ya"]
        )
        for r in q.itertuples():
            output[r.id].append((name, r.win, r.slot))
    return output


def read(a, key, curves):
    return single.read(a, key, curves), a.actions.get(key, [])


def apply(curves, inputs, name):
    joins, removals = inputs
    remove = defaultdict(set)
    extra = defaultdict(list)
    done = set()
    for _, variants, win, i, j, parts in () if name in SINGLES else joins:
        if "flex" not in variants or win in done:
            continue
        remove[i].add(win)
        remove[j].add(win)
        extra[i].extend(parts)
        done.add(win)
    for variant, win, i in removals:
        if name == variant and win not in done:
            remove[i].add(win)
            done.add(win)
    if not done:
        return curves, 0
    return sector.rebuild(curves, remove, extra, []), len(done)


def setup(a):
    x = pd.read_parquet(a.features)
    y = pd.read_parquet(a.match)
    a.roster = single.roster(x, y)
    d = x.merge(y, on="id ya region slot view".split(), validate="1:1")
    a.actions = options(d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("features", type=Path)
    p.add_argument("match", type=Path)
    p.set_defaults(variants=list(SETTINGS))
    a = p.parse_args()
    setup(a)
    screen.execute(a, read, apply)
