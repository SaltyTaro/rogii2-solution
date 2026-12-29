"""Keep one removal when an independent image count strongly disagrees.

Score on the full curves after removal using the same application as
Track. Do not use a truncated count distribution to reject many pens.
"""

import argparse
from pathlib import Path

import pandas as pd

import consistency
import screen

SETTINGS = {
    "count": (0.92, 0.25, 1.0),
    "select": (0.92, 0.32, 1.0),
    "strong": (0.95, 0.32, 1.0),
    "higher": (0.97, 0.32, 1.0),
    "guard": (0.92, 0.25, 0.82),
    "safe": (0.95, 0.25, 0.82),
    "strict": (0.985, 0.30, 0.87),
    "likely": (0.92, 0.4, 1.0),
    "agree": (0.92, 0.32, 0.87),
}


def choices(d, names):
    base = d[
        (d.view == 0)
        & (d.area2_valid > 0)
        & (d.visible >= 2)
        & (d.current.between(2, 9))
    ].copy()
    base = base.sort_values("value", ascending=False, kind="stable").drop_duplicates(
        ["id", "ya", "region"]
    )
    out = {}
    for name in names:
        count, cut, max_support = SETTINGS[name]
        p = base[
            (base.vlower > count) & (base.value > cut) & (base.strength < max_support)
        ]
        p = p.drop_duplicates(["id", "ya"])
        out[name] = {
            k: list(v[["win", "view", "slot"]].itertuples(index=False, name=None))
            for k, v in p.groupby("id")
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("scores", type=Path)
    p.add_argument("tag")
    p.add_argument("panel", type=Path)
    p.set_defaults(variants=list(SETTINGS))
    a = p.parse_args()
    s = pd.read_parquet(a.scores)
    keys = ["id", "view", "ya", "slot"]
    panel = pd.read_parquet(a.panel, columns=keys + ["current", "region"])
    merged = s[s.which == a.tag].merge(panel, on=keys, validate="1:1")
    if len(merged) != (s.which == a.tag).sum() or not len(merged):
        raise ValueError("Traces and counts disagree")
    a.actions = choices(merged, a.variants)
    screen.execute(a, consistency.read, consistency.apply)
