"""Check track-count discrepancies where only part of the interval is printed."""

import argparse
from pathlib import Path

import pandas as pd

import consistency
import screen

SETTINGS = {
    "low": 0.40,
    "faint": 0.46,
    "balanced": 0.5,
    "mid": 0.55,
    "broad": 0.6,
    "high": 0.67,
}


def candidates(d):
    d = d[
        (d.view == 0)
        & (d.span <= 1480)
        & (d.visible > d.visible_common)
        & (d.visible >= 2)
        & (d.uncertain == d.strength)
    ].copy()
    d = d.sort_values("strength", kind="stable").drop_duplicates(["id", "ya"])
    actions = {}
    for name, cutoff in SETTINGS.items():
        use = d[d.strength < cutoff]
        actions[name] = {
            key: list(group[["win", "view", "slot"]].itertuples(index=False, name=None))
            for key, group in use.groupby("id")
        }
    return actions


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("features", type=Path)
    p.set_defaults(variants=list(SETTINGS))
    a = p.parse_args()
    a.actions = candidates(pd.read_parquet(a.features))
    screen.execute(a, consistency.read, consistency.apply)
