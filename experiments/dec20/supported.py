"""Test whether the extra Guard removal has backing at adjacent depths.

Use the same selected stroke as Guard. Protect crowded tracks when
the normal visible count already agrees with the decoder. A separate
control requires this support on every track, including sparse tracks.
"""

import argparse
from pathlib import Path

import pandas as pd

import consistency
import screen
import surplus


NAMES = ["dense", "plain", "sparse", "local"]


def records(scores, tag, panel):
    d = pd.read_parquet(scores)
    d = d[d.which == tag]
    idx = ["id", "view", "ya", "slot"]
    fields = pd.read_parquet(panel, columns=idx + ["mode", "current", "region"])
    v = d.merge(fields, on=idx, validate="1:1")
    if len(v) != len(d) or not len(v):
        raise ValueError("Missing count evidence")
    options = surplus.choices(v, ["guard"])["guard"]
    keys = ["id", "win", "view", "slot"]
    chosen = pd.DataFrame(
        [(k, *act) for k, rows in options.items() for act in rows], columns=keys
    )
    sel = chosen.merge(v, on=keys, validate="1:1")
    if len(sel) != len(chosen) or sel.duplicated(["id", "win"]).any():
        raise ValueError("Unexpected removal")
    return sel


def plan(sel):
    out = {}
    extra = sel.visible > sel.visible_common
    high = sel.current >= 6
    rare = sel["mode"].isin(["1", "P", "L"])
    for name, keep in (
        ("dense", ~high | extra),
        ("plain", ~(high & rare) | extra),
        ("sparse", ~high),
        ("local", extra),
    ):
        out[name] = {
            k: list(g[["win", "view", "slot"]].itertuples(index=False, name=None))
            for k, g in sel[keep].groupby("id")
        }
    return out


def read(a, key, curves):
    return ({name: a.actions[name].get(key, []) for name in a.variants}, {})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("records", type=Path)
    p.add_argument("--create", nargs=3, metavar=("SCORES", "TAG", "PANEL"))
    p.set_defaults(variants=NAMES)
    a = p.parse_args()
    if a.create:
        if a.records.exists():
            raise FileExistsError(a.records)
        d = records(*a.create)
        d.to_parquet(a.records, index=False)
    else:
        d = pd.read_parquet(a.records)
    a.actions = plan(d)
    screen.execute(a, read, consistency.apply)
