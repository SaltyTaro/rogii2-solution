"""Use the count of visible pens on either side of a window for ambiguous traces."""

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd

import agreement
import archive
import balance
import screen
import sector
import wells as w

SETTINGS = (
    "local",
    "strong",
    "lenient",
    "general",
    "dark",
    "dark_extra",
    "local_dark",
    "track",
    "recover",
    "recover_local",
    "both",
    "steady",
)


def candidates(d):
    keys = ["id", "region", "ya"]
    x = d[
        (d.span > 1480)
        & (d.view == 0)
        & (d.visible >= 2)
        & (d.strength == d.uncertain)
        & (d.visible > d.visible_common)
    ].copy()
    adjacent = (x.visible > x.visible_before) & (x.visible > x.visible_after)
    x["local"] = adjacent & (x.strength < 0.7)
    x["strong"] = adjacent & (x.strength < 0.58)
    x["lenient"] = adjacent & (x.strength < 0.8)
    x["general"] = x.local | (x.strength < 0.5)
    low = (x.strength < 0.63) & (x.ink < 0.24)
    x["dark_extra"] = low
    x["local_dark"] = x.local | low
    x["track"] = x.local | low | (x.strength < 0.43)
    y = d[
        (d.span > 1480)
        & (d.view > 0)
        & (d.visible < d.visible_common)
        & (d.rows > 0.5)
        & (d.pure > 0.52)
        & (d.peer_best < 0.46)
        & (d.mean_cont > 0.92)
    ].copy()
    y = (
        y.sort_values("strength", ascending=False, kind="stable")
        .drop_duplicates(keys)
        .copy()
    )
    higher = (y.visible < y.visible_before) & (y.visible < y.visible_after)
    y["recover_local"] = higher & (y.strength > 0.28)
    y["recover"] = y.recover_local | (
        (y.strength > 0.355)
        & ((y.visible < y.visible_before) | (y.visible < y.visible_after))
    )
    t = d[
        (d.view == 0) & (d.zone_pieces >= 2) & (d.strength < 0.62) & (d.ink < 0.24)
    ].copy()
    t["dark"] = True
    p = pd.concat([x, y, t], ignore_index=True)
    p["both"] = p.local_dark.eq(True) | p.recover.eq(True)
    p["steady"] = p.local_dark.eq(True) | p.recover_local.eq(True)
    actions = {}
    for name in SETTINGS:
        sel = (
            p[p[name].eq(True)]
            .sort_values(["id", "ya", "strength"], kind="stable")
            .drop_duplicates(keys)
        )
        actions[name] = {
            k: list(g[["win", "view", "slot"]].itertuples(index=False, name=None))
            for k, g in sel.groupby("id")
        }
        print(name, len(sel), len(actions[name]))
    return actions


def read(a, key, curves):
    changes = {v: a.actions[v].get(key, []) for v in a.variants}
    sources = {
        u: archive.load(a.views / agreement.VIEWS[u - 1], key, allow_empty=True)
        for z in changes.values()
        for _, u, _ in z
        if u > 0
    }
    return changes, sources


def apply(curves, inputs, name):
    changes, sources = inputs
    remove = defaultdict(set)
    extra = []
    occupied = set()
    for win, u, s in changes[name]:
        if win in occupied:
            continue
        if u == 0:
            if s >= len(curves):
                raise ValueError("Slot mismatch")
            remove[s].add(win)
        else:
            parts = balance.crop(sources[u][s], win)
            if not parts:
                continue
            extra.append(parts)
        occupied.add(win)
    if not occupied:
        return curves, 0
    out = sector.rebuild(curves, remove, defaultdict(list), extra)
    if not out or len(out) > w.metric.MAX_CURVES:
        return curves, 0
    return out, len(occupied)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("views", type=Path)
    p.add_argument("features", type=Path)
    p.set_defaults(variants=list(SETTINGS))
    a = p.parse_args()
    a.actions = candidates(pd.read_parquet(a.features))
    screen.execute(a, read, apply)


if __name__ == "__main__":
    main()
