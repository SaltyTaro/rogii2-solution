"""Apply continuity estimates to short pieces with weak support.

A window has a single winner. The predicted margin of removing a single
candidate is not additive across a set of overlapping curves.
"""

import argparse
from pathlib import Path

import pandas as pd

import screen
import panel_apply
import wells as w

# Minimum confidence, maximum depth fraction, maximum cost against another
# full-scan decoder and whether to require overlap with another current piece.
CHOICES = {
    "brief": (0.60, 0.70, 1.05, False),
    "minor": (0.60, 0.50, 1.05, False),
    "low": (0.55, 0.70, 1.05, False),
    "high": (0.65, 0.70, 1.05, False),
    "near": (0.60, 0.70, 0.45, False),
    "guard": (0.60, 0.70, 0.25, False),
    "consensus": (0.60, 0.70, 0.15, True),
    "narrow": (0.62, 0.50, 0.22, False),
    "direct": (0.58, 0.70, 0.10, False),
    "other": (0.60, 0.70, 1.05, True),
    "wider": (0.60, 0.85, 0.45, False),
    "partial": (0.58, 0.75, 0.35, False),
    "check": (0.65, 1.05, 0.45, False),
    "broad": (0.60, 1.05, 1.05, False),
}


def priority(df):
    return 0.3 * df.linked + 0.4 * df.net + 0.3 * df.unlikely


def chosen(d, variant):
    conf, frac, cost, peer = CHOICES[variant]
    mask = (
        (d.priority > conf)
        & (d.fraction < frac)
        & (d.drop_cost < cost)
        & (d.window >= 2)
    )
    if peer:
        mask &= d.peers > 0.30
    return (
        d[mask]
        .sort_values(["priority", "slot"], ascending=[False, True])
        .drop_duplicates(["id", "ya"])
    )


def plan(table, variants):
    out = {}
    table = table.assign(priority=priority(table))
    for variant in variants:
        y = chosen(table, variant)
        for key, g in y.groupby("id"):
            out.setdefault(key, {})[variant] = list(zip(g.ya // w.W, g.slot))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("scores", type=Path)
    p.set_defaults(variants=list(CHOICES))
    a = p.parse_args()
    a.plan = plan(pd.read_parquet(a.scores), a.variants)
    screen.execute(a, panel_apply.read, panel_apply.apply)
