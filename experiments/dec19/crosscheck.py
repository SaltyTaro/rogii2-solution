"""Reconcile fragment proposals trained with two different decoders.

The first model sees the latest traces. The second adds predictions made
without an initial crop. The third specialises in partial traces from both.
All folds exclude the same well across decoders within a fitted model.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

import panel_apply
import screen
import select_piece
import wells as w

# Confidence for short fragments, agreement veto, confidence for long
# pieces, minimum fraction of common stroke and minimum foreground.
CONFIG = {
    "short": (0.55, 1.01, 1.0, 0.70, 0.80),
    "shorter": (0.60, 1.01, 1.0, 0.70, 0.80),
    "tight": (0.55, 0.45, 1.0, 0.70, 0.80),
    "veto": (0.55, 0.85, 1.0, 0.70, 0.80),
    "union": (0.55, 1.01, 0.60, 0.70, 0.80),
    "flex": (0.55, 1.01, 0.55, 0.70, 0.80),
    "safe": (0.55, 1.01, 0.65, 0.70, 0.80),
    "firm": (0.55, 0.85, 0.60, 0.70, 0.80),
    "close": (0.55, 0.45, 0.60, 0.70, 0.80),
    "mostly": (0.58, 0.85, 0.62, 0.70, 0.80),
    "shared": (0.55, 1.01, 0.60, 0.85, 0.85),
    "straight": (0.55, 1.01, 0.60, 0.60, 0.88),
    "long": (1.0, 1.01, 0.60, 0.70, 0.80),
}


def features(scores):
    first, second, third = (pd.read_parquet(f) for f in scores)
    for table in (second, third):
        if not first[["id", "ya", "slot"]].equals(table[["id", "ya", "slot"]]):
            raise ValueError("Inconsistent curve keys")
    first["whole"] = select_piece.priority(second)
    first["piece"] = np.median(
        [select_piece.priority(d) for d in (first, second, third)], axis=0
    )
    return first


def select(data, variant):
    threshold, veto, higher, overlap, fg = CONFIG[variant]
    short = (data.fraction < 0.70) & (data.piece > threshold) & (data.drop_cost < veto)
    long = (
        (data.fraction >= 0.70)
        & (data.whole > higher)
        & (data.peers > overlap)
        & (data.all_fg > fg)
    )
    # Four windows give enough context for the comparison. Keep a second
    # piece in the window, with a coverage check in panel_apply.
    part = data[(short | long) & (data.height >= 6400) & (data.window >= 2)].copy()
    part["priority"] = np.where(part.fraction < 0.70, part.piece, part.whole)
    return part.sort_values(
        ["priority", "slot"], ascending=[False, True]
    ).drop_duplicates(["id", "ya"])


def plan(table, variants):
    out = {}
    for label in variants:
        y = select(table, label)
        for key, g in y.groupby("id"):
            out.setdefault(key, {})[label] = list(zip(g.ya // w.W, g.slot))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("scores", type=Path, nargs=3)
    p.set_defaults(variants=list(CONFIG))
    a = p.parse_args()
    a.plan = plan(features(a.scores), a.variants)
    screen.execute(a, panel_apply.read, panel_apply.apply)
