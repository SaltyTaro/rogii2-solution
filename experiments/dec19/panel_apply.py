"""Trim an unsupported extra curve only where there is a stronger trace."""

import argparse
from pathlib import Path
import pandas as pd
import screen
import sector
import wells as w

# Minimum expected loss of match support, maximum mask support, maximum
# foreground coverage, minimum excess count, minimum depth coverage.
CONFIG = {
    "plain": (0.50, 1.01, 1.01, 0.35, 0.40),
    "joint": (0.45, 0.70, 0.90, 0.35, 0.40),
    "firm": (0.52, 0.70, 0.90, 0.35, 0.40),
    "echo": (0.45, 0.60, 0.95, 0.35, 0.40),
    "broad": (0.45, 1.01, 0.95, 0.35, 0.40),
    "strong": (0.58, 0.75, 0.95, 0.45, 0.52),
    "wide": (0.40, 0.70, 0.90, 0.35, 0.40),
    "prob": (0.55, 1.01, 1.01, 0.15, 0.40),
    "hard": (0.50, 0.55, 0.88, 0.50, 0.55),
}


def selected(d, variant):
    threshold, mask, fg, more, duration = CONFIG[variant]
    ok = (
        (d.duration >= duration)
        & (d.n <= 6)
        & (d.num >= 2)
        & (d.outside < 0.25)
        & (d.risk >= threshold)
        & (d.sup < mask)
        & (d.field < fg)
        & (d.excess > more)
    )
    # Resolve proposals which share a track, or are alternate scale estimates
    # for the same section of a curve.
    return (
        d[ok]
        .sort_values("risk", ascending=False)
        .drop_duplicates(["id", "i"])
        .drop_duplicates(["id", "slot", "ya"])
    )


def plan(scores, variants):
    output = {}
    for variant in variants:
        chosen = selected(scores, variant)
        for key, z in chosen.groupby("id"):
            output.setdefault(key, {})[variant] = list(zip(z.ya // w.W, z.slot))
    return output


def read(a, key, curves):
    return a.plan.get(key, {})


def apply(curves, inputs, variant):
    changes = inputs.get(variant, [])
    if not changes:
        return curves, 0
    remove = [set() for _ in curves]
    for k, slot in changes:
        if not 0 <= slot < len(curves):
            raise ValueError("Curve not found")
        remove[slot].add(k)
    # Preserve an alternative which reaches every affected window.
    for k, _ in changes:
        found = False
        for i, line in enumerate(curves):
            if k in remove[i]:
                continue
            if any(
                max(0, min(p[-1, 1], (k + 1) * w.W) - max(p[0, 1], k * w.W)) >= 80
                for p in line
            ):
                found = True
                break
        if not found:
            for s in remove:
                s.discard(k)
    out = sector.rebuild(curves, remove, [[] for _ in curves], [])
    if not out:
        return curves, 0
    return out, sum(map(len, remove))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("scores", type=Path)
    p.set_defaults(variants=list(CONFIG))
    a = p.parse_args()
    a.plan = plan(pd.read_parquet(a.scores), a.variants)
    screen.execute(a, read, apply)
