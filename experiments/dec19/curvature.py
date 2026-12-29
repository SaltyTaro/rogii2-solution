"""Compose two predictions registered to the same starting curve."""

import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import arc_apply
import arms_apply
import bundle
import screen


def read(a, key, curves):
    arms = arms_apply.read(SimpleNamespace(folder=a.arms, probs=a.u), key, curves)
    arc = arc_apply.read(SimpleNamespace(folder=a.arc, models=[a.v]), key, curves)
    if not np.array_equal(arms[0], arc[0]):
        raise ValueError(f"Inconsistent geometry in {key}")
    return arms, arc


def apply(curves, inputs, variant):
    arms, arc = inputs
    u, v = variant.split("+")
    p, lim, s, ix, sign, ends, pred = arms
    amount = arms_apply.proposal(pred, ends, u)
    pts, n = arms_apply.adjust(p, lim, ix, sign, amount)
    # Keep the interpolation weights of the original segments. An added
    # control point follows the displacement of the segment containing it.
    changed = bundle.split(pts, lim, s, len(curves))
    result, m = arc_apply.apply(changed, (pts, *arc[1:]), v)
    return result, n + m


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    for k in ("arms", "u", "arc", "v"):
        p.add_argument(k, type=Path)
    p.set_defaults(
        variants=[
            "partial+extra",
            "cautious+extra",
            "partial+support",
            "confident+extra",
            "partial+direct",
        ]
    )
    screen.execute(p.parse_args(), read, apply)
