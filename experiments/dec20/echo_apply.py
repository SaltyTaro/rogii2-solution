"""Separate newly identified sensor bundles from those previously refined."""

import argparse
from pathlib import Path

import numpy as np

import pen_apply
import screen
import sector_motion
import swing_apply


def read(a, key, curves):
    if not (a.pred / (key + ".npy")).exists():
        return
    if key in a.active:
        return "known", swing_apply.read(a, key, curves)
    with np.load(a.rows / (key + ".npz")) as t:
        # A complete bundle has seven or eight paths, narrow posterior
        # distributions and large spatial agreement with the prior.
        support = np.median(t["fit"])
        sharp = t["pred"][..., 1].astype(np.float32).mean()
        count = len(t["row"]) / len(np.unique(t["row"]))
        if support < 0.70 or sharp < 0.80 or count < 6.5:
            return
    return "new", sector_motion.infer(a, key, curves)


def apply(curves, item, name):
    if item is None:
        return curves, 0
    which, data = item
    known, new = name.split("_")
    if which == "known":
        return (
            (curves, 0) if known == "skip" else swing_apply.apply(curves, data, known)
        )
    return (
        (curves, 0)
        if new == "skip"
        else sector_motion.apply(curves, data, "all_" + new)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    for col in ("folder", "rows", "root", "pred"):
        p.add_argument(col, type=Path)
    p.add_argument("--models", type=Path, nargs="+", required=True)
    p.add_argument("--test", action="store_true")
    p.set_defaults(
        variants=[
            "skip_pickup",
            "skip_toward",
            "skip_curved",
            "trust_skip",
            "small_skip",
            "trust_pickup",
        ]
    )
    a = p.parse_args()
    a.active = pen_apply.select(a.folder, a.test, 0.91)
    screen.execute(a, read, apply)
