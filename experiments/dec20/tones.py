"""Score the ink-conditioned tracers only where the bundle identification agrees."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import bundle
import joint
import pen_apply
import sector_motion
import screen
import wells as w


def read(a, key, c):
    files = {
        name: p / (key + ".npz")
        for name, p in (("ink", a.inks), ("muted", a.muted))
        if (p / (key + ".npz")).exists()
    }
    if not files or key not in a.keys:
        return
    slots, ya, center, purity = pen_apply.get_meta(a.folder, key)
    if purity >= 0.91:
        return
    pts, lim, sid, grid = bundle.info(c)
    prev = pen_apply.raster_rows(grid, slots, ya)
    ok = ((slots >= 0).sum(1) >= 6)[:, None] & (slots >= 0)
    labs = np.column_stack(
        (np.broadcast_to((ya // w.W)[:, None], slots.shape)[ok], slots[ok])
    )
    tracks = {}
    summary = []
    for name, path in files.items():
        with np.load(path) as raw:
            count = int(raw["colors"]) if name == "ink" else 4
            mass = float(raw["mass"]) if name == "ink" else purity
            for tag in ("position", "trace"):
                v = raw[tag].astype(np.float32)
                v = np.concatenate((v, np.zeros_like(v[:, :1])), axis=1)
                x = v[..., 0] + center[:, None, :]
                i, j, fit = joint.align(prev, x, v[..., 1])
                est = v[i, j][ok]
                est[..., 0] += np.broadcast_to(
                    center[:, None, :], slots.shape + (800,)
                )[ok]
                tracks[(name, tag)] = est
                if tag == "position":
                    q = est[..., 1]
                    sharp = float(q.mean())
                    match = float(np.median(fit[ok]))
                    summary.append((name, count, mass, sharp, match))
    if len(labs) != len(np.unique(labs, axis=0)):
        raise ValueError("Duplicate ownership")
    return (pts, lim, sid, labs, prev[ok]), tracks, summary, purity


def apply(curves, item, name):
    if item is None:
        return curves, 0
    inputs, stats, summary, purity = item
    which, mode = name.split("_")
    if which in ("ink", "muted", "level"):
        model = "ink" if which == "level" else which
    else:
        threshold = {
            "all": 0.58,
            "clear": 0.73,
            "narrow": 0.81,
            "sure": 0.82,
            "bold": 0.64,
            "stable": 0.84,
        }[which]
        options = [
            (sharp + 0.32 * match, t)
            for t, n, m, sharp, match in summary
            if sharp >= threshold
            and match >= 0.49
            and (which != "sure" or n >= 7)
            and (which != "stable" or (match >= 0.73 and (t == "muted" or m > 0.72)))
        ]
        if not options:
            return curves, 0
        model = max(options)[1]
    tag = "trace" if which == "level" else "position"
    if (model, tag) not in stats:
        return curves, 0
    data = stats[(model, tag)]
    return sector_motion.apply(curves, (*inputs, data[None], purity), "all_" + mode)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    for col in ("folder", "inks", "muted"):
        p.add_argument(col, type=Path)
    p.add_argument("--test", action="store_true")
    p.set_defaults(
        variants=[
            f"{k}_{r}"
            for k in ("ink", "muted", "level", "all")
            for r in ("toward", "pickup", "curved")
        ]
    )
    a = p.parse_args()
    df = pd.read_csv(w.DATA / "dec17/family.csv", dtype={"id": str})
    a.keys = set(
        df[(df.tag == ("test" if a.test else "validation")) & (df.p7 + df.p8 > 0.5)].id
    )
    screen.execute(a, read, apply)
