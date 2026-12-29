"""Learn where three passes through a sloping stroke represent one centerline."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

import archive
import centerline
import chords as ch
import screen
import wells as w

SETTINGS = {
    "uncertain": (1.0, 0.0, -0.10, 7.0, 2000.0),
    "even": (1.0, 0.05, -0.04, 7.0, 2000.0),
    "limited": (1.0, 0.02, -0.05, 4.0, 210.0),
    "partial": (1.0, 0.02, -0.05, 6.0, 108.0),
    "strict": (1.2, 0.10, 0.0, 5.0, 210.0),
    "sure": (1.3, 0.18, 0.025, 7.0, 3000.0),
    "strong": (1.55, 0.24, 0.055, 7.0, 3000.0),
    "faint": (1.15, 0.045, 0.005, 4.0, 3000.0),
    "direct": (1.0, 0.02, -0.05, 7.0, 38.0),
    "safe": (1.2, 0.025, 0.025, 7.0, 110.0),
    "smooth": (0.82, 0.0, -0.12, 4.0, 200.0),
}


def points(curves):
    p, lim, s, tab, g = centerline.read(None, None, curves)
    # The archived chord label routine uses a fixed array for subpixel
    # coverage intervals, so the new segment must occupy fewer than 127 bins.
    good = (g[:, 4] < 122.0) & (g[:, 1] >= 4.0) & (g[:, 4] > 1.0)
    return p, lim, s, tab[good], g[good]


def options(curves):
    p, lim, s, tab, g = points(curves)
    arc = np.hypot(*np.diff(p, axis=0).T)
    arc[lim[1:-1] - 1] = 0.0
    dist = np.r_[0.0, np.cumsum(arc)]
    table = np.column_stack(
        [tab[:, [0, 1, 3, 2]], (p[tab[:, 0], 1] // 1600).astype(np.int32)]
    )
    return p, lim, s, dist, table


def build(a):
    t = time.monotonic()
    a.count = False
    ch.options = options
    a.dest.mkdir(parents=True, exist_ok=True)
    ch.st.init("train" if a.truth else "test")
    keys = archive.ids(a.source)
    i, n = a.shard
    keys = keys[i::n]
    keys.sort(key=lambda k: -(a.source / (k + ".npz")).stat().st_size)
    ch.JOB.update(a=a, train=set())
    if a.truth:
        train = set(archive.development(a.source))
        d = pd.read_parquet(a.pairs / "pred.parquet")
        pairs = {
            k: dict(zip(zip(g.ya, g.pi), g.gi))
            for k, g in d.groupby("id")
            if k in train
        }
        ch.JOB.update(train=train, pairs=pairs)
        ch.evaluate(next(k for k in keys[len(keys) // 3 :] if k in train))
    with w.fork().Pool(a.jobs) as pool:
        print(
            len(keys),
            np.sum(pool.map(ch.evaluate, keys, chunksize=1), axis=0),
            round(time.monotonic() - t, 1),
            "s",
        )


def read(a, key, c):
    points_in = points(c)
    z = np.load(a.scores / (key + ".npy"))
    if len(z) != len(points_in[3]) or not np.isfinite(z).all():
        raise ValueError("Wrong probabilities")
    return (*points_in, z)


def apply(curves, data, name):
    risk, thresh, pmin, span, height = SETTINGS[name]
    p, lim, s, tab, g, z = data
    value = 24.0 * z[:, 0] - risk * 32.0 * z[:, 1]
    ok = (
        (value > thresh)
        & (z[:, 2] - z[:, 3] >= pmin)
        & (g[:, 0] <= span)
        & (g[:, 3] <= height)
    )
    return centerline.change(curves, data, np.where(ok, value, 0.0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("--dest", type=Path)
    p.add_argument("--pairs", type=Path)
    p.add_argument("--scores", type=Path)
    p.add_argument("--shard", nargs=2, type=int, default=(0, 1))
    p.set_defaults(variants=list(SETTINGS))
    a = p.parse_args()
    if a.dest:
        build(a)
    else:
        screen.execute(a, read, apply)
