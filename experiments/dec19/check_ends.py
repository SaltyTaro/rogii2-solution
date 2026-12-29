"""Verify the two stages of continuation and optionally compare a replay."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import archive
import wells as w
import multiplicity as mu

JOB = {}


def arrays(folder, key):
    with np.load(folder / (key + ".npz")) as z:
        return z["p"], z["lengths"], z["slots"]


def windows(curves, zones):
    obj = w.metric._Parts(curves)
    return {
        (ya, slot) for ya, z in mu.zone_windows(zones) for slot, _ in mu.wcurves(obj, z)
    }


def one(key):
    a = JOB["args"]
    p, n, s = arrays(a.source, key)
    x, t, u = arrays(a.first, key)
    y, m, v = arrays(a.final, key)
    if not np.array_equal(u, s) or not np.array_equal(v, s) or not np.array_equal(m, t):
        raise ValueError(f"Part structure differs for {key}")
    if a.replay and not all(
        np.array_equal(q, r)
        for q, r in zip((y, m, v), arrays(a.replay, key), strict=True)
    ):
        raise ValueError(f"Replay differs for {key}")
    if not np.isfinite(y).all():
        raise ValueError(f"Nonfinite coordinate for {key}")
    first = n.cumsum() - n
    second = t.cumsum() - t
    i = np.column_stack((first, first + n - 1))
    j = np.column_stack((second, second + t - 1))
    changed = (x[j] != p[i]).any(axis=2)
    if not np.array_equal(changed.sum(axis=1), t - n):
        raise ValueError(f"Unexpected number of additions for {key}")
    present = np.ones(len(y), bool)
    present[j[changed]] = False
    if not np.array_equal(x[present], p) or not np.array_equal(y[present], p):
        raise ValueError(f"An original vertex moved in {key}")
    origin = p[i[changed]]
    prior = x[j[changed]]
    final = y[j[changed]]
    sign = np.where(np.nonzero(changed)[1], 1, -1)
    if np.any((final[:, 1] - origin[:, 1]) * sign < 0) or np.any(
        final[:, 1] // 1600 != origin[:, 1] // 1600
    ):
        raise ValueError(f"Depth reversal or change of depth window for {key}")
    before = np.linalg.norm(prior - origin, axis=1)
    after = np.linalg.norm(final - origin, axis=1)
    if np.any((before < 2.99) | (before > 16.01) | (after < before) | (after > 24.01)):
        raise ValueError(f"Length check failed in {key}")
    dot = np.sum((prior - origin) * (final - origin), axis=1) / (before * after)
    turn = np.rad2deg(np.arccos(np.clip(dot, -1.0, 1.0)))
    if turn.max(initial=0) > 16.1:
        raise ValueError(f"Change of direction exceeds tolerance in {key}")
    out = dict(
        id=key,
        extensions=len(prior),
        revised=int((after > before).sum()),
        longest=after.max(initial=0),
        turn=turn.max(initial=0),
    )
    if a.truth:
        _, zone = archive.load(a.truth, key, True)
        base, first, final = [
            windows(archive.load(path, key), zone)
            for path in (a.source, a.first, a.final)
        ]
        out.update(
            added=len(final - base),
            dropped=len(base - final),
            added_second=len(final - first),
            dropped_second=len(first - final),
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "first", "final", "save"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--jobs", type=int, default=16)
    a = parser.parse_args()
    JOB["args"] = a
    keys = archive.ids(a.source)
    if not keys or any(
        archive.ids(folder) != keys for folder in (a.first, a.final, a.replay) if folder
    ):
        raise ValueError("Inconsistent IDs")
    with w.fork().Pool(a.jobs) as pool:
        rows = pd.DataFrame(pool.map(one, keys, chunksize=1))
    rows.to_csv(a.save, index=False)
    print(
        f"{len(rows)} wells. Maximum length {rows.longest.max():.5f}, change of direction {rows.turn.max():.5f} degrees."
    )
    print(rows.drop(columns=["id", "longest", "turn"]).sum().to_dict())
