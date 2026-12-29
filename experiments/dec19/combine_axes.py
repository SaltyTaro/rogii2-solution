"""Merge lateral and depth corrections measured against the same parent."""

import argparse
from pathlib import Path
import time

import numpy as np

import archive
import wells as w

JOB = {}


def combine(p, lengths, x, y):
    if not (np.array_equal(x[:, 1], p[:, 1]) and np.array_equal(y[:, 0], p[:, 0])):
        raise ValueError("A correction changed the other coordinate")
    out = np.column_stack((x[:, 0], y[:, 1]))
    if not np.isfinite(out).all() or np.any(out[:, 1] // 1600 != p[:, 1] // 1600):
        raise ValueError("Invalid coordinate or change of depth window")
    ends = np.cumsum(lengths)
    if len(p) != ends[-1] or np.any(lengths <= 0):
        raise ValueError("Invalid lengths")
    before = np.diff(p, axis=0)
    after = np.diff(out, axis=0)
    # A contraction can make neighbouring vertices horizontal. Never
    # collapse or invert such a segment as a side effect of the x edit.
    invalid = (after[:, 1] < 0) & (before[:, 1] >= 0)
    invalid |= (after[:, 1] == 0) & (
        ((after[:, 0] == 0) & np.any(before != 0, axis=1))
        | (after[:, 0] * before[:, 0] < 0)
    )
    invalid[ends[:-1] - 1] = False
    bad = np.unique(np.searchsorted(ends, np.flatnonzero(invalid), side="right"))
    for i in bad:
        first = ends[i] - lengths[i]
        out[first : ends[i]] = p[first : ends[i]]
    changed = out != p
    return out, np.array([*changed.sum(axis=0), np.sum(changed.all(axis=1)), len(bad)])


def one(key):
    a = JOB["args"]
    name = key + ".npz"
    with np.load(a.source / name) as z:
        p, n, s = z["p"], z["lengths"], z["slots"]
    inputs = []
    for d in (a.lateral, a.depth):
        with np.load(d / name) as z:
            if not np.array_equal(z["lengths"], n) or not np.array_equal(z["slots"], s):
                raise ValueError(f"{key} has a different part layout")
            inputs.append(z["p"])
    out, counts = combine(p, n, *inputs)
    np.savez(a.output / name, p=out, lengths=n, slots=s)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "lateral", "depth", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--jobs", type=int, default=15)
    a = parser.parse_args()
    keys = archive.ids(a.source)
    if not keys or keys != archive.ids(a.lateral) or keys != archive.ids(a.depth):
        raise ValueError("Inconsistent wells")
    a.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    JOB["args"] = a
    with w.fork().Pool(a.jobs) as pool:
        x, y, both, fallback = np.sum(pool.map(one, keys, chunksize=1), axis=0)
    print(
        f"{len(keys)} wells, edits to {x:,} lateral positions, {y:,} depths, "
        f"{both:,} on both axes. Preserved {fallback:,} conflicting parts. "
        f"Elapsed {time.monotonic() - start:.1f}s"
    )
