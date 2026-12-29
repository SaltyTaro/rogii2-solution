"""Merge two independent refinements on disjoint parts of the same curves.

Choose the refiner by the depth span in the unmodified parent. Check that
each branch leaves all pieces assigned to the other branch unchanged.
"""

import argparse
from pathlib import Path
import time

import numpy as np
import archive
import wells as w

JOB = {}


def select(key):
    a = JOB["args"]
    source, small, big = [
        archive.load(path, key) for path in (a.source, a.short, a.long)
    ]
    count = np.zeros(2, np.int64)
    result = []
    for curve, u, v in zip(source, small, big, strict=True):
        parts = []
        for p, s, t in zip(curve, u, v, strict=True):
            high = p[-1, 1] - p[0, 1] > 80.0
            keep, other = (t, s) if high else (s, t)
            if not np.array_equal(p, other):
                raise ValueError(f"{key} has overlapping refinements")
            # Earlier archives contain small local depth reversals. Preserve
            # any already present and reject the creation of new ones.
            if (np.diff(keep[:, 1]) < -1.0e-7).sum() > (
                np.diff(p[:, 1]) < -1.0e-7
            ).sum():
                raise ValueError(f"{key} has an additional depth reversal")
            count[int(high)] += int(not np.array_equal(p, keep))
            parts.append(keep)
        result.append(parts)
    archive.put(a.output, key, result)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["source", "short", "long", "output"]:
        parser.add_argument(k, type=Path)
    parser.add_argument("--jobs", type=int, default=15)
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    keys = archive.ids(a.source)
    if not keys or keys != archive.ids(a.short) or keys != archive.ids(a.long):
        raise ValueError("Inconsistent wells")
    JOB["args"] = a
    start = time.monotonic()
    with w.fork().Pool(a.jobs) as pool:
        count = np.sum(pool.map(select, keys, chunksize=1), axis=0)
    print(
        f"{len(keys)} wells, {count[0]:,} short and {count[1]:,} long pieces changed in {time.monotonic() - start:.1f}s"
    )
