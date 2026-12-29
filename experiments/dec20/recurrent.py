"""Test a narrow gap in a pen already present across many full intervals.

Track support is the fraction of a well's other complete windows in which
an existing trace stays within eight pixels of the proposed centre for at
least 78 percent of the interval. The denominator includes the current
window so that short wells require stronger agreement.
"""

import argparse
from collections import defaultdict
from pathlib import Path

from numba import njit
import numpy as np
import pandas as pd

import screen
import track_data
import wells as w
import zonecut

M = 1600 // track_data.STEP
SETTINGS = {
    "narrow": (0.35, 4.0, 0.30),
    "half": (0.5, 4.0, 0.30),
    "broad": (0.33, 6.0, 0.30),
    "plain": (0.30, 4.0, 0.25),
    "tight": (0.40, 3.0, 0.30),
    "usually": (0.30, 4.0, 0.46),
    "sure": (0.5, 4.0, 0.50),
    "spare": (0.25, 4.0, 0.35),
}


@njit(cache=True)
def fraction(grid, xs, windows):
    n = grid.shape[1] // M
    counts = np.zeros(len(xs), np.int32)
    for j, x in enumerate(xs):
        for k in range(n):
            if k == windows[j]:
                continue
            for slot in range(grid.shape[0]):
                u = grid[slot, k * M : (k + 1) * M]
                good = 0
                for i in range(M):
                    if abs(u[i] - x) < 8.0:
                        good += 1
                    if i + 1 - good >= 0.22 * M:
                        break
                if good > 0.78 * M:
                    counts[j] += 1
                    break
    return counts, n


def options(frame):
    mask = (frame.xrange < 6) & (frame.q > 0.25) & (frame.close < 0.21)
    return {k: g.copy() for k, g in frame[mask].groupby("id", sort=False)}


def read(a, key, curves):
    if key not in a.proposals:
        return {}
    d = a.proposals[key].copy()
    zone = zonecut.Zone(key, "v1", "test" if a.test else "b12")
    grid = track_data.chart(curves, zone.H)
    d["n"], all_windows = fraction(grid, d.xmean.values, (d.ya // w.W).values)
    d["support"] = d.n / max(1, all_windows)
    d = d[(d.n >= 3) & (d.support > 0.25)].copy()
    if not len(d):
        return {}
    d["priority"] = d.support + d.q
    d = d.sort_values("priority", ascending=False, kind="stable")
    out = defaultdict(list)
    for name in a.variants:
        share, width, level = SETTINGS[name]
        sel = d[(d.support > share) & (d.xrange < width) & (d.q > level)]
        for row in sel.drop_duplicates("ya").itertuples():
            out[name].append([np.asarray(row.path).reshape(-1, 2)])
    return out


def apply(curves, inputs, name):
    extra = inputs.get(name, [])
    if not extra or len(curves) + len(extra) > w.metric.MAX_CURVES:
        return curves, 0
    return curves + extra, len(extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("proposals", type=Path)
    p.add_argument("--test", action="store_true")
    p.set_defaults(variants=list(SETTINGS))
    a = p.parse_args()
    cols = "id ya q xrange xmean close path".split()
    a.proposals = options(pd.read_parquet(a.proposals, columns=cols))
    fraction(np.zeros((1, 200), np.float32), np.zeros(1), np.zeros(1, np.int64))
    screen.execute(a, read, apply)
