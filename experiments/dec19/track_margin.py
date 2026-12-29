"""Locate a bend relative to the near side of the next possible track.

The edge maps are outputs of the existing image model. The same procedure
uses full-page estimates for development, reserve and test wells.
"""

import numpy as np
import zonecut


def proximity(key, test, p, table):
    if not len(table):
        return np.zeros(0)
    z = zonecut.Zone(key, "v1", "test" if test else "b12")
    x, y = p[table[:, 1]].T
    side = table[:, 3]
    idx = np.searchsorted(z.sec[1:-1], y, side="right")
    result = np.full(len(table), np.inf)
    for j in np.unique(idx):
        mask = idx == j
        _, _, _, maps, _ = z.section(y[mask][0])
        for s, heat in zip((1, -1), maps[1:]):
            parts = np.flatnonzero(mask & (side == s))
            if not len(parts):
                continue
            for xx, _, _ in z.edges(heat, thr=0.04):
                result[parts] = np.minimum(result[parts], np.abs(x[parts] - xx))
    return result


def past_edge(key, test, p, table):
    """Signed distance past the closest edge of the neighbouring track.

    The columns describe a stroke moving left or right, respectively.
    Only use the edges inferred from the complete scan.
    """
    out = np.full((len(table), 2), -np.inf)
    if not len(table):
        return out
    z = zonecut.Zone(key, "v1", "test" if test else "b12")
    x, y = p[table[:, 1]].T
    group = np.searchsorted(z.sec[1:-1], y, side="right")
    for sec in np.unique(group):
        rows = np.flatnonzero(group == sec)
        maps = z.section(y[rows[0]])[3]
        for col, side in enumerate((-1, 1)):
            for edge, _, _ in z.edges(maps[2 - col], thr=0.04):
                delta = side * (x[rows] - edge)
                update = np.abs(delta) < np.abs(out[rows, col])
                out[rows[update], col] = delta[update]
    return out
