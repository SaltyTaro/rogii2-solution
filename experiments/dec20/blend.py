"""Combine the corrections for turns and free ends from their common parent."""

import argparse
from pathlib import Path

import numpy as np

import bundle
import check_ends
import screen
import wells as w


def read(a, key, curves):
    p, n, s = w.metric._flat(curves)
    v, t, u = check_ends.arrays(a.shape, key)
    z, m, r = check_ends.arrays(a.grow, key)
    if not (np.array_equal(s, u) and np.array_equal(s, r) and np.array_equal(n, t)):
        raise ValueError(key)
    if not np.array_equal(v[:, 1], p[:, 1]) or np.max(np.abs(v - p)) > 2.57:
        raise ValueError("Unexpected displacement")
    start = n.cumsum() - n
    first = m.cumsum() - m
    i = np.column_stack((start, start + n - 1))
    j = np.column_stack((first, first + m - 1))
    changed = (p[i] != z[j]).any(axis=2)
    if not np.array_equal(n + changed.sum(1), m):
        raise ValueError(key)
    keep = np.ones(len(z), bool)
    keep[j[changed]] = False
    if not np.array_equal(z[keep], p):
        raise ValueError("Change to an existing vertex")
    sign = np.where(np.nonzero(changed)[1], 1, -1)
    motion = z[j[changed]] - p[i[changed]]
    lengths = np.hypot(*motion.T)
    if np.any((lengths < 2.99) | (lengths > 16.01)) or np.any(motion[:, 1] * sign < 0):
        raise ValueError("Invalid continuation")
    if np.any(z[j[changed], 1] // 1600 != p[i[changed], 1] // 1600):
        raise ValueError("Crossed a scoring window")
    # Leave the existing shape of a part intact if its altered endpoint
    # conflicts with an extension. The free end takes priority in this case.
    conflict = changed & (v[i] != p[i]).any(axis=2)
    for k in np.flatnonzero(conflict.any(axis=1)):
        a, b = start[k], start[k] + n[k]
        v[a:b] = p[a:b]
    z[keep] = v
    return z, m, s, int(changed.sum() + (p[:, 0] != v[:, 0]).sum())


def apply(curves, inputs, name):
    z, m, s, edits = inputs
    return bundle.split(z, np.r_[0, m.cumsum()], s, len(curves)), edits


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("shape", type=Path)
    p.add_argument("grow", type=Path)
    p.set_defaults(variants=["combined"])
    screen.execute(p.parse_args(), read, apply)
