"""Unpack the starting curves once on a private tmpfs for repeated scoring."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import bundle
import wells as w


def put(folder, key, curves, **extra):
    p, lengths, slots = w.metric._flat(curves)
    np.savez(folder / (key + ".npz"), p=p, lengths=lengths, slots=slots, **extra)


def load(folder, key, labels=False, allow_empty=False):
    with np.load(folder / (key + ".npz")) as d:
        p, n, s = d["p"], d["lengths"], d["slots"]
        if allow_empty and not len(s) and not labels:
            return []
        curves = bundle.split(p, np.r_[0, np.cumsum(n)], s, int(max(s)) + 1)
        if labels:
            return curves, d["zone"]
        return curves


def ids(folder):
    return sorted(f.stem for f in folder.glob("*.npz"))


def development(folder):
    index = pd.Index(ids(folder))
    parts = w.roster(index)
    return list(index[~parts.reserved])


def unpack(row):
    key, cell, folder, zone = row
    if zone is not None:
        curves = w.metric._parse_curves(cell, ValueError, key)
        put(folder, key, curves, zone=np.asarray(json.loads(zone), float))
    else:
        curves = w.parse(cell)
        put(folder, key, curves)
    return key, sum(len(p) for c in curves for p in c)


def extract(folder, stream, expected, jobs):
    t = time.monotonic()
    folder.mkdir(parents=True, exist_ok=False)
    with w.fork().Pool(jobs) as pool:
        sizes = dict(pool.imap_unordered(unpack, stream, chunksize=1))
    if set(sizes) != set(expected) or len(expected) != len(sizes):
        raise ValueError(f"Missing wells in {folder}")
    print(
        f"{folder}  {len(sizes)} wells, {sum(sizes.values()):,} vertices in {time.monotonic() - t:.1f}s"
    )


def supplemented(name, supplement, keys):
    needed = set(keys)
    for key, cell in w.read_zip(name, True):
        if cell == "[]":
            continue
        needed.remove(key)
        yield key, cell
    print(
        f"{name} covering {len(keys) - len(needed)} wells, using {supplement} on {len(needed)} missing wells"
    )
    if needed:
        for key, cell in w.read_zip(supplement, True):
            if key in needed:
                needed.remove(key)
                yield key, cell
        if needed:
            raise ValueError("Incomplete archive pair")


def prepare(a):
    if a.test:
        keys = pd.read_csv(w.DATA / "sample_submission.csv", dtype=str).id
    else:
        truth = w.truth()
        keys = truth.index
        if a.truth:
            extract(
                a.truth,
                ((k, r.curves, a.truth, r.zone) for k, r in truth.iterrows()),
                keys,
                a.jobs,
            )
    if a.supplement:
        if not a.test:
            raise ValueError("Only the early test archives have missing IDs")
        cells = supplemented(a.name, a.supplement, keys)
    else:
        cells = w.read_zip(a.name, a.test)
    extract(a.dest, ((k, c, a.dest, None) for k, c in cells), keys, a.jobs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("dest", type=Path)
    p.add_argument("--supplement")
    p.add_argument("--jobs", type=int, default=14)
    split = p.add_mutually_exclusive_group()
    split.add_argument("--truth", type=Path)
    split.add_argument("--test", action="store_true")
    prepare(p.parse_args())
