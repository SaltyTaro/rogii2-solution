"""Compare consecutive inference caches. Record one change flag per well."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import archive
import wells as w


def compare(task):
    key, group, folders = task
    row = dict(id=key, split=group)
    prior = None
    for stage, folder in folders:
        with np.load(folder / (key + ".npz")) as f:
            current = [f[k] for k in ("lengths", "slots", "p")]
        if prior is not None:
            row[stage] = any(not np.array_equal(a, b) for a, b in zip(prior, current))
        prior = current
    return row


def report(root, stages, jobs):
    tasks = []
    for label, tail, n in [("b12", "", 415), ("test", "t", 1000)]:
        folders = [(s, root / (s + tail)) for s in stages]
        ids = archive.ids(folders[0][1])
        if len(ids) != n or any(archive.ids(d) != ids for _, d in folders[1:]):
            raise ValueError(f"Incomplete caches for {label}")
        tasks.extend((k, label, folders) for k in ids)
    with w.fork().Pool(jobs) as pool:
        df = pd.DataFrame(pool.map(compare, tasks, chunksize=2))
    if df.id.duplicated().any():
        raise ValueError("Overlapping well IDs")
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("stages", nargs="+")
    p.add_argument("--jobs", type=int, default=12)
    a = p.parse_args()
    d = report(a.root, a.stages, a.jobs)
    print(d.groupby("split")[a.stages[1:]].sum())
    d.to_csv(a.out, index=False, mode="x")
