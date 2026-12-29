"""Write the traces from a completed cache to a competition CSV ZIP."""

import argparse
from pathlib import Path
import time

import pandas as pd
import archive
import wells as w


def record(task):
    root, key = task
    curves = archive.load(root, key)
    if not curves or len(curves) > w.metric.MAX_CURVES:
        raise ValueError(key)
    return key, w.pack(curves)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=18)
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    reference = "sample_submission.csv" if a.test else "train_curves_b12.csv"
    expected = pd.read_csv(w.DATA / reference, usecols=["id"], dtype=str).id
    keys = archive.ids(a.source)
    if keys != sorted(expected):
        raise ValueError("Incomplete or incorrect cache")
    start = time.monotonic()
    with w.fork().Pool(a.jobs) as pool:
        w.dump_zip(
            pool.imap(record, [(a.source, key) for key in keys], chunksize=1), a.output
        )
    print(f"Wrote {len(keys)} wells to {a.output} in {time.monotonic() - start:.1f}s")
