"""Build curve correspondences for the development labels from a named or local ZIP."""

import argparse
from pathlib import Path

import pandas as pd

import lossaudit
import wells as w


def matches(name, jobs):
    truth = w.truth()
    roster = w.roster(truth.index)
    dev = roster.index[~roster.reserved]
    pred = {k: v for k, v in w.read_zip(name) if k in dev}
    if set(pred) != set(dev):
        raise ValueError("Incomplete development set")
    order = sorted(dev, key=lambda k: -len(pred[k]))
    lossaudit.JOB["rows"] = [
        (key, truth.at[key, "curves"], pred[key], truth.at[key, "zone"])
        for key in order
    ]
    with w.fork().Pool(jobs) as pool:
        parts = pool.map(lossaudit.one, range(len(order)), chunksize=1)
    df = pd.DataFrame(v for _, _, group in parts for v in group)
    if not set(df.id) <= set(dev) or df.duplicated(["id", "ya", "pi"]).any():
        raise ValueError("Invalid pair inventory")
    return df[["id", "ya", "pi", "gi"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=20)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    pairs = matches(a.name, a.jobs)
    pairs.to_parquet(a.out / "pred.parquet", index=False)
    print(f"Wrote {len(pairs)} rows for {pairs.id.nunique()} development wells")
