"""Reconstruct the repeated-window sampler from its initial seed and source groups.

Both image loaders call groups.locate on the same b01 to b11 curves. The
compact pen files retain the slot identities after the raw image tiles have
been released. Check their positions and counts before drawing any batches.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import coherent
import wells as w


def tally(groups, meta, n):
    rng = np.random.default_rng(meta["seed"])
    batches = coherent.generate(groups, rng, meta["batch"], meta["repeat"])
    visits = np.zeros(n, np.int64)
    for _ in range(meta["steps"]):
        np.add.at(visits, next(batches).numpy(), 1)
    if visits.sum() != meta["steps"] * meta["batch"]:
        raise ValueError("Wrong number of sampled windows")
    return visits


def reconstruct(root, pen):
    ck = root / "coherent.pt"
    source = root / "sector-training.csv"
    meta = torch.load(ck, map_location="cpu", weights_only=True)
    frame = pd.read_csv(source, dtype={"id": str})
    frame = (
        frame[frame["count"] >= 6]
        .sort_values(["tag", "id", "idx"])
        .reset_index(drop=True)
    )
    parts = coherent.families(frame, pen, flat=True)
    frame["draws"] = tally(parts, meta, len(frame))
    frame = frame[frame.draws > 0]
    if "train" in meta and sorted(frame.id.unique()) != sorted(meta["train"]):
        raise ValueError("Source sampler differs from the model roster")
    out = root / "coherent-roster.csv"
    frame[["id", "tag", "idx", "ya", "draws"]].to_csv(out, index=False)
    info = dict(
        model=w.digest(ck),
        source=w.digest(source),
        roster=w.digest(out),
        seed=meta["seed"],
        groups=len(parts),
        eligible_rows=sum(map(len, parts)),
        unique_rows=len(frame),
        wells=frame.id.nunique(),
        draws=int(frame.draws.sum()),
        embedded="train" in meta,
    )
    (root / "coherent-sampler.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("pen", type=Path)
    a = parser.parse_args()
    reconstruct(a.models, a.pen)
