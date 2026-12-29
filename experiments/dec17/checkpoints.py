"""Verify fold membership and save model fingerprints without storing well IDs."""

import argparse
import collections
import json
from pathlib import Path

import pandas as pd
import torch

import wells as w


def cross_fit(folder, stem, eligible):
    predicted = collections.Counter()
    metadata = []
    for fold in range(3):
        file = folder / f"{stem}-{fold}.pt"
        ck = torch.load(file, map_location="cpu", weights_only=True)
        trained = set(ck["train"])
        if len(ck["train"]) != len(trained) or not trained.issubset(eligible):
            raise ValueError(f"Unexpected or repeated training wells for {file}")
        held = eligible - trained
        predicted.update(held)
        metadata.append(
            dict(
                model=file.name,
                train=len(trained),
                held=len(held),
                seed=ck["seed"],
                epoch=ck["epoch"],
                sha256=w.digest(file),
            )
        )
    if set(predicted) != eligible or any(count != 1 for count in predicted.values()):
        raise ValueError(f"Folds do not partition the development samples for {stem}")
    print(f"{stem} single out-of-fold prediction for each of {len(predicted)} wells")
    return metadata


def check(a):
    roster = w.roster(w.truth().index)
    dev = set(roster[~roster.reserved].index)
    reserved = set(roster[roster.reserved].index)
    test = set(pd.read_csv(w.DATA / "sample_submission.csv", dtype=str).id)
    if len(reserved) != 102 or len(dev) != 313 or len(test) != 1000 or test.intersection(roster.index):
        raise ValueError("Unexpected validation split or overlap")
    training = pd.read_csv(a.root / "group/train.csv", dtype={"id": str})
    if not set(training.tag).issubset({f"b{n:02d}" for n in range(1, 12)}):
        raise ValueError("Wrong training batches")
    if set(training.id).intersection(test | set(roster.index)):
        raise ValueError("Sector training overlaps evaluation or test")
    sector = {p.parent.name for p in (a.root / "fuse").glob("*/meta.npy")}
    if not sector.issubset(set(roster.index)):
        raise ValueError("Unexpected fusion wells")
    records = []
    for stem in a.stems:
        records += cross_fit(a.models, stem, dev & sector if stem in {"m3", "m4", "m5"} else dev)
    file = a.models / "peak-full.pt"
    ck = torch.load(file, weights_only=True, map_location="cpu")
    if set(ck["train"]) != dev:
        raise ValueError("Peak model contains an unexpected training well")
    records.append(
        dict(model=file.name, train=len(dev), seed=ck["seed"], epoch=ck["epoch"], sha256=w.digest(file))
    )
    for name in a.joint:
        file = a.models / (name + ".pt")
        ck = torch.load(file, weights_only=True, map_location="cpu")
        records.append(dict(model=file.name, steps=ck["steps"], seed=ck["seed"], sha256=w.digest(file)))
    log = {
        "models": records,
        "development": len(dev),
        "reserved": len(reserved),
        "test": len(test),
        "metric": w.digest(w.DATA / "metric.py"),
        "split": w.digest(w.DATA / "rounds/lockbox-v4-pool8.txt"),
    }
    if a.save:
        a.save.write_text(json.dumps(log, indent=2) + "\n")
    return log


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("--save", type=Path)
    p.add_argument("--stems", nargs="+", default=["m1", "m2", "peak1", "m3", "my", "mz"])
    p.add_argument("--joint", nargs="+", default=["joint"])
    check(p.parse_args())
