"""Verify well splits and save hashes of the selected checkpoints and inputs."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

import ribbons as r
import checkpoints
import wells as w


def inventory(a):
    roster = w.roster(w.truth().index)
    dev = set(roster.index[~roster.reserved])
    reserved = set(roster.index[roster.reserved])
    test = set(pd.read_csv(w.DATA / "sample_submission.csv", dtype=str).id)
    if (len(dev), len(reserved), len(test)) != (313, 102, 1000) or set(
        roster.index
    ) & test:
        raise ValueError("Unexpected well split")
    group = pd.read_csv(a.models / "sector-training.csv", dtype={"id": str})
    batches = {f"b{i:02d}" for i in range(1, 12)}
    if set(group.tag) != batches or set(group.id) & (test | set(roster.index)):
        raise ValueError("Unexpected groups or overlapping IDs")
    available = set(group.loc[group["count"] >= 6, "id"])
    rgb = set(r.eligible(w.DATA / "dec17/family.csv", "validation"))
    blocks = []
    for stem in a.folds:
        eligible = dev if stem in ("c1", "w1", "a1", "c2") else dev & rgb
        info = checkpoints.cross_fit(a.models, stem, eligible)
        for item in info:
            ck = torch.load(
                a.models / item["model"], map_location="cpu", weights_only=True
            )
            held = eligible - set(ck["train"])
            if len(held) != len(ck["held"]) or set(ck["held"]) != held:
                raise ValueError(f"Failed held-out ID check for {item['model']}")
            item["partition"] = ck["partition"]
        blocks.extend(info)
    for stem in a.images:
        file = a.models / (stem + ".pt")
        ck = torch.load(file, map_location="cpu", weights_only=True)
        origin = "checkpoint"
        if "train" in ck:
            ids = set(ck["train"])
            if len(ids) != len(ck["train"]):
                raise ValueError(f"Invalid training set in {file}")
        elif stem == "coherent":
            origin = "replayed sampler"
            audit = json.loads((a.models / "coherent-sampler.json").read_text())
            sampled = a.models / "coherent-roster.csv"
            for path, key in [
                (file, "model"),
                (sampled, "roster"),
                (a.models / "sector-training.csv", "source"),
            ]:
                if w.digest(path) != audit[key]:
                    raise ValueError(f"Inconsistent sampler audit for {path}")
            rows = pd.read_csv(sampled, dtype={"id": str})
            ids = set(rows.id)
            if (
                len(ids) != audit["wells"]
                or rows.draws.sum() != ck["batch"] * ck["steps"]
                or rows.duplicated(["id", "idx"]).any()
                or (rows.draws <= 0).any()
            ):
                raise ValueError("Invalid sampler counts")
            keys = ["tag", "id", "idx", "ya"]
            if len(rows.merge(group, on=keys, validate="one_to_one")) != len(rows):
                raise ValueError("Sampler returned unknown windows")
        else:
            raise ValueError(f"No training roster in {file}")
        if not ids or not ids <= available:
            raise ValueError(f"Invalid training set in {file}")
        blocks.append(
            dict(
                model=file.name,
                steps=ck["steps"],
                train=len(ids),
                roster=origin,
                seed=ck["seed"],
                sha256=w.digest(file),
            )
        )
    inputs = [
        w.DATA / "metric.py",
        w.DATA / "rounds/lockbox-v4-pool8.txt",
        w.DATA / "dec17/dense.pt",
        w.DATA / "dec17/family.csv",
        w.zip_path("d17-ink"),
        w.zip_path("d17-ink", True),
        a.models / "sector-training.csv",
    ]
    return dict(
        development=len(dev),
        reserved=len(reserved),
        test=len(test),
        eligible_dev=len(rgb & dev),
        eligible_reserved=len(rgb & reserved),
        sector_pool=len(available),
        models=blocks,
        inputs={str(p): w.digest(p) for p in inputs},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("save", type=Path)
    p.add_argument("--folds", nargs="+", default=["c1", "r1", "r2"])
    p.add_argument("--images", nargs="+", default=["coherent", "pens1"])
    a = p.parse_args()
    result = inventory(a)
    a.save.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {len(result['models'])} checkpoints")
