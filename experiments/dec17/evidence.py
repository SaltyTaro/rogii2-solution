"""Compare a finished submission to its reference and report paired uncertainty."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import wells as w


def paired(delta, modes):
    samples, raw, weighted = [], [], []
    rng = np.random.default_rng(1217)
    for m, group in delta.groupby(modes):
        samples.append(rng.choice(group.to_numpy(), (10000, len(group))).mean(1))
        raw.append(len(group))
        weighted.append(w.MIX[m])
    lo, hi = 0.025, 0.975
    return {
        k: np.quantile(np.average(samples, axis=0, weights=weights), [lo, hi]).tolist()
        for k, weights in (("raw", raw), ("mixed", weighted))
    }


def summary(df, reference, candidate):
    x = df[candidate] - df[reference]
    if len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("Incomplete scoring data")
    trimmed = x.drop(x.nlargest(5).index)
    mode = df["mode"]
    return dict(
        n=len(df),
        reference=df[reference].mean(),
        score=df[candidate].mean(),
        weighted=w.mixed(df[candidate], mode),
        gain=x.mean(),
        gain_mixed=w.mixed(x, mode),
        better=int((x > 1e-9).sum()),
        worse=int((x < -1e-9).sum()),
        trim5=trimmed.mean(),
        trim5_mixed=w.mixed(trimmed, mode.loc[trimmed.index]),
        by_mode=x.groupby(mode).mean().to_dict(),
        interval95=paired(x, mode),
    )


def check(a):
    scores = pd.read_csv(a.compare, index_col=0)
    expected = w.roster(w.truth().index).sort_index()
    if not scores[["mode", "reserved"]].sort_index().equals(expected):
        raise ValueError("Unexpected validation membership")
    dev = scores[~scores.reserved]
    if a.development:
        previous = pd.read_csv(a.development, index_col=0)
        if set(previous.index) != set(dev.index):
            raise ValueError("Search well mismatch")
        np.testing.assert_allclose(
            dev[a.candidate].values, previous.loc[dev.index, a.method].values, rtol=0.0, atol=1e-9
        )
        print("All development scores reproduced by the written ZIP")
    metrics = {}
    for name, frame in [("full", scores), ("development", dev), ("reserved", scores[scores.reserved])]:
        metrics[name] = summary(frame, a.reference, a.candidate)
        print(name, json.dumps(metrics[name]))
    if a.manifest:
        validated = json.loads(a.manifest.read_text())[a.test]
        if validated["empty"] or validated["wells"] != 1000 or validated["windows_lost"]:
            raise ValueError("Invalid test coverage")
        if w.digest(w.zip_path(a.test, True)) != validated["sha256"]:
            raise ValueError("The test ZIP has changed since validation")
        metrics["test"] = validated
    if a.save:
        a.save.write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("compare", type=Path)
    p.add_argument("reference")
    p.add_argument("candidate")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--test")
    p.add_argument("--save", type=Path)
    p.add_argument("--development", type=Path)
    p.add_argument("--method")
    check(p.parse_args())
