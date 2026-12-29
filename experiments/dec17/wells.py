"""Per-well I/O, scoring, and paired tests for the last tracing stage."""

import csv
import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

DATA = Path(os.environ.get("ROGII_DATA", "/data/rogii"))
sys.path.insert(0, str(DATA))
import metric  # noqa: E402 - the official scorer lives in the competition data directory

MIX = {"RGB": 0.569, "1": 0.192, "P": 0.184, "RGBA": 0.051}
W = metric.WINDOW


def zip_path(name, test=False):
    if str(name).endswith(".zip"):
        return Path(name)
    return DATA / ("subs" if test else "eval") / name / "submission.csv.zip"


def read_zip(name, test=False):
    csv.field_size_limit(300_000_000)
    with zipfile.ZipFile(zip_path(name, test)) as z:
        (member,) = z.namelist()
        if member.split("/")[-1] != "submission.csv":
            raise ValueError(f"Unexpected ZIP member {member}")
        with z.open(member) as f:
            reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", newline=""))
            if reader.fieldnames != ["id", "curves"]:
                raise ValueError(reader.fieldnames)
            seen = set()
            for row in reader:
                key = row["id"]
                if key in seen or None in row or not row["curves"]:
                    raise ValueError(f"Invalid row for {key}")
                yield key, row["curves"]
                seen.add(key)


def dump_zip(pairs, dest):
    dest = Path(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists():
        raise FileExistsError(dest)
    tmp = dest.with_suffix(".part")
    with zipfile.ZipFile(tmp, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        with z.open("submission.csv", "w", force_zip64=True) as f:
            with io.TextIOWrapper(f, encoding="utf-8", newline="") as out:
                writer = csv.writer(out, lineterminator="\n")
                writer.writerow(["id", "curves"])
                writer.writerows(pairs)
    tmp.replace(dest)


def truth():
    return pd.read_csv(DATA / "train_curves_b12.csv", dtype={"id": str}).set_index("id")


def roster(ids):
    modes = pd.read_csv(DATA / "kaggle_ds/train-zone/crops.csv", dtype=str).set_index("id")["mode"]
    lock = set((DATA / "rounds/lockbox-v4-pool8.txt").read_text().split())
    if not set(ids).issubset(modes.index):
        raise KeyError("missing scan mode")
    return pd.DataFrame({"mode": modes.loc[ids], "reserved": ids.isin(lock)})


def measure(gt, y, zone):
    score = metric.score_well(gt, y, zone, chunk=W)
    if score is None or not np.isfinite(score):
        raise ValueError("A validation well was skipped")
    return score


def mixed(delta, modes):
    means = delta.groupby(modes).mean()
    return np.average(means, weights=[MIX[k] for k in means.index])


def report(frame, fields, reference="base", bootstrap=False):
    print(
        "Score differences in millionths, raw and weighted by test scan mode. Trim excludes five biggest gains."
    )
    for field in fields:
        x = frame[field] - frame[reference]
        if not np.isfinite(x).all():
            raise ValueError(f"Non-finite value in {field}")
        modes = frame["mode"]

        def diff(ix):
            z = x.loc[ix] * 1e6
            if z.empty:
                return "none"
            return f"{z.mean():+.1f}/{mixed(z, modes.loc[ix]):+.1f} ({sum(z > 0.001)}/{sum(z < -0.001)})"

        out = [
            f"{field} {frame[field].mean():.7f}/{mixed(frame[field], modes):.7f}",
            f"all {diff(x.index)}",
            f"search {diff(~frame.reserved)}",
            f"reserved {diff(frame.reserved)}",
            f"trim {diff(x.drop(x.nlargest(5).index).index)}",
        ]
        print("  ".join(out))
        print("  " + "  ".join(f"{m} {g.mean() * 1e6:+.1f}" for m, g in x.groupby(modes)))
        if bootstrap:
            rng = np.random.default_rng(1217)
            sims = []
            for m, g in x.groupby(modes):
                z = g.values * 1e6
                sims.append((rng.choice(z, (10000, len(z))).mean(axis=1), len(z), MIX[m]))
            for label, i in [("raw", 1), ("weighted", 2)]:
                t = np.average([v[0] for v in sims], axis=0, weights=[v[i] for v in sims])
                print(f"  {label} paired bootstrap 95% interval {np.quantile(t, [0.025, 0.975]).round(1)}")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def parse(cell):
    return metric._parse_curves(cell, metric.ParticipantVisibleError, "prediction")


def pack(curves):
    js = []
    for c in curves:
        out = []
        for p in c:
            if out:
                out.append(None)
            out.extend(p.tolist())
        js.append(out)
    return json.dumps(js, separators=(",", ":"), allow_nan=False)


def fork():
    # Parent shares the large immutable frames with CPU workers on Linux.
    return mp.get_context("fork")
