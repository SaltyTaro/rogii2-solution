"""Apply one selected correction or score several on the same development wells."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import archive
import wells as w

JOB = {}


def add(parser):
    parser.add_argument("source", type=Path)
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--jobs", type=int, default=28)
    parser.add_argument("--variants", nargs="+")
    parser.add_argument("--all", action="store_true")


def one(key):
    a = JOB["args"]
    curves = archive.load(a.source, key)
    inputs = JOB["read"](a, key, curves)
    if a.output or a.cache:
        updated, count = JOB["apply"](curves, inputs, a.variants[0])
        if not updated or len(updated) > w.metric.MAX_CURVES:
            raise ValueError(f"Invalid output curve count in {key}")
        if a.cache:
            archive.put(a.cache, key, updated)
        return key, count, w.pack(updated) if a.output else ""
    gt, zone = archive.load(a.truth, key, True)
    base = w.measure(gt, curves, zone)
    out = {"id": key, "base": base}
    for variant in a.variants:
        updated, count = JOB["apply"](curves, inputs, variant)
        out[variant] = w.measure(gt, updated, zone) if count else base
        out["n_" + variant] = count
    return out


def execute(a, read, apply):
    if set(a.variants) & {"base", "id", "reserved", "mode"} or any(
        label.startswith("n_") for label in a.variants
    ):
        raise ValueError("A variant conflicts with an evaluation column")
    t = time.monotonic()
    JOB.update(args=a, read=read, apply=apply)
    writing = bool(a.output or a.cache)
    if writing:
        if len(a.variants) != 1:
            raise ValueError("Select exactly one variant")
        keys = archive.ids(a.source)
        if a.cache:
            a.cache.mkdir(exist_ok=False, parents=True)
    else:
        if not a.truth or not a.save:
            raise ValueError("Need references and a save path to score")
        keys = archive.ids(a.source) if a.all else archive.development(a.source)
        keys = sorted(keys, key=lambda k: -(a.source / (k + ".npz")).stat().st_size)
    print(f"{len(keys)} wells, {len(a.variants)} configurations")
    with w.fork().Pool(a.jobs) as pool:
        if writing:
            counts = []

            def pairs():
                for key, count, cell in pool.imap(one, keys, chunksize=1):
                    counts.append(count)
                    yield key, cell

            if a.output:
                w.dump_zip(pairs(), a.output)
            else:
                for _ in pairs():
                    pass
            print(f"{sum(counts):,} edits on {np.count_nonzero(counts)} wells")
        else:
            rows = pool.map(one, keys, chunksize=1)
            df = w.roster(pd.Index(keys, name="id")).join(
                pd.DataFrame(rows).set_index("id")
            )
            df.to_csv(a.save)
            w.report(df, a.variants)
            print("Number of edits", df.filter(regex="^n_").sum().to_dict())
    print(f"Finished in {time.monotonic() - t:.1f}s")
