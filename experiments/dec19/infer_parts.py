"""Write only the test wells belonging to the current inference shard."""

import argparse
from pathlib import Path
import time

import archive
import contact_apply
import lateral_apply
import shallow_apply
import tent_apply
import wells as w

JOB = {}
OPS = {
    "lt1": lateral_apply,
    "sha1": shallow_apply,
    "dn1": tent_apply,
    "sd1": shallow_apply,
    "co1": contact_apply,
}


def one(key):
    a = JOB["args"]
    op = OPS[a.name]
    if (a.cache / (key + ".npz")).is_file():
        raise FileExistsError(key)
    curves = archive.load(a.source, key)
    output, n = op.apply(curves, op.read(a, key, curves), a.variant)
    if len(output) != len(curves):
        raise ValueError("Curve count changed")
    archive.put(a.cache, key, output)
    return n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=list(OPS))
    p.add_argument("variant")
    for k in ("source", "inputs", "pred", "cache"):
        p.add_argument(k, type=Path)
    p.add_argument("--anchor", type=Path)
    p.add_argument("--jobs", type=int, default=16)
    a = p.parse_args()
    a.scores = a.pred
    if a.name == "sha1" and not a.anchor:
        raise ValueError("Expected reference vertices")
    a.cache.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    keys = sorted(f.stem for f in a.pred.glob("*.npy"))
    if not keys or keys != sorted(k.parent.name for k in a.inputs.glob("*/index.npy")):
        raise ValueError("Partial model outputs")
    JOB["args"] = a
    count = one(keys[-1])
    if len(keys) > 1:
        with w.fork().Pool(a.jobs) as pool:
            count += sum(pool.map(one, keys[:-1], chunksize=1))
    print(
        f"Edited {len(keys)} wells, {count:,} changes in {time.monotonic() - start:.1f}s"
    )
