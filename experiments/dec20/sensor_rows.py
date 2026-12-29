"""Match sensor observations to assigned curves without switching inside a window."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

import archive
import bundle
import joint
import pen_apply
import wells as w

JOB = {}


def load(path, key):
    with np.load(path / (key + ".npz")) as d:
        trace = d["position"].astype(np.float32)
        if "extra" in d:
            trace = np.concatenate((trace, d["extra"].astype(np.float32)), axis=-1)
        family = int(d["family"])
    return trace, family


def align(slots, center, prior, trace):
    padded = np.concatenate((trace, np.zeros_like(trace[:, :1])), axis=1)
    x = padded[..., 0] + center[:, None, :]
    i, j, fit = joint.align(prior, x, padded[..., 1])
    use = ((slots >= 0).sum(1) >= 6)[:, None] & (slots >= 0) & (j < 8) & (fit > 0.06)
    return j, fit, use


def rows(key):
    a = JOB["args"]
    with np.load(a.input / (key + ".npz")) as d:
        slots, ya, center, prior = [d[c] for c in ("slots", "ya", "center", "labels")]
    stats, style = load(a.pred, key)
    alternate = None
    if a.alt:
        alternate, family = load(a.alt, key)
        if family != style:
            raise ValueError("Inconsistent layout")
    prior = prior + center[:, None, :]
    assigned, fit, use = align(slots, center, prior, stats)
    i, j = np.nonzero(use)
    index = assigned[i, j]
    if not len(i):
        return 0
    if len(np.unique(np.column_stack((slots[i, j], ya[i])), axis=0)) != len(i):
        raise ValueError("Repeated curve in window")
    item = dict(
        ya=ya[i],
        slot=slots[i, j],
        row=i,
        col=j,
        idx=index,
        fit=fit[i, j],
        style=style,
        coord=prior[i, j].astype(np.float32),
        center=center[i],
        pred=stats[i, index].astype(np.float16),
    )
    if alternate is not None:
        item["alt"] = alternate[i, index].astype(np.float16)
    if key in JOB["pairs"]:
        truth, zones = archive.load(a.truth, key, True)
        pairs = JOB["pairs"][key]
        ids = np.array(
            [pairs.get((int(ya[k]), int(slots[k, h])), -3) for k, h in zip(i, j)], int
        )
        ref = bundle.info(truth)[-1]
        pos = pen_apply.raster_rows(ref, ids[:, None].clip(0), ya[i])[:, 0]
        pos[ids < 0] = np.nan
        y = ya[i, None] + np.arange(800) * 2
        x = prior[i, j]
        mask = np.zeros(x.shape, bool)
        for x0, y0, x1, y1 in zones:
            mask |= (x >= x0 + 2) & (x <= x1 - 2) & (y >= y0 + 2) & (y <= y1 - 2)
        item.update(ref=pos.astype(np.float32), gi=ids, mask=mask)
    np.savez(a.out / f"{key}.npz", **item)
    return len(i)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for col in ("input", "pred", "out"):
        p.add_argument(col, type=Path)
    p.add_argument("--alt", type=Path)
    p.add_argument("--truth", type=Path)
    p.add_argument("--pairs", type=Path)
    p.add_argument("--jobs", type=int, default=16)
    a = p.parse_args()
    start = time.monotonic()
    keys = sorted(f.stem for f in a.pred.glob("*.npz"))
    a.out.mkdir(exist_ok=False, parents=True)
    pairs = {}
    if a.truth:
        dev = set(archive.development(a.truth))
        d = pd.read_parquet(a.pairs / "pred.parquet")
        pairs = {
            k: dict(zip(zip(t.ya, t.pi), t.gi)) for k, t in d.groupby("id") if k in dev
        }
    JOB.update(args=a, pairs=pairs)
    with w.fork().Pool(a.jobs) as pool:
        n = pool.map(rows, keys, chunksize=1)
    print(
        f"{sum(n)} pen assignments in {np.count_nonzero(n)} wells in {time.monotonic() - start:.1f}s"
    )


if __name__ == "__main__":
    main()
