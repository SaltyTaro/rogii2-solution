"""Learn to name overlapping curves by their ink and line style in labelled logs."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from numba import njit
from PIL import Image

import bundle
import dense
import groups as gp
import wells as w

INK = (0, 4, 20, 100)
JOB = {}


@njit(cache=True)
def signature(image, labels):
    # Summarise the paint at each labelled trajectory. For the style
    # estimate care most about rows that are separated from the others.
    n, slots, steps = labels.shape
    result = np.zeros((n, slots, 4, 3, 7), np.float32)
    for i in range(n):
        for j in range(slots):
            for t in range(steps):
                x = labels[i, j, t] + gp.HALF
                if not np.isfinite(x) or x < 6 or x >= gp.WD - 6:
                    continue
                nearest = 1000.0
                for k in range(slots):
                    if k != j and np.isfinite(labels[i, k, t]):
                        nearest = min(nearest, abs(x - gp.HALF - labels[i, k, t]))
                level = 0 if nearest < 1.5 else 1 if nearest < 4.5 else 2
                for c, code in enumerate(INK):
                    best = 12.0
                    count = 0
                    for u in range(int(x) - 4, int(x) + 6):
                        if image[i, t, u, 1] == code:
                            best = min(best, abs(x - u))
                            count += 1
                    q = result[i, j, c, level]
                    q[0] += 1
                    q[1] += best <= 0.55
                    q[2] += best <= 1.05
                    q[3] += best <= 2.1
                    q[4] += best <= 3.1
                    q[5] += count
                    q[6] += count >= 3
    return result


def samples(t, x):
    infos = list(gp.locate(x))
    if not infos:
        return
    h = dense.N
    n = len(infos)
    y = np.full((n, gp.N, h), np.nan, np.float32)
    center = np.empty((n, h), np.int32)
    slots = np.full((n, gp.N), -1, np.int32)
    ya = np.empty(n, np.int32)
    for j, (start, ids, c, *_) in enumerate(infos):
        center[j, 1::2] = c
        center[j, 2::2] = (c[1:] + c[:-1] + 1) // 2
        center[j, 0] = c[0]
        slots[j, : len(ids)] = ids
        ya[j] = start
        a = x[ids, start : start + w.W : 2]
        y[j, : len(a), : a.shape[1]] = a - center[j, : a.shape[1]]
    y[~np.isfinite(y)] = np.nan
    with Image.open(t) as im:
        image = dense.sample(np.asarray(im.convert("RGB")), center, ya)
    return image, slots, ya, center, y


def gather(key):
    a = JOB["args"]
    dest = a.dest
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / (key + ".npz")
    if path.exists():
        with np.load(path) as z:
            return len(z["slots"])
    if a.validation or a.test:
        tag = "test" if a.test else "validation"
        with np.load(a.cache / "group" / tag / (key + ".npz")) as z:
            slots = z["slots"]
            ya = z["info"][:, 0].astype(np.int32)
        with np.load(a.cache / "high" / tag / (key + ".npz")) as z:
            center = z["center"]
        image = np.load(a.cache / "high" / tag / (key + ".npy"), mmap_mode="r")
        y = np.full((*slots.shape, dense.N), np.nan, np.float32)
    else:
        tag, cell = JOB["truth"][key]
        curves = w.metric._parse_curves(cell, ValueError, key)
        x = bundle.info(curves)[-1]
        data = samples(w.DATA / f"train_images_{tag}" / (key + ".tif"), x)
        if data is None:
            return 0
        image, slots, ya, center, y = data
    good = (slots >= 0).sum(1) >= 6
    if not good.any():
        return 0
    hist = np.bincount(image[good, ::8].flatten(), minlength=125)
    if not (a.validation or a.test):
        # Compute across all windows. Keep alternate palettes in the
        # inventory to measure how common the four-ink convention is.
        np.save(dest / (key + ".npy"), image)
    sig = signature(image, y)
    np.savez(
        path, slots=slots, ya=ya, center=center, labels=y, sig=sig, hist=hist, tag=tag
    )
    return len(ya)


def load_training(a):
    inventory = pd.read_csv(a.cache / "group/train.csv", dtype={"id": str})
    if not inventory.tag.isin([f"b{k:02d}" for k in range(1, 12)]).all():
        raise ValueError("Unexpected training batch")
    keys = set(inventory[inventory["count"] >= 6].id)
    truth = {}
    for tag in inventory.tag.unique():
        d = pd.read_csv(
            w.DATA / f"train_curves_{tag}.csv",
            dtype={"id": str},
            usecols=["id", "curves"],
        )
        truth.update({r.id: (tag, r.curves) for r in d[d.id.isin(keys)].itertuples()})
    if len(truth) != len(keys):
        raise ValueError("Incomplete training labels")
    JOB.update(truth=truth)
    return sorted(keys, key=lambda k: -len(truth[k][1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--jobs", type=int, default=24)
    p.add_argument("--limit", type=int)
    split = p.add_mutually_exclusive_group()
    split.add_argument("--test", action="store_true")
    split.add_argument("--validation", action="store_true")
    a = p.parse_args()
    start = time.monotonic()
    JOB.update(args=a)
    if a.validation or a.test:
        tag = "test" if a.test else "validation"
        keys = sorted(v.stem for v in (a.cache / "high" / tag).glob("*.npz"))
    else:
        keys = load_training(a)
    keys = keys[: a.limit]
    print(f"Loading {len(keys)} wells")
    total = gather(keys.pop())
    print(f"First well in {time.monotonic() - start:.1f}s")
    with w.fork().Pool(a.jobs) as pool:
        for i, n in enumerate(pool.imap_unordered(gather, keys, chunksize=1), 2):
            total += n
            if i % 100 == 0:
                print(f"{i} wells, {total} windows in {time.monotonic() - start:.1f}s")
    print(f"Finished {total} windows in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
