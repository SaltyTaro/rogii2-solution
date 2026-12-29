"""Rectify sets of closely spaced curves, preserving the source path and pen statistics."""

import argparse
from pathlib import Path
import time

import numpy as np
from PIL import Image

import archive
import bundle
import pens
import wells as w

JOB = {}
Image.MAX_IMAGE_PIXELS = None


def one(key):
    a = JOB["args"]
    out = a.dest / (key + ".npz")
    if out.is_file():
        with np.load(out) as z:
            return len(z["ya"])
    c = archive.load(a.source, key)
    if len(c) < 5:
        return 0
    rows = pens.samples(JOB["paths"][key], bundle.info(c)[-1])
    if rows is None:
        return 0
    raw, slots, ya, center, prior = rows
    good = (slots >= 0).sum(1) >= 6
    if not good.any():
        return 0
    hist = np.bincount(raw[good, ::8].flatten(), minlength=125)
    sig = pens.signature(raw, prior)
    np.save(out.with_suffix(".npy"), raw)
    np.savez(
        out,
        slots=slots,
        ya=ya,
        center=center,
        labels=prior,
        sig=sig,
        hist=hist,
        tag="test" if a.test else "validation",
    )
    return len(ya)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--test", action="store_true")
    p.add_argument("--jobs", type=int, default=14)
    a = p.parse_args()
    a.dest.mkdir(exist_ok=True, parents=True)
    dirs = ("test_images_01", "test_images_02") if a.test else ("train_images_b12",)
    paths = {z.stem: z for d in dirs for z in (w.DATA / d).glob("*.tif")}
    keys = sorted(
        archive.ids(a.source), key=lambda k: -(a.source / (k + ".npz")).stat().st_size
    )
    JOB.update(args=a, paths=paths)
    t = time.monotonic()
    with w.fork().Pool(a.jobs) as pool:
        n = pool.map(one, keys, chunksize=1)
    print(
        f"{np.count_nonzero(n)} wells, {sum(n)} strips in {time.monotonic() - t:.1f}s"
    )


if __name__ == "__main__":
    main()
