"""Full scan pixels for the two-row sector model, compacted to a 125-colour palette."""

import argparse
from pathlib import Path
import time

from numba import njit
import numpy as np
import pandas as pd
from PIL import Image

import bundle
import groups
import wells as w


N = w.W // 2
JOB = {}


def palette():
    q = np.arange(125)
    return np.minimum(255, np.stack([q // 25, (q // 5) % 5, q % 5], -1) * 64).astype(np.uint8)


@njit(cache=True)
def sample(img, center, ya):
    # The two channels are adjacent scan rows. The second is a label position.
    out = np.zeros((len(center), N, groups.WD, 2), np.uint8)
    for k in range(len(center)):
        for j in range(N):
            for u in range(2):
                y = min(len(img) - 1, max(0, ya[k] + 2 * j + u - 1))
                for i in range(groups.WD):
                    x = min(img.shape[1] - 1, max(0, center[k, j] + i - groups.HALF))
                    rgb = 0
                    for c in range(3):
                        rgb = rgb * 5 + (int(img[y, x, c]) + 32) // 64
                    out[k, j, i, u] = rgb
    return out


def extract(key, tag, truth=None):
    a = JOB["args"]
    with np.load(a.group / tag / (key + ".npz")) as z:
        c, s, info = z["center"], z["slots"], z["info"]
    center = np.empty((len(c), N), np.int32)
    center[:, 1::2] = c
    center[:, 2::2] = (c[:, 1:] + c[:, :-1] + 1) // 2
    center[:, 0] = c[:, 0]
    ya = info[:, 0].astype(np.int32)
    labels = np.full((len(c), groups.N, N), np.nan, np.float32)
    if truth is not None:
        curves = w.metric._parse_curves(truth, ValueError, key)
        x = bundle.info(curves)[-1]
        for j, start in enumerate(ya):
            q = x[s[j, s[j] >= 0], start : start + w.W : 2]
            labels[j, : len(q), : q.shape[1]] = q - center[j, : q.shape[1]]
        labels[~np.isfinite(labels)] = np.nan
        path = w.DATA / f"train_images_{tag}" / (key + ".tif")
    else:
        path = JOB["paths"][key]
    with Image.open(path) as im:
        pixels = np.asarray(im.convert("RGB"))
    images = sample(pixels, center, ya)
    if images.max() >= 125:
        raise ValueError("Invalid colour")
    folder = a.dest / tag
    folder.mkdir(exist_ok=True, parents=True)
    np.save(folder / (key + ".npy"), images)
    np.savez(folder / (key + ".npz"), labels=labels, center=center)
    return len(images)


def other(job):
    return extract(*job)


def batch(job):
    tag, keys = job
    df = pd.read_csv(
        w.DATA / f"train_curves_{tag}.csv", dtype={"id": str}, usecols=["id", "curves"]
    ).set_index("id")
    n = 0
    for key in keys:
        n += extract(key, tag, df.at[key, "curves"])
    print(f"{tag} {len(keys)} wells, {n} windows", flush=True)
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--jobs", type=int, default=14)
    p.add_argument("--tags", nargs="+", default=["validation", "test", "train"])
    a = p.parse_args()
    start = time.time()
    a.dest.mkdir(exist_ok=True, parents=True)
    dummy = (np.zeros((1, 1, 3), np.uint8), np.ones((1, N), np.int32), np.zeros(1, np.int32))
    sample(*dummy)
    folders = ("train_images_b12", "test_images_01", "test_images_02")
    JOB.update(args=a, paths={p.stem: p for name in folders for p in (w.DATA / name).glob("*.tif")})
    for name in a.tags:
        data = pd.read_csv(a.group / (name + ".csv"), dtype={"id": str})
        with w.fork().Pool(a.jobs) as pool:
            if name == "train":
                jobs = [(tag, df.id.unique().tolist()) for tag, df in data.groupby("tag")]
                result = pool.map(batch, jobs, chunksize=1)
            else:
                result = pool.map(other, [(key, name) for key in data.id.unique()], chunksize=1)
        if sum(result) != len(data):
            raise ValueError("Incomplete output")
        data.to_csv(a.dest / (name + ".csv"), index=False)
        print(f"Finished {name}, {sum(result)} windows in {time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
