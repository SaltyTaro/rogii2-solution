"""Rectify an entire bundle into a small, colour-preserving strip.

Training comes only from b01-b11. At prediction the centre and group membership
come entirely from the current submission.
"""

import argparse
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.csgraph import connected_components

import bundle
import wells as w

Image.MAX_IMAGE_PIXELS = None
STEP, N = 4, 9
H = w.W // STEP
HALF = 64
WD = 2 * HALF
JOB = {}


def locate(x):
    """Groups of at least 4 overlapping, mostly parallel traces."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for ya in range(0, x.shape[1], w.W):
            a = x[:, ya + STEP // 2 : ya + w.W : STEP]
            active = np.flatnonzero(np.isfinite(a).sum(1) > H * 0.48)
            if len(active) < 4:
                continue
            z = np.full((len(active), H), np.nan, np.float32)
            z[:, : a.shape[1]] = a[active]
            z[~np.isfinite(z)] = np.nan
            # Downsample for the graph only. Exact statistics use every row.
            r = z[:, ::5]
            d = np.abs(r[:, None, :] - r[None, :, :])
            near = ((d < 33).sum(2) > 0.36 * r.shape[-1]) & (np.nanmedian(d, 2) < 34)
            n, lab = connected_components(near, directed=False)
            for i in range(n):
                g = np.flatnonzero(lab == i)
                if len(g) < 4 or len(g) > N:
                    continue
                values = z[g]
                center = np.nanmedian(values, 0)
                mask = np.isfinite(center)
                pos = np.arange(H)
                center = np.interp(pos, pos[mask], center[mask])
                center = np.rint(gaussian_filter1d(center, 1.5)).astype(np.int32)
                spread = np.abs(values - center)
                distance = np.nanpercentile(spread, 95)
                speed = np.percentile(np.abs(np.diff(center)), 95)
                ratio = np.isfinite(values).mean()
                if distance > 55 or speed > 16 or ratio < 0.60:
                    continue
                yield ya, active[g], center, values, [distance, speed, ratio]


def strip(pixels, ya, center):
    xx = np.clip(center[:, None] + np.arange(-HALF, HALF)[None, :], 0, pixels.shape[1] - 1)
    yy = np.minimum(ya + STEP // 2 + np.arange(H) * STEP, len(pixels) - 1)[:, None]
    return pixels[yy, xx]


def get_rows(key, cell, batch, paths=None):
    train = batch.startswith("b")
    curves = w.metric._parse_curves(cell, ValueError if train else w.metric.ParticipantVisibleError, key)
    if len(curves) < 4:
        return None
    x = bundle.info(curves)[-1]
    infos = list(locate(x))
    if not infos:
        return None
    file = w.DATA / f"train_images_{batch}" / f"{key}.tif" if train else paths[key]
    with Image.open(file) as scan:
        img = np.asarray(scan.convert("RGB"))
    n = len(infos)
    X = np.empty((n, H, WD, 3), np.uint8)
    S = np.full((n, N), -1, np.int32)
    C = np.empty((n, H), np.int32)
    Y = np.full((n, N, H), np.nan, np.float32)
    D = np.empty((n, 4), np.float32)
    for i, (ya, slots, center, values, stats) in enumerate(infos):
        X[i] = strip(img, ya, center)
        C[i] = center
        S[i, : len(slots)] = slots
        Y[i, : len(slots)] = values - center
        D[i] = [ya, *stats]
    return X, S, C, Y, D


def save_rows(key, group, dest):
    if group is None:
        return []
    x, s, c, y, d = group
    dest.mkdir(exist_ok=True, parents=True)
    np.save(dest / (key + ".npy"), x)
    np.savez(dest / (key + ".npz"), slots=s, center=c, prior=y, info=d)
    return [(key, i, int(row[0]), int((s[i] >= 0).sum()), *row[1:]) for i, row in enumerate(d)]


def training_batch(i):
    batch = f"b{i:02d}"
    dest = JOB["out"] / batch
    df = pd.read_csv(w.DATA / f"train_curves_{batch}.csv", usecols=["id", "curves"], dtype={"id": str})
    rows = []
    for key, cell in zip(df.id, df.curves):
        if cell.count("[[") < 4:
            continue
        rows.extend(save_rows(key, get_rows(key, cell, batch), dest))
    print(f"{batch} {len(rows)} bundles in {len(set(a[0] for a in rows))} wells", flush=True)
    return [(batch, *r) for r in rows]


def infer_one(key):
    tag = JOB["tag"]
    group = get_rows(key, JOB["pred"][key], tag, JOB["paths"])
    return [(tag, *r) for r in save_rows(key, group, JOB["out"] / tag)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--name")
    p.add_argument("--test", action="store_true")
    p.add_argument("--jobs", type=int, default=20)
    a = p.parse_args()
    start = time.time()
    JOB["out"] = a.out
    a.out.mkdir(parents=True, exist_ok=True)
    bundle.raster(np.array([[1.0, 1.0], [2.0, 2.0]]), np.array([0, 2]), np.array([0]), 4, 1)
    if a.name:
        tag = "test" if a.test else "validation"
        dirs = ("test_images_01", "test_images_02") if a.test else ("train_images_b12",)
        pred = dict(w.read_zip(a.name, a.test))
        JOB.update(tag=tag, pred=pred, paths={p.stem: p for d in dirs for p in (w.DATA / d).glob("*.tif")})
        with w.fork().Pool(a.jobs) as pool:
            rows = pool.map(infer_one, sorted(pred, key=lambda k: -len(pred[k])), chunksize=1)
    else:
        tag = "train"
        with w.fork().Pool(min(11, a.jobs)) as pool:
            rows = pool.map(training_batch, range(1, 12), chunksize=1)
    df = pd.DataFrame([q for r in rows for q in r], columns="tag id idx ya count radius speed valid".split())
    if not len(df):
        raise RuntimeError("No bundles found")
    df.sort_values(["tag", "id", "idx"]).to_csv(a.out / (tag + ".csv"), index=False)
    print(f"{tag} {len(df)} bundles in {df.id.nunique()} wells in {time.time() - start:.1f}s")
    print(
        df.groupby("count").agg(
            {"id": "nunique", "idx": "size", "valid": "mean", "radius": "median", "speed": "mean"}
        )
    )


if __name__ == "__main__":
    main()
