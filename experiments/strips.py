"""Straightened image strips along every candidate piece, for the strip CNN (run on the VM).

  python experiments/strips.py NAME --probs DIR --split b12|b11|test [--k 64]

Pieces are rescore.py's (curve x 1,600-row window, >= 10 resampled points, same parse / dense / window cut), so the
index matches pieces_<split>.parquet. For each piece, K points evenly spaced along it; at each point two horizontal
profiles of 32 samples: fine (x-16 .. x+15, 1 px) and coarse (x-64 .. x+60, 4 px). Channels: RGB of the scan and the
U-Net's P(curve) map, for both profiles -> uint8 (N, 8, K, 32). Off-image = white / P 0.
Writes strips_<split>.npy and strips_<split>_index.parquet next to the pieces (eval/NAME or subs/NAME).
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import rescore as R  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
DATA = R.DATA
TRAIN = R.TRAIN
W = R.W
A = None
FINE = np.arange(-16, 16)
COARSE = np.arange(-16, 16) * 4


def sample(img, prob, xs, ys, offs):
    """(4, K, 32) uint8: RGB + P at (ys, xs + offs)."""
    H, Wd = img.shape[:2]
    xx = np.rint(xs[:, None] + offs[None, :]).astype(np.int64)
    yy = np.repeat(np.rint(ys).astype(np.int64)[:, None], len(offs), 1)
    ok = (xx >= 0) & (xx < Wd) & (yy >= 0) & (yy < H)
    xc, yc = np.clip(xx, 0, Wd - 1), np.clip(yy, 0, H - 1)
    out = np.empty((4, len(xs), len(offs)), np.uint8)
    rgb = img[yc, xc]
    rgb[~ok] = 255
    out[:3] = np.moveaxis(rgb, -1, 0)
    if prob is not None and prob.shape == img.shape[:2]:
        p = prob[yc, xc]
        p[~ok] = 0
        out[3] = p
    else:
        out[3] = 0
    return out


def work(task):
    wid, cell, x0, y0, img_path = task
    pred = R.parse(cell)
    if not any(pred):
        return wid, [], None
    img = np.asarray(Image.open(img_path).convert("RGB"))
    prob = R.read_png(JOB["zips"], wid)
    keys, arrs = [], []
    for i, parts in enumerate(pred):
        pts, _ = R.dense(parts)
        if len(pts) == 0:
            continue
        wy = np.floor(pts[:, 1] / W).astype(int)
        for w_ in np.unique(wy):
            p = pts[wy == w_]
            if len(p) < 10:
                continue
            t = np.linspace(0, len(p) - 1, A.k)
            xs = np.interp(t, np.arange(len(p)), p[:, 0]) - x0
            ys = np.interp(t, np.arange(len(p)), p[:, 1]) - y0
            arrs.append(np.concatenate([sample(img, prob, xs, ys, FINE), sample(img, prob, xs, ys, COARSE)]))
            keys.append((i, int(w_) * W))
    return wid, keys, (np.stack(arrs) if arrs else None)


JOB = {}


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--probs", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--k", type=int, default=64)
    A = ap.parse_args()
    test = A.split == "test"
    root = f"{DATA}/{'subs' if test else 'eval'}/{A.name}"
    sub = pd.read_csv(f"{root}/submission.csv.zip", dtype={"id": str})
    JOB["zips"] = {z: None for z in sorted(glob.glob(f"{A.probs}/probs_{A.split}_*.zip"))}
    assert JOB["zips"], A.probs
    if test:
        paths = {os.path.basename(p)[:-4]: p for p in glob.glob(f"{DATA}/test_images_0*/*.tif")}
        tasks = [(w, c, 0, 0, paths[w]) for w, c in zip(sub.id, sub.curves)]
    else:
        crops = pd.read_csv(f"{TRAIN}/crops.csv", dtype={"id": str}).set_index("id")
        tasks = [(w, c, int(crops.loc[w, "x0"]), int(crops.loc[w, "y0"]),
                  f"{TRAIN}/train_images_{A.split}/{w}.tif") for w, c in zip(sub.id, sub.curves)]
    # heavy wells first
    tasks.sort(key=lambda t: -len(t[1]) if isinstance(t[1], str) else 0)
    idx, chunks = [], []
    with Pool(62) as pool:
        for wid, keys, arr in pool.imap_unordered(work, tasks, chunksize=1):
            if arr is None:
                continue
            idx += [(wid, i, ya) for i, ya in keys]
            chunks.append(arr)
    X = np.concatenate(chunks)
    np.save(f"{root}/strips_{A.split}.npy", X)
    pd.DataFrame(idx, columns=["id", "curve", "ya"]).to_parquet(f"{root}/strips_{A.split}_index.parquet")
    print(f"{A.name} {A.split}: {len(idx)} strips {X.shape} ({X.nbytes / 1e9:.1f} GB) -> {root}/strips_{A.split}.npy")


if __name__ == "__main__":
    main()
