"""Turn traced windows into short 1D sequences for supervised localization.

The features use the scan, the map and identity predictions from v19l, and the
submitted lines. A separate function computes supervision on labelled scans.
Temporary arrays are sharded by well and can be deleted after prediction.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pandas as pd
from numba import njit

import wells as w
import bundle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import embfeat as ef
import multiplicity as mu
from secwin import PixelMap
from swapfix import classes

STEP = 4
L = w.W // STEP
RADIUS = 10
SPAN = RADIUS * 2 + 1
CHANNELS = 6
GLOBAL = 12
NF = CHANNELS * SPAN + GLOBAL
OFFSET = STEP // 2
SEARCH = 8
NT = 2 * SEARCH + 1
FULL = "rogii-infer-e9btlast-full-1206-0804"
TEST = "rogii-infer-e9btlast-1129-0734"
JOB = {}


@njit(cache=True)
def cap(x):
    return min(max(x, 0.0), 255.0)


@njit(cache=True)
def profile(x, win, slot, ink, prob, count, eindex, x0, x1, emb, ncol, mode):
    # One 4-row sample per step. Distances are relative to the centre of
    # each path, permitting a horizontal reflection during data augmentation.
    out = np.zeros((len(win), L, NF), np.uint8)
    nx = x.shape[0]
    width = prob.shape[1]
    for a in range(len(win)):
        s = slot[a]
        start = win[a] * w.W + OFFSET
        seen = np.zeros((L, SPAN), np.int32)
        matched = np.full((L, SPAN), -1, np.int32)
        average = np.zeros(8)
        weight = 0.0
        col = np.zeros(ncol + 1)
        base = np.zeros(ncol + 1)
        nrow, ncrowd = 0.0, 0.0
        for t in range(L):
            y = start + STEP * t
            if y >= len(prob) or y >= x.shape[1] or not np.isfinite(x[s, y]):
                continue
            cx = x[s, y]
            c = int(round(cx))
            f = out[a, t]
            near = 200.0
            for i in range(nx):
                if i == s or not np.isfinite(x[i, y]):
                    continue
                dx = x[i, y] - c
                near = min(near, abs(x[i, y] - cx))
                if abs(dx) > RADIUS + 2:
                    continue
                q = int(round(dx)) + RADIUS
                for j in range(max(q - 2, 0), min(q + 3, SPAN)):
                    v = max(0.0, 1.0 - abs(dx - (j - RADIUS)) * 0.5)
                    f[GLOBAL + j] = cap(f[GLOBAL + j] + v * 135)
            conf = min(1.0, max(0.12, near / 9.0))
            nrow += 1
            ncrowd += near < 10.0
            f[0], f[1] = 255, cap(128 + (cx - c) * 240)
            for i, dy in enumerate((-4, -1, 1, 4)):
                if 0 <= y + dy < x.shape[1] and np.isfinite(x[s, y + dy]):
                    f[2 + i] = cap(128 + 20 * (x[s, y + dy] - cx))
                else:
                    f[2 + i] = 128
            f[6] = cap(20 * near)
            f[7] = mode
            f[8] = cap(25 * ncol)
            k = eindex[y]
            stop = eindex[y + 1]
            for j in range(SPAN):
                xx = c + j - RADIUS
                if xx < 0 or xx >= width:
                    continue
                cc = int(ink[y, xx])
                if 0 < cc <= ncol:
                    seen[t, j] = cc
                    col[cc] += conf * max(0.0, 1.0 - abs(xx - cx) / 4.0)
                    base[cc] += conf
                f[GLOBAL + SPAN + j] = prob[y, xx]
                f[GLOBAL + 2 * SPAN + j] = min(255, int(count[y, xx]) * 80)
                f[GLOBAL + 3 * SPAN + j] = 255 if cc > 0 else 0
                while k < stop and x1[k] < xx:
                    k += 1
                if k < stop and x0[k] <= xx:
                    matched[t, j] = k
                    if abs(j - RADIUS) <= 1:
                        for h in range(8):
                            average[h] += conf * emb[k, h]
                        weight += conf
        average /= max(weight, 1.0)
        strength = col / (base + 3.0)
        peak = max(strength.max(), 0.08)
        importance = strength / peak
        for t in range(L):
            f = out[a, t]
            if not f[0]:
                continue
            f[9] = cap(peak * 415)
            f[10] = cap(255 * ncrowd / max(nrow, 1))
            f[11] = cap(255 * nrow / L)
            for j in range(SPAN):
                f[GLOBAL + 4 * SPAN + j] = cap(255 * importance[seen[t, j]])
                k = matched[t, j]
                if k != -1 and weight > 1:
                    d = 0.0
                    for h in range(8):
                        d += (emb[k, h] - average[h]) ** 2
                    f[GLOBAL + 5 * SPAN + j] = cap(255 - 70 * np.sqrt(d))
    return out


@njit(cache=True)
def target(x, ya, q, low, high):
    # Distance to the matched annotated curve at every possible lateral
    # position. Keep the distance so training can use more than one radius.
    d2 = np.full((L, NT), 256.0, np.float32)
    for i in range(len(q)):
        gx, gy = q[i]
        r = (gy - ya - OFFSET) / STEP
        for t in range(max(0, int(np.ceil(r - 2))), min(L, int(np.floor(r + 2)) + 1)):
            y = ya + OFFSET + t * STEP
            if y >= len(x) or not np.isfinite(x[y]):
                continue
            dx = gx - round(x[y])
            if abs(dx) > SEARCH + 10:
                continue
            dy2 = (gy - y) ** 2
            for j in range(NT):
                dist = (dx - (j - SEARCH)) ** 2 + dy2
                d2[t, j] = min(d2[t, j], dist)
    out = np.full((L, NT), 255, np.uint8)
    for t in range(L):
        y = ya + OFFSET + t * STEP
        if low <= y <= high and y < len(x) and np.isfinite(x[y]):
            for j in range(NT):
                out[t, j] = min(254, int(round(np.sqrt(d2[t, j]) * 16)))
    return out


def labels(key, win, slots, x):
    sol = JOB["truth"]
    gt = w.metric._parse_curves(sol.at[key, "curves"], ValueError, "truth")
    g = w.metric._Parts(gt)
    zones = dict(mu.zone_windows(np.array(json.loads(sol.at[key, "zone"]), dtype=float)))
    pairs = JOB["pair"].get(key, {})
    out = np.full((len(win), L, NT), 255, np.uint8)
    for i, (k, s) in enumerate(zip(win, slots)):
        ya = int(k * w.W)
        gid = pairs.get((ya, s), -1)
        if gid < 0:
            continue
        z = zones[ya]
        truth = w.metric._prepare_sampled([g.curves[gid]], z)
        out[i] = target(x[s], ya, truth.pts, z[:, 1].min(), z[:, 3].max())
    return out


def blocks(x):
    bins = (x.shape[1] + w.W - 1) // w.W
    valid = np.isfinite(x[:, OFFSET::STEP])
    valid = np.pad(valid, ((0, 0), (0, bins * L - valid.shape[1])))
    return np.nonzero(valid.reshape(len(x), bins, L).sum(-1).T >= 10)


def maps(kind):
    route = w.DATA / "kaggle_outputs" / "aws" / (TEST if kind == "test" else FULL)
    return {k: sorted(route.glob(f"{k}_*.zip")) for k in ("probs", "cnt", "emb")}


def init(kind):
    cv2.setNumThreads(0)
    files = maps(kind)
    ef.JOB.update(zips=files["emb"], open={}, q=24.0)
    dirs = ["test_images_01", "test_images_02"] if kind == "test" else ["train_images_b12"]
    paths = {p.stem: p for d in dirs for p in (w.DATA / d).glob("*.tif")}
    mode_path = "test_modes.csv" if kind == "test" else "kaggle_ds/train-zone/crops.csv"
    modes = pd.read_csv(w.DATA / mode_path, dtype=str).set_index("id")["mode"].to_dict()
    JOB.update(files=files, paths=paths, modes=modes)


def features(key, x, win, slots):
    files = JOB["files"]
    ink, ncol, _ = classes(JOB["paths"][key])
    prob, count = (PixelMap(key, files[k], (0, 0)).m for k in ["probs", "cnt"])
    y, x0, x1, emb, _ = ef.read_table(key)
    if prob.shape != ink.shape or count.shape != ink.shape:
        raise ValueError(f"Map shape mismatch for {key}")
    eindex = np.searchsorted(y, np.arange(len(prob) + 1))
    mode = {"1": 0, "P": 85, "L": 85, "RGB": 170, "RGBA": 255}[JOB["modes"][key]]
    return profile(x, win, slots, ink, prob, count, eindex, x0, x1, emb, ncol, mode)


def extract(key):
    dest = JOB["dest"] / key
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "meta.npy").is_file():
        return len(np.load(dest / "meta.npy"))
    x = bundle.info(w.parse(JOB["pred"][key]))[-1]
    win, slot = blocks(x)
    f = features(key, x, win, slot)
    if "truth" in JOB:
        lab = labels(key, win, slot, x)
        np.save(dest / "distance.npy", lab)
    np.save(dest / "input.npy", f)
    np.save(dest / "meta.npy", np.stack((win, slot), axis=1))
    return len(win)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("dest", type=Path)
    p.add_argument("--audit", default="d17_swap")
    p.add_argument("--jobs", type=int, default=24)
    p.add_argument("--limit", type=int)
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    start = time.time()
    init("test" if a.test else "train")
    if not a.test:
        audit = w.DATA / "audit" / a.audit
        df = pd.read_parquet(audit / "pred.parquet")
        pair = {k: dict(zip(zip(g.ya, g.pi), g.gi)) for k, g in df.groupby("id")}
        JOB.update(truth=w.truth(), pair=pair)
    pred = dict(w.read_zip(a.name, a.test))
    JOB.update(pred=pred, dest=a.dest)
    keys = sorted(pred, key=lambda k: -len(pred[k]))[: a.limit]
    print(f"Starting {len(keys)} wells, {time.time() - start:.1f}s", flush=True)
    total = extract(keys[-1])
    for z in ef.JOB["open"].values():
        z.close()
    ef.JOB["open"] = {}
    print(f"First {keys[-1]} {total} windows, {time.time() - start:.1f}s", flush=True)
    with w.fork().Pool(a.jobs) as pool:
        for i, cnt in enumerate(pool.imap_unordered(extract, keys[:-1], chunksize=1)):
            total += cnt
            if (i + 2) % 50 == 0:
                print(f"{i + 2}/{len(keys)}  {total} traces in {time.time() - start:.1f}s", flush=True)
    print(f"Done {total} traces in {time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
