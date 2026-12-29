"""Extract spike images, normalized so the turning point points right.

Use the Hungarian partner only to construct labels. The input contains the
actual pixels, probability of ink and the local polyline of the prediction.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from numba import njit
from PIL import Image

import strips as st
import tips
import wells as w

H, L, C = 15, 48, 5
X0, Y0 = 15, H // 2
MIN, MAX = -10, 26
NE = MAX - MIN
JOB = {}


@njit(cache=True)
def patches(pts, lim, idx, direction, pix, pm):
    patches = np.zeros((len(idx), H, L, C), np.uint8)
    part = 0
    for k, i in enumerate(idx):
        while lim[part + 1] <= i:
            part += 1
        x, y = pts[i]
        rx, ry, side = int(round(x)), int(round(y)), direction[k]
        for v in range(H):
            r = min(len(pm) - 1, max(0, ry + v - Y0))
            for u in range(L):
                c = min(pm.shape[1] - 1, max(0, rx + (u - X0) * side))
                for j in range(3):
                    patches[k, v, u, j] = pix[r, c, j]
                patches[k, v, u, 3] = pm[r, c]
        # Draw a soft 1 px prior in the crop. A cap of 128 neighbouring
        # segments on each side bounds work on dense horizontal sweeps.
        for step in (-1, 1):
            j = i
            for _ in range(128):
                b = j + step
                if b < lim[part] or b >= lim[part + 1]:
                    break
                xa = (pts[j, 0] - rx) * side + X0
                xb = (pts[b, 0] - rx) * side + X0
                ya, yb = pts[j, 1] - ry + Y0, pts[b, 1] - ry + Y0
                if ya < -2 or ya > H + 1:
                    break
                j = b
                if min(xa, xb) >= L + 1 or max(xa, xb) < -1:
                    continue
                size = max(1, int(np.ceil(max(abs(xb - xa), abs(yb - ya)) * 1.5)))
                for it in range(size + 1):
                    xx, yy = xa + (xb - xa) * it / size, ya + (yb - ya) * it / size
                    c, r = int(np.floor(xx)), int(np.floor(yy))
                    for v in range(max(0, r), min(r + 2, H)):
                        for u in range(max(0, c), min(c + 2, L)):
                            val = int(255 * (1.0 - abs(xx - u)) * (1.0 - abs(yy - v)))
                            patches[k, v, u, 4] = max(patches[k, v, u, 4], val)
    return patches


@njit(cache=True)
def label(pts, side, gt):
    # For each hypothetical advance of the tip by 1 px, measure support
    # from the annotated stroke and count samples brought within tolerance.
    out = np.zeros((len(pts), 3, NE), np.float32)
    g0 = 0
    for k in range(len(pts)):
        x, y = pts[k]
        while g0 < len(gt) and gt[g0, 1] < y - 6.0:
            g0 += 1
        maxreach = -999.0
        for i in range(g0, len(gt)):
            dx, dy = (gt[i, 0] - x) * side[k], gt[i, 1] - y
            if dy > 6.0:
                break
            if abs(dy) <= 4.0:
                m = dx - np.sqrt(max(0.0, 16.0 - dy * dy))
                q = int(np.floor(m)) - MIN
                if 0 <= q < NE:
                    out[k, 1, q] += 0.5
                if abs(dy) <= 2.75:
                    maxreach = max(maxreach, dx)
            if dx < MIN - 5 or dx > MAX + 5:
                continue
            center = int(np.floor(dx)) - MIN
            for j in range(max(center - 5, 0), min(center + 6, NE)):
                d = np.sqrt(dy**2 + (dx - (MIN + j + 0.5)) ** 2)
                out[k, 0, j] = max(out[k, 0, j], min(1.0, max(0.0, 4.5 - d)))
        for j in range(NE):
            out[k, 1, j] = min(1.0, out[k, 1, j])
            out[k, 2, j] = min(1.0, max(0.0, maxreach - (j + MIN) - 3.5))
    return out


def targets(key, pts, ix, side, slot):
    gt = w.metric._parse_curves(JOB["sol"].at[key, "curves"], ValueError, "truth")
    zones = dict(st.mu.zone_windows(np.array(json.loads(JOB["sol"].at[key, "zone"]), float)))
    parts = w.metric._Parts(gt)
    pair = JOB["pair"].get(key, {})
    out = np.full((len(ix), 3, NE), 255, np.uint8)
    pos = pts[ix]
    ys = (pos[:, 1] // w.W).astype(int) * w.W
    codes = ys * 1000 + slot
    order = codes.argsort(kind="stable")
    for rows in np.split(order, np.flatnonzero(np.diff(codes[order])) + 1):
        if len(rows) == 0:
            continue
        k = rows[0]
        ya = ys[k]
        gid = pair.get((ya, slot[k]), -1)
        if gid < 0:
            continue
        z = zones[ya]
        rows = rows[(pos[rows, 1] >= z[:, 1].min()) & (pos[rows, 1] <= z[:, 3].max())]
        rows = rows[np.argsort(pos[rows, 1])]
        g = w.metric._prepare_sampled([parts.curves[gid]], z).pts
        g = g[g[:, 1].argsort(kind="stable")]
        out[rows] = np.rint(254 * label(pos[rows], side[rows], g))
    return out


def one(key):
    dest = JOB["dest"] / key
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "index.npy").exists():
        return len(np.load(dest / "index.npy"))
    pts, sizes, sid = w.metric._flat(w.parse(JOB["pred"][key]))
    lim = np.r_[0, np.cumsum(sizes)]
    turn = tips.peaks(pts, lim)
    ix = np.flatnonzero(turn)
    side = turn[ix]
    if "sol" in JOB:
        slots = sid[np.searchsorted(lim, ix, side="right") - 1]
        y = targets(key, pts, ix, side, slots)
        np.save(dest / "y.npy", y)
    pm = st.PixelMap(key, st.JOB["files"]["probs"], (0, 0)).m
    with Image.open(st.JOB["paths"][key]) as scan:
        pix = np.asarray(scan.convert("RGB"))
    if pix.shape[:2] != pm.shape:
        raise ValueError(f"Map shape mismatch for {key}")
    data = patches(pts, lim, ix, side, pix, pm)
    np.save(dest / "x.npy", data)
    np.save(dest / "index.npy", np.stack((ix, side), 1))
    return len(ix)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("dest", type=Path)
    p.add_argument("--audit", default="d17_swap")
    p.add_argument("--jobs", type=int, default=24)
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    start = time.time()
    st.init("test" if a.test else "train")
    if not a.test:
        frame = pd.read_parquet(w.DATA / "audit" / a.audit / "pred.parquet")
        pairs = {key: dict(zip(zip(g.ya, g.pi), g.gi)) for key, g in frame.groupby("id")}
        JOB.update(sol=w.truth(), pair=pairs)
    pred = dict(w.read_zip(a.name, a.test))
    JOB.update(pred=pred, dest=a.dest)
    keys = sorted(pred, key=lambda k: -len(pred[k]))
    total = one(keys[len(keys) // 2])
    print(f"First well {total} peaks after {time.time() - start:.1f}s", flush=True)
    keys.pop(len(keys) // 2)
    with w.fork().Pool(a.jobs) as pool:
        for i, n in enumerate(pool.imap_unordered(one, keys, chunksize=1)):
            total += n
            if (i + 2) % 100 == 0:
                print(f"{i + 2} wells, {total} peaks after {time.time() - start:.1f}s", flush=True)
    print(f"Done {total} peaks in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
