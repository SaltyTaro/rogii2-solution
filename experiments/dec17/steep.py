"""Cross-sections at vertices where a trace runs nearly horizontally.

The sampling axis here is y. The held-out solution is only used to construct
the distance targets of training examples, after all features are complete.
"""

import argparse
import json
from pathlib import Path
import time

from numba import njit
import numpy as np
import pandas as pd
from PIL import Image

import strips as st
import wells as w
import across


JOB = {}


def vertices(pts, lim):
    dx, dy = np.abs(np.diff(pts, axis=0)).T
    steep = (dx >= 1.0) & (dx >= dy * 0.8)
    valid = np.r_[steep, False] | np.r_[False, steep]
    valid[lim[:-1]] = False
    valid[lim[1:] - 1] = False
    y = pts[:, 1]
    start = np.floor(y / w.W) * w.W
    valid &= (y >= start + 9) & (y <= start + w.W - 9)
    first = np.repeat(y[lim[:-1]], np.diff(lim))
    last = np.repeat(y[lim[1:] - 1], np.diff(lim))
    valid &= np.minimum(last, start + w.W) - np.maximum(first, start) >= 80.0
    return np.flatnonzero(valid)


@njit(cache=True)
def features(pts, lim, ix, pm, pix, mode):
    out = np.zeros((len(ix), st.NF), np.uint8)
    part = 0
    for k in range(len(ix)):
        i = ix[k]
        while lim[part + 1] <= i:
            part += 1
        x, y = pts[i]
        c, r = int(round(x)), int(round(y))
        f = out[k]
        f[0] = 255
        f[1] = st.cap(128 + 240 * (y - r))
        orient = 1 if pts[i + 1, 0] >= pts[i - 1, 0] else -1
        for channel in range(4):
            jump = (-2, -1, 1, 2)[channel]
            j = min(lim[part + 1] - 1, max(lim[part], i + jump))
            f[2 + channel] = st.cap(128 + 18 * (pts[j, 1] - y))
            f[6 + channel] = st.cap(128 + 5 * orient * (pts[j, 0] - x))
        f[10] = mode
        f[11] = st.cap(128 + 240 * orient * (x - c))
        for j in range(st.SPAN):
            v = r + j - st.RADIUS
            if v < 0 or v >= len(pm):
                continue
            col = min(pm.shape[1] - 1, max(0, c))
            f[st.GLOBAL + j] = 255 - min(pix[v, col, 0], pix[v, col, 1], pix[v, col, 2])
            f[st.GLOBAL + st.SPAN + j] = pm[v, col]
            for channel in range(2):
                u = min(pm.shape[1] - 1, max(0, c + (-4 if channel == 0 else 4) * orient))
                f[st.GLOBAL + (channel + 2) * st.SPAN + j] = pm[v, u]
            f[st.GLOBAL + 4 * st.SPAN + j] = max(pix[v, col, 0], pix[v, col, 1], pix[v, col, 2]) - min(
                pix[v, col, 0], pix[v, col, 1], pix[v, col, 2]
            )
        # Existing strokes near this cross-section, including return strokes.
        for j in range(max(lim[part], i - 24), min(lim[part + 1] - 1, i + 24)):
            a, b = pts[j]
            u, v = pts[j + 1]
            if (
                min(a, u) > x + 1
                or max(a, u) < x - 1
                or max(b, v) < r - st.RADIUS
                or min(b, v) > r + st.RADIUS
            ):
                continue
            t = 0.0 if a == u else min(1.0, max(0.0, (x - a) / (u - a)))
            center = b + (v - b) * t - r + st.RADIUS
            for h in range(max(0, int(np.floor(center)) - 1), min(st.SPAN, int(np.floor(center)) + 3)):
                val = st.cap(255 - 140 * abs(center - h))
                off = st.GLOBAL + 5 * st.SPAN + h
                f[off] = max(f[off], val)
    return out


@njit(cache=True)
def labels(points, gt, lo, hi):
    out = np.full((len(points), st.NT), 255, np.uint8)
    g0 = 0
    for i in range(len(points)):
        x, y = points[i]
        r = int(round(y))
        if y < lo or y > hi:
            continue
        while g0 < len(gt) and gt[g0, 1] < r - st.SEARCH - 10:
            g0 += 1
        d2 = np.full(st.NT, 256.0, np.float32)
        for k in range(g0, len(gt)):
            dx, dy = gt[k, 0] - x, gt[k, 1] - r
            if dy > st.SEARCH + 10:
                break
            if abs(dx) > 12:
                continue
            for j in range(st.NT):
                d2[j] = min(d2[j], dx**2 + (dy - (j - st.SEARCH)) ** 2)
        for j in range(st.NT):
            out[i, j] = min(254, int(round(np.sqrt(d2[j]) * 16)))
    return out


def targets(key, points, slot, norm=None):
    sol = JOB["gt"]
    gt = w.metric._Parts(w.metric._parse_curves(sol.at[key, "curves"], ValueError, key))
    zones = dict(st.mu.zone_windows(np.asarray(json.loads(sol.at[key, "zone"]), float)))
    pairs = JOB["pair"].get(key, {})
    ya = (points[:, 1] // w.W).astype(int) * w.W
    code = ya * 1000 + slot
    order = code.argsort(kind="stable")
    out = np.full((len(points), st.NT), 255, np.uint8)
    for rows in np.split(order, np.flatnonzero(np.diff(code[order])) + 1):
        if not len(rows):
            continue
        i = rows[0]
        gid = pairs.get((ya[i], slot[i]), -1)
        if gid < 0:
            continue
        z = zones[ya[i]]
        true = w.metric._prepare_sampled([gt.curves[gid]], z).pts
        rows = rows[np.argsort(points[rows, 1])]
        data = true[np.argsort(true[:, 1])], z[:, 1].min(), z[:, 3].max()
        if norm is not None:
            out[rows] = across.labels(points[rows], norm[rows], *data)
        else:
            out[rows] = labels(points[rows], *data)
    return out


def pad(data, value):
    total = ((len(data) + st.L - 1) // st.L) * st.L
    return np.pad(data, ((0, total - len(data)), (0, 0)), constant_values=value).reshape(
        -1, st.L, data.shape[-1]
    )


def make(key, cell):
    c = w.parse(cell)
    pts, lengths, sid = w.metric._flat(c)
    lim = np.r_[0, np.cumsum(lengths)]
    ix = across.vertices(pts, lim) if JOB["normal"] else vertices(pts, lim)
    pm = st.PixelMap(key, st.JOB["files"]["probs"], (0, 0)).m
    with Image.open(st.JOB["paths"][key]) as im:
        pix = np.asarray(im.convert("RGB"))
    if pm.shape != pix.shape[:2]:
        raise ValueError(key)
    mode = {"1": 0, "P": 85, "L": 85, "RGB": 170, "RGBA": 255}[st.JOB["modes"][key]]
    if JOB["normal"]:
        f = across.features(pts, lim, ix, across.normals(pts, ix), pm, pix, mode)
    else:
        f = features(pts, lim, ix, pm, pix, mode)
    return pts, sid, lim, ix, pad(f, 0)


def extract(key):
    dest = JOB["dest"] / key
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "meta.npy").is_file():
        return len(np.load(dest / "meta.npy"))
    pts, sid, lim, ix, x = make(key, JOB["pred"][key])
    if "gt" in JOB:
        q = np.repeat(sid, np.diff(lim))[ix]
        norm = across.normals(pts, ix) if JOB["normal"] else None
        np.save(dest / "distance.npy", pad(targets(key, pts[ix], q, norm), 255))
    np.save(dest / "input.npy", x)
    np.save(dest / "meta.npy", ix.astype(np.int32))
    return len(ix)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=22)
    p.add_argument("--audit", default="d17_swap")
    p.add_argument("--test", action="store_true")
    p.add_argument("--normal", action="store_true")
    a = p.parse_args()
    start = time.time()
    st.init("test" if a.test else "train")
    pred = dict(w.read_zip(a.name, a.test))
    if not a.test:
        df = pd.read_parquet(w.DATA / "audit" / a.audit / "pred.parquet")
        pairs = {k: dict(zip(zip(g.ya, g.pi), g.gi)) for k, g in df.groupby("id")}
        JOB.update(gt=w.truth(), pair=pairs)
    JOB.update(dest=a.out, pred=pred, normal=a.normal)
    jobs = sorted(pred, key=lambda k: -len(pred[k]))
    total = extract(jobs[-1])
    print(f"Initial {total} rows in {time.time() - start:.1f}s", flush=True)
    with w.fork().Pool(a.jobs) as pool:
        for k, n in enumerate(pool.imap_unordered(extract, jobs[:-1], chunksize=1)):
            total += n
            if (k + 2) % 50 == 0:
                print(f"{k + 2} wells, {total} vertices, {time.time() - start:.1f}s", flush=True)
    print(f"Done {total} vertices in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
