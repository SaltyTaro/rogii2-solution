"""Build colour profiles around close traces in the final aligned output."""

import argparse
import json
from pathlib import Path
import time

from numba import njit
import numpy as np
import pandas as pd

import bundle
import dense
import groups
import reconcile
import strips as st
import wells as w


JOB = {}
PALETTE = dense.palette()
L = w.W // 2
N_FEATURES = st.GLOBAL + st.SPAN * 12


@njit(cache=True)
def sample(x, ix, center, image, net, conf, out):
    # Each curve gets a conditional ink histogram over the complete window.
    # The other curves provide a comparison histogram. This separates the
    # curve's colour from that of the background grid or a crossing trace.
    r, span = st.RADIUS, st.SPAN
    baseline = np.zeros(125)
    own = np.zeros((len(x), 125))
    for i in range(len(x)):
        for t in range(L):
            if not np.isfinite(x[i, t]):
                continue
            a = x[i, t] - center[t] + groups.HALF
            for px in range(max(0, int(a) - 2), min(groups.WD, int(a) + 4)):
                s = max(0.0, 1.0 - abs(px - a) / 3.0)
                for row in range(2):
                    c = image[t, px, row]
                    own[i, c] += s
                    baseline[c] += s
    for i in range(len(x)):
        style = np.zeros(125)
        for c in range(125):
            rgb = PALETTE[c]
            if rgb[0] == rgb[1] == rgb[2] and rgb[0] > 0:
                continue
            style[c] = min(1.0, (own[i, c] / (baseline[c] + 15.0)) ** 0.8 * 1.6)
        strength = conf[i].mean()
        for t in range(L):
            v = x[i, t]
            if not np.isfinite(v):
                continue
            start = int(round(v))
            f = out[ix[i], t]
            f[0] = 255
            f[1] = st.cap(128 + 240 * (v - start))
            for j, d in enumerate((-4, -1, 1, 4)):
                tt = min(L - 1, max(0, t + d))
                f[2 + j] = st.cap(128 + 13 * (x[i, tt] - v)) if np.isfinite(x[i, tt]) else 128
            f[6] = st.cap(len(x) * 28)
            f[7] = st.cap(255 * conf[i, t])
            f[8] = st.cap(255 * strength)
            f[9] = st.cap(255 * style.max())
            f[10] = 255
            f[11] = st.cap(16 * abs(net[i, t] - v))
            for j in range(span):
                u = start + j - r
                col = u - center[t] + groups.HALF
                if col < 0 or col >= groups.WD:
                    continue
                loc = st.GLOBAL + j
                c = image[t, col, 1]
                a, b = image[t, col, 0], image[min(t + 1, L - 1), col, 0]
                for k in range(3):
                    f[loc + k * span] = PALETTE[c, k]
                    f[loc + (k + 3) * span] = (int(PALETTE[a, k]) + int(PALETTE[b, k])) // 2
                f[loc + 6 * span] = st.cap(255 * style[c])
                f[loc + 7 * span] = st.cap(127.5 * (style[a] + style[b]))
                f[loc + 8 * span] = st.cap(255 * np.exp(-(((net[i, t] - u) / 3.0) ** 2)))
                f[loc + 9 * span] = st.cap(conf[i, t] * f[loc + 8 * span])
                f[loc + 10 * span] = st.cap(255 * np.exp(-(((net[i, t] - u) / 8.0) ** 2)))
            for h in range(len(x)):
                if h == i or not np.isfinite(x[h, t]):
                    continue
                offset = x[h, t] - start + r
                for j in range(max(0, int(offset) - 2), min(span, int(offset) + 4)):
                    off = st.GLOBAL + 11 * span + j
                    f[off] = st.cap(f[off] + 130 * max(0.0, 1.0 - abs(offset - j) * 0.4))


@njit(cache=True)
def distance(x, ya, points, lo, hi):
    out = np.full((L, st.NT), 255, np.uint8)
    dist = np.full((L, st.NT), 256.0, np.float32)
    for gx, gy in points:
        t = int((gy - ya) / 2)
        for row in range(max(0, t - 5), min(L, t + 6)):
            if not np.isfinite(x[row]):
                continue
            d = gx - round(x[row])
            if abs(d) > st.SEARCH + 10:
                continue
            vy = (gy - ya - 2 * row) ** 2
            for j in range(st.NT):
                dist[row, j] = min(dist[row, j], (d + st.SEARCH - j) ** 2 + vy)
    for row in range(L):
        if lo <= ya + 2 * row <= hi and np.isfinite(x[row]):
            for j in range(st.NT):
                out[row, j] = min(254, round(np.sqrt(dist[row, j]) * 16.0))
    return out


def labels(key, meta, positions):
    sol = JOB["truth"]
    parts = w.metric._Parts(w.metric._parse_curves(sol.at[key, "curves"], ValueError, key))
    zones = dict(st.mu.zone_windows(np.array(json.loads(sol.at[key, "zone"]), float)))
    pair = JOB["pairs"].get(key, {})
    out = np.full((len(meta), L, st.NT), 255, np.uint8)
    for i, (window, slot) in enumerate(meta):
        ya = window * w.W
        m = pair.get((ya, slot), -1)
        if m < 0:
            continue
        z = zones[ya]
        pts = w.metric._prepare_sampled([parts.curves[m]], z).pts
        out[i] = distance(positions[i], ya, pts, z[:, 1].min(), z[:, 3].max())
    return out


def make(key):
    a = JOB["args"]
    profiles = reconcile.profiles(key, a)
    if profiles is None:
        return 0
    meta, net, conf = profiles
    tag = "test" if a.test else "validation"
    with np.load(a.root / "group" / tag / (key + ".npz")) as g:
        slots, starts = g["slots"], g["info"][:, 0].astype(int) // w.W
    with np.load(a.root / "high" / tag / (key + ".npz")) as g:
        centers = g["center"]
    img = np.load(a.root / "high" / tag / (key + ".npy"), mmap_mode="r")
    raster = bundle.info(w.parse(JOB["pred"][key]))[-1]
    yy = meta[:, :1] * w.W + np.arange(L)[None, :] * 2
    x = raster[meta[:, 1:2], yy.clip(max=raster.shape[1] - 1)]
    x[yy >= raster.shape[1]] = np.nan
    indices = {(k, s): i for i, (k, s) in enumerate(meta)}
    rows = np.zeros((len(meta), L, N_FEATURES), np.uint8)
    visited = np.zeros(len(meta), int)
    for i, (ids, win) in enumerate(zip(slots, starts)):
        ix = [indices[(win, s)] for s in ids if (win, s) in indices]
        if not ix:
            continue
        ix = np.asarray(ix, int)
        sample(x[ix], ix, centers[i], img[i], net[ix], conf[ix], rows)
        visited[ix] += 1
    if not (visited == 1).all():
        raise ValueError("Missing or repeated trace in group")
    folder = a.out / key
    folder.mkdir(parents=True, exist_ok=True)
    if not a.test and not a.features_only:
        np.save(folder / "distance.npy", labels(key, meta, x))
    np.save(folder / "input.npy", rows)
    np.save(folder / "meta.npy", meta)
    return len(meta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("root", type=Path)
    p.add_argument("views", type=Path)
    p.add_argument("family", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--test", action="store_true")
    p.add_argument("--features-only", action="store_true", help="Skip loading and computing training targets")
    p.add_argument("--audit", default="d17_align")
    p.add_argument("--jobs", type=int, default=16)
    a = p.parse_args()
    a.offsets = [0]
    t = time.time()
    frame = pd.read_csv(a.family, dtype={"id": str})
    tag = "test" if a.test else "validation"
    keys = set(frame.loc[(frame.tag == tag) & (frame.windows >= 4) & (frame.p7 + frame.p8 > 0.5), "id"])
    if not a.test and not a.features_only:
        audit = pd.read_parquet(w.DATA / "audit" / a.audit / "pred.parquet")
        pairs = {k: dict(zip(zip(g.ya, g.pi), g.gi)) for k, g in audit.groupby("id")}
        JOB.update(truth=w.truth(), pairs=pairs)
    pred = {k: c for k, c in w.read_zip(a.name, a.test) if k in keys}
    if set(pred) != keys:
        raise ValueError("Missing well")
    JOB.update(args=a, pred=pred)
    ids = sorted(keys, key=lambda k: -len(pred[k]))
    counts = [make(ids.pop())]
    print(f"Loaded in {time.time() - t:.1f}s", flush=True)
    with w.fork().Pool(a.jobs) as pool:
        counts.extend(pool.map(make, ids, chunksize=1))
    print(f"{sum(counts)} traces in {np.count_nonzero(counts)} wells, {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()
