"""Learn local breaks and ends from the current trace, ink, and other traces.

Each example covers one window for one curve. Labels use the official one-to-one
correspondence and retained samples. No zone or match information is a feature.
"""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from numba import njit
from PIL import Image
from scipy.spatial import cKDTree

import archive
import strips as st
import wells as w

STEP, L, R = 4, 400, 8
SPAN = 2 * R + 1
G, C = 48, 10
WIDTH = G + C * SPAN
JOB = {}


@njit(cache=True)
def traces(p, ends, slot, height, n):
    """Map the visible segments to their depths without extrapolating ends."""
    x = np.full((n, height), np.nan, np.float32)
    dx = np.zeros_like(x)
    size = np.zeros_like(x)
    end = np.zeros_like(x)
    for part, sid in enumerate(slot):
        a, b = ends[part : part + 2]
        for i in range(a, b - 1):
            xa, ya = p[i]
            xb, yb = p[i + 1]
            if yb <= ya:
                continue
            slope = (xb - xa) / (yb - ya)
            for y in range(max(0, int(np.ceil(ya))), min(height, int(np.ceil(yb)))):
                x[sid, y] = xa + slope * (y - ya)
                dx[sid, y] = slope
                size[sid, y] = yb - ya
                end[sid, y] = min(y - p[a, 1], p[b - 1, 1] - y)
    return x, dx, size, end


@njit(cache=True)
def fields(x, dx, size, end, bins, slots, img, prob, count, mode):
    out = np.zeros((len(bins), L, WIDTH), np.uint8)
    h, width = prob.shape
    for a in range(len(bins)):
        s = slots[a]
        y0 = bins[a] * 1600
        n = max(0, min(h - y0, 1600))
        total = occupied = 0
        for t in range(n):
            if np.isfinite(x[s, y0 + t]):
                occupied += 1
                total += min(25.0, abs(dx[s, y0 + t]))
        for t in range(L):
            y = y0 + t * STEP + 2
            if y >= h or not np.isfinite(x[s, y]):
                continue
            xc = x[s, y]
            mid = int(round(xc))
            f = out[a, t]
            f[0] = 255
            f[1] = mode
            f[2] = st.cap(127.5 + 240 * (xc - mid))
            f[3] = st.cap(127.5 + 73 * dx[s, y])
            for k, d in enumerate((-112, -48, -20, -8, -3, -1, 1, 3, 8, 20, 48, 112)):
                other = min(h - 1, max(0, y + d))
                if np.isfinite(x[s, other]) and y0 <= other < y0 + 1600:
                    f[4 + k] = st.cap(127.5 + 53 * (x[s, other] - xc) / abs(d) ** 0.55)
                else:
                    f[4 + k] = 128
            f[16] = st.cap(178 * abs(dx[s, y]))
            f[17] = st.cap(30 * np.log1p(abs(dx[s, y]) * 6))
            f[18] = st.cap(61 * np.log1p(size[s, y]))
            f[19] = st.cap(40 * np.log1p(max(0.0, end[s, y])))
            f[20] = st.cap(255 * occupied / 1600)
            f[21] = st.cap(97 * np.log1p(total / max(occupied, 1)))
            f[22] = st.cap(4 * min(t, L - 1 - t))
            nearest = 5000.0
            near = others = 0
            for b in range(len(slots)):
                if bins[b] != bins[a] or s == slots[b]:
                    continue
                xx = x[slots[b], y]
                if not np.isfinite(xx):
                    continue
                others += 1
                dist = abs(xx - xc)
                nearest = min(nearest, dist)
                near += dist < 36
                if dist <= 11:
                    for j in range(SPAN):
                        pos = G + 9 * SPAN + j
                        f[pos] = st.cap(
                            f[pos] + 164 * max(0.0, 1 - abs(xx - mid + R - j) / 3.0)
                        )
            f[23] = st.cap(39 * np.log1p(nearest))
            f[24] = st.cap(32 * near)
            f[25] = st.cap(20 * others)
            for j, span in enumerate((6, 20, 44, 88, 156)):
                lo = max(y0, y - span)
                hi = min(y0 + n - 1, y + span)
                sy = sx = sxx = syy = sxy = peak = covered = runs = sl = 0.0
                for v in range(lo, hi + 1, 1 if span <= 44 else 3):
                    if np.isfinite(x[s, v]):
                        u = x[s, v] - xc
                        sy += v - y
                        sx += u
                        sxx += u * u
                        syy += (v - y) ** 2
                        sxy += u * (v - y)
                        peak = max(peak, abs(u))
                        sl += min(6.0, abs(dx[s, v]))
                        runs += 1 / max(1.0, size[s, v])
                        covered += 1
                z = max(covered, 1.0)
                vx = max(0.0, sxx - sx * sx / z)
                vy = max(1.0e-5, syy - sy * sy / z)
                var = max(0.0, (vx - (sxy - sx * sy / z) ** 2 / vy) / z)
                f[26 + j] = st.cap(58 * np.log1p(3 * np.sqrt(var)))
                f[31 + j] = st.cap(44 * np.log1p(peak))
                f[36 + j] = st.cap(94 * np.log1p(4 * sl / z))
                f[41 + j] = st.cap(255 * runs / z)
            f[46] = st.cap(130 * max(0, min(xc, width - 1 - xc)) / 50)
            f[47] = st.cap(4 * min(y, h - y - 1))
            for j in range(SPAN):
                col = mid + j - R
                if col < 0 or col >= width:
                    continue
                start = G + j
                r = g = b = pm = ct = 0.0
                for k in range(4):
                    v = min(h - 1, y - 2 + k)
                    r += img[v, col, 0]
                    g += img[v, col, 1]
                    b += img[v, col, 2]
                    f[start + k * SPAN] = min(
                        img[v, col, 0], img[v, col, 1], img[v, col, 2]
                    )
                    pm += prob[v, col]
                    ct += count[v, col]
                f[start + 4 * SPAN] = round(r * 0.25)
                f[start + 5 * SPAN] = round(g * 0.25)
                f[start + 6 * SPAN] = round(b * 0.25)
                f[start + 7 * SPAN] = round(pm * 0.25)
                f[start + 8 * SPAN] = st.cap(ct * 20)
    return out


def targets(key, curves, meta):
    gt, zone = archive.load(JOB["args"].truth, key, True)
    gp = w.metric._Parts(gt)
    pp = w.metric._Parts(curves)
    zones = dict(st.mu.zone_windows(zone))
    pairs = JOB["pairs"].get(key, {})
    lab = np.zeros((len(meta), L, 8), np.uint8)
    for i, (window, slot) in enumerate(meta):
        ya = window * w.W
        gid = pairs.get((ya, slot), -2)
        if gid == -2:
            continue
        z = zones[ya]
        p = w.metric._clip_window(pp.curves[slot], z)
        timebin = np.clip(((p[:, 1] - ya) / STEP).astype(int), 0, L - 1)
        den = np.bincount(timebin, minlength=L)
        lab[i, :, 0] = np.minimum(den, 255)
        if gid < 0:
            continue
        g = w.metric._clip_window(gp.curves[gid], z)
        if not len(g):
            raise ValueError("Lost paired curve")
        lab[i, :, 1] = 255
        center = ya + STEP * np.arange(L) + 2
        lo, hi = g[:, 1].min(), g[:, 1].max()
        outside = (center < lo - 2) | (center > hi + 2)
        gy = np.sort(g[:, 1])
        gap = np.searchsorted(gy, center + 2.5) == np.searchsorted(gy, center - 2.5)
        lab[i, :, 2] = (gap & ~outside) * 255
        lab[i, :, 3] = (gap & outside) * 255
        lab[i, :, 4] = gap * 255
        dist = cKDTree(g, compact_nodes=False, balanced_tree=False).query(
            p, distance_upper_bound=16.1
        )[0]
        for j, radius in enumerate((4, 9, 16)):
            lab[i, :, 5 + j] = np.rint(
                255
                * np.bincount(timebin, weights=dist > radius, minlength=L)
                / np.maximum(den, 1)
            )
    return lab


def one(key):
    a = JOB["args"]
    dest = a.dest / key
    if (dest / "meta.npy").is_file():
        return len(np.load(dest / "meta.npy"))
    dest.mkdir(exist_ok=True, parents=True)
    curves = archive.load(a.source, key)
    with Image.open(st.JOB["paths"][key]) as pic:
        img = np.asarray(pic.convert("RGB"))
    p, n, s = w.metric._flat(curves)
    x, dx, size, end = traces(p, np.r_[0, np.cumsum(n)], s, len(img), len(curves))
    bins, slots = st.blocks(x)
    meta = np.column_stack((bins, slots))
    files = st.JOB["files"]
    prob, cnt = [st.PixelMap(key, files[k], (0, 0)).m for k in ("probs", "cnt")]
    if prob.shape != img.shape[:2] or cnt.shape != prob.shape:
        raise ValueError("Inconsistent image positions")
    mode = {"1": 0, "P": 85, "L": 85, "RGB": 170, "RGBA": 255}[st.JOB["modes"][key]]
    data = fields(x, dx, size, end, bins, slots, img, prob, cnt, mode)
    if key in JOB["train"]:
        np.save(dest / "target.npy", targets(key, curves, meta))
    np.save(dest / "input.npy", data)
    np.save(dest / "meta.npy", meta)
    return len(meta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--jobs", type=int, default=24)
    p.add_argument("--limit", type=int)
    train = p.add_mutually_exclusive_group()
    train.add_argument("--truth", type=Path)
    train.add_argument("--test", action="store_true")
    p.add_argument("--audit", type=Path, default=w.DATA / "audit/d19_start")
    a = p.parse_args()
    t = time.monotonic()
    st.init("test" if a.test else "train")
    keys = sorted(
        archive.ids(a.source), key=lambda k: -(a.source / (k + ".npz")).stat().st_size
    )[: a.limit]
    JOB.update(args=a, train=set())
    if a.truth:
        dev = set(archive.development(a.source))
        audit = pd.read_parquet(a.audit / "pred.parquet")
        JOB.update(
            train=dev,
            pairs={
                k: dict(zip(zip(g.ya, g.pi), g.gi))
                for k, g in audit.groupby("id")
                if k in dev
            },
        )
    total = one(keys.pop())
    print(f"Compiled with first well in {time.monotonic() - t:.1f}s")
    with w.fork().Pool(a.jobs) as pool:
        for i, n in enumerate(pool.imap_unordered(one, keys, chunksize=1), 2):
            total += n
            if i % 100 == 0 or i == len(keys) + 1:
                print(f"{i} wells {total} profiles after {time.monotonic() - t:.1f}s")


if __name__ == "__main__":
    main()
