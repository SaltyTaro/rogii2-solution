"""Estimate how far both sides of a sharp reversal reach.

Measure coverage along the arms themselves. A reference sample can be covered
by several arms of the same curve. It gives no extra recall when another
nearby arm still covers it.
"""

import argparse
from pathlib import Path
import time

from numba import njit
import numpy as np
import pandas as pd
from PIL import Image

import apices
import archive
import contours
import history
import peak_apply
import strips as st
import tips
import wells as w

LEFT, RIGHT = -64, 96
N = (RIGHT - LEFT) // 2
H, C, G = 13, 8, 16
WIDTH = H * C + G
JOB = {}


def selected(p, lim):
    use = contours.selected(p, lim)
    signs = tips.peaks(p, lim, 5.0, 6.0)
    ix = use[signs[use] != 0]
    return ix, signs[ix]


@njit(cache=True)
def arms(p, lim, ix, sign):
    # The first intersection of each arm with each lateral coordinate.
    ends = np.zeros((len(ix), 2), np.float32)
    height = np.full((len(ix), N, 2), np.nan, np.float32)
    part = 0
    for t, i in enumerate(ix):
        while lim[part + 1] <= i:
            part += 1
        x, y = p[i]
        s = sign[t]
        for side, step in enumerate((-1, 1)):
            j = i
            while lim[part] <= j + step < lim[part + 1]:
                a, b = p[j]
                c, d = p[j + step]
                j += step
                u, v = s * (x - a), s * (x - c)
                if abs(y - b) > 12 or v < u - 2.5 or v < -0.01:
                    break
                if v <= u:
                    continue
                # For training, use one sample at the centre of each 2-pixel bin.
                for m in range(max(0, int(u / 2)), min(-LEFT // 2, int(v / 2) + 1)):
                    dist = 2 * m + 1
                    k = -LEFT // 2 - 1 - m
                    if u <= dist <= v and not np.isfinite(height[t, k, side]):
                        height[t, k, side] = b + (dist - u) * (d - b) / (v - u) - y
                if abs(y - d) <= 5.0:
                    ends[t, side] = max(ends[t, side], v)
                elif abs(y - b) < 5.0 and abs(d - b) > 0.00001:
                    ends[t, side] = max(
                        ends[t, side], u + (5.0 - abs(y - b)) * (v - u) / abs(d - b)
                    )
                if v > -LEFT + 2:
                    break
    return ends, height


@njit(cache=True)
def fields(p, lim, slots, ix, sign, ends, height, pix, prob, cnt, mask, mode):
    data = np.zeros((len(ix), N, WIDTH), np.uint8)
    part = 0
    h, wd = prob.shape
    for i, vertex in enumerate(ix):
        while lim[part + 1] <= vertex:
            part += 1
        idx = slots[part] + 1
        x, y = p[vertex]
        s = sign[i]
        for j in range(N):
            z = LEFT + 2 * j + 1
            row = data[i, j]
            cx = int(np.floor(x + s * z))
            cy = int(round(y))
            row[0] = 255 if z < 0 else 0
            row[1] = st.cap(127.5 + 1.5 * z)
            row[2] = st.cap(127.5 + 240 * (x + s * z - cx - 0.5) * s)
            row[3] = st.cap(127.5 + 240 * (y - cy))
            row[4] = mode
            row[5] = st.cap(20 * np.log1p(min(y % 1600, 1600 - y % 1600)))
            for d in range(2):
                v = height[i, j, d]
                row[6 + 5 * d] = st.cap(127.5 + 13 * v) if np.isfinite(v) else 128
                row[7 + 5 * d] = 255 if np.isfinite(v) else 0
                row[8 + 5 * d] = st.cap(ends[i, d] * 4)
                row[9 + 5 * d] = st.cap(128 + 12 * (z + ends[i, d]))
                prev = vertex + 2 * d - 1
                row[10 + 5 * d] = st.cap(77 * np.log1p(abs(p[prev, 1] - y)))
            for a in range(H):
                k = G + C * a
                yy = cy + (a - H // 2) * 2
                r = g = b = pr = cn = 0.0
                dark = 255
                for jx in (cx, cx + 1):
                    col = max(0, min(wd - 1, jx))
                    for dy in (-1, 0, 1):
                        u = max(0, min(h - 1, yy + dy))
                        v = 2 if dy == 0 else 1
                        r += pix[u, col, 0] * v
                        g += pix[u, col, 1] * v
                        b += pix[u, col, 2] * v
                        dark = min(dark, pix[u, col, 0], pix[u, col, 1], pix[u, col, 2])
                        pr += prob[u, col] * v
                        cn += cnt[u, col] * v
                        if mask[u, col]:
                            off = k + (6 if mask[u, col] == idx else 7)
                            row[off] = max(row[off], 255 - 100 * abs(dy))
                row[k] = round(r / 8)
                row[k + 1] = round(g / 8)
                row[k + 2] = round(b / 8)
                row[k + 3] = dark
                row[k + 4] = round(pr / 8)
                row[k + 5] = st.cap(10 * cn)
    return data


@njit(cache=True)
def response(q, sign, arm, gt, support):
    out = np.zeros((len(q), N, 6), np.float32)
    start = 0
    for i in range(len(q)):
        x, y = q[i]
        s = sign[i]
        while start < len(gt) and gt[start, 1] < y - 13.0:
            start += 1
        hit = np.zeros((N, 2), np.float32)
        for j in range(start, len(gt)):
            dy = gt[j, 1] - y
            if dy > 13:
                break
            dx = s * (gt[j, 0] - x)
            if dx < LEFT - 7 or dx > RIGHT + 7:
                continue
            if abs(dy) <= 4.0:
                reach = dx - np.sqrt(max(0.0, 16.0 - dy * dy))
                covered = support[j, 0] <= support[j, 1]
                if covered:
                    least = support[j, 0] - x if s == 1 else x - support[j, 1]
                else:
                    least = 1.0e6
                # Marginal recall along a horizontal extension, or the last
                # possible support left after both arms are shortened.
                if not covered and reach > 0:
                    k = int(np.floor((reach - LEFT) / 2))
                    if 0 <= k < N:
                        out[i, k, 1] = min(1.0, out[i, k, 1] + 0.25)
                if covered and least <= 1.5:
                    end = min(least, reach)
                    k = int(np.floor((end - LEFT) / 2))
                    if 0 <= k < -LEFT // 2:
                        out[i, k, 1] = min(1.0, out[i, k, 1] + 0.25)
                k = int(np.floor((reach - LEFT) / 2))
                if 0 <= k < N:
                    out[i, k, 2] = min(1.0, out[i, k, 2] + 0.25)
            pos = int((dx - LEFT) / 2)
            for k in range(max(0, pos - 3), min(N, pos + 4)):
                d = dx - (k * 2 + LEFT + 1)
                dist = np.sqrt(d * d + dy * dy)
                out[i, k, 3] = max(out[i, k, 3], min(1.0, 4.7 - dist))
                out[i, k, 4] = max(out[i, k, 4], np.exp(-0.5 * (dist / 1.7) ** 2))
                for side in range(2):
                    h = arm[i, k, side]
                    if not np.isfinite(h):
                        h = 0.0
                    r = np.sqrt(d * d + (h - dy) ** 2)
                    hit[k, side] = max(hit[k, side], min(1.0, 4.6 - r))
                if abs(dy) < 8.25:
                    out[i, k, 5] = max(out[i, k, 5], min(1.0, 4.5 - abs(d)))
        for k in range(N):
            out[i, k, 0] = 0.5 * (hit[k, 0] + hit[k, 1])
    return out


def labels(key, curves, pts, slots, sign, height):
    truth, zones = archive.load(JOB["args"].truth, key, True)
    g = w.metric._Parts(truth)
    p = w.metric._Parts(curves)
    zs = dict(st.mu.zone_windows(zones))
    pairs = JOB["pairs"].get(key, {})
    y = np.full((len(pts), N, 6), 255, np.uint8)
    codes = (pts[:, 1] // w.W).astype(int) * 1000 + slots
    order = codes.argsort(kind="stable")
    for ix in np.split(order, np.flatnonzero(np.diff(codes[order])) + 1):
        if not len(ix):
            continue
        win, slot = divmod(codes[ix[0]], 1000)
        ya = win * w.W
        gid = pairs.get((ya, slot), -1)
        if gid < 0:
            continue
        z = zs[ya]
        cx, cy = pts[ix].T
        valid = np.zeros(len(ix), bool)
        for x0, y0, x1, y1 in z:
            valid |= (cx >= x0 + 15) & (cx <= x1 - 15) & (cy >= y0 + 5) & (cy <= y1 - 5)
        ix = ix[valid]
        if not len(ix):
            continue
        ix = ix[pts[ix, 1].argsort(kind="stable")]
        pp = w.metric._clip_window(p.curves[slot], z)
        gt = w.metric._clip_window(g.curves[gid], z)
        gt, pp = gt[gt[:, 1].argsort()], pp[pp[:, 1].argsort()]
        cover = apices.support(gt, pp)
        y[ix] = np.rint(254 * response(pts[ix], sign[ix], height[ix], gt, cover))
    return y


def one(key):
    a = JOB["args"]
    d = a.dest / key
    d.mkdir(exist_ok=True, parents=True)
    if (d / "meta.npy").exists():
        return len(np.load(d / "meta.npy"))
    curves = archive.load(a.source, key)
    pts, n, slots = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    ix, sign = selected(pts, lim)
    ends, h = arms(pts, lim, ix, sign)
    if key in JOB["train"]:
        owners = slots[np.searchsorted(lim, ix, "right") - 1]
        y = labels(key, curves, pts[ix], owners, sign, h)
        np.save(d / "target.npy", y)
    if len(ix):
        use = peak_apply.reliable(pts, lim, ix, key, a.test)
        prob, cnt = [
            st.PixelMap(key, st.JOB["files"][k], (0, 0)).m for k in ("probs", "cnt")
        ]
        with Image.open(st.JOB["paths"][key]) as im:
            pix = np.asarray(im.convert("RGB"))
        mask = history.ownership(pts, lim, slots, *prob.shape)
        if pix.shape[:2] != prob.shape or cnt.shape != prob.shape:
            raise ValueError("Bad input map")
        mode = {"1": 0, "L": 85, "P": 85, "RGB": 170, "RGBA": 255}[st.JOB["modes"][key]]
        x = fields(pts, lim, slots, ix, sign, ends, h, pix, prob, cnt, mask, mode)
    else:
        x = np.empty((0, N, WIDTH), np.uint8)
        use = np.empty(0, bool)
    np.save(d / "input.npy", x)
    np.save(d / "meta.npy", np.column_stack((ix, sign, use, ends)))
    return len(ix)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--jobs", type=int, default=20)
    p.add_argument("--shard", type=int, nargs=2, default=(0, 1))
    p.add_argument("--audit", type=Path, default=w.DATA / "audit/d19_start")
    s = p.add_mutually_exclusive_group()
    s.add_argument("--test", action="store_true")
    s.add_argument("--truth", type=Path)
    a = p.parse_args()
    st.init("test" if a.test else "train")
    t = time.monotonic()
    i, n = a.shard
    if not 0 <= i < n or (n > 1 and not a.test):
        p.error("Sharding is for test wells only")
    keys = archive.ids(a.source)[i::n]
    JOB.update(args=a, train=set())
    if a.truth:
        dev = set(archive.development(a.source))
        audit = pd.read_parquet(a.audit / "pred.parquet")
        pairs = {
            k: dict(zip(zip(g.ya, g.pi), g.gi))
            for k, g in audit.groupby("id")
            if k in dev
        }
        JOB.update(train=dev, pairs=pairs)
    keys.sort(key=lambda k: -(a.source / (k + ".npz")).stat().st_size)
    first = next((k for k in reversed(keys) if k in JOB["train"]), keys[-1])
    total = one(first)
    print(f"Compiled first in {time.monotonic() - t:.1f}s")
    keys.remove(first)
    with w.fork().Pool(a.jobs) as pool:
        for j, v in enumerate(pool.imap_unordered(one, keys, chunksize=1), 2):
            total += v
            if j % 100 == 0 or j == len(keys) + 1:
                print(f"{j} wells {total} turns after {time.monotonic() - t:.1f}s")


if __name__ == "__main__":
    main()
