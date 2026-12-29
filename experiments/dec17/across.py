"""Predict the residual displacement normal to the current stroke."""

import argparse
import json
from pathlib import Path

from numba import njit
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

import bundle
import strips as st
import vertical
import wells as w


JOB = {}


def vertices(pts, lim):
    y = pts[:, 1]
    start = np.floor(y / w.W) * w.W
    valid = (y >= start + 9.0) & (y <= start + w.W - 9.0)
    first = np.repeat(y[lim[:-1]], np.diff(lim))
    last = np.repeat(y[lim[1:] - 1], np.diff(lim))
    valid &= np.minimum(last, start + w.W) - np.maximum(first, start) >= 80.0
    valid[lim[:-1]] = False
    valid[lim[1:] - 1] = False
    return np.flatnonzero(valid)


@njit(cache=True)
def normals(pts, ix):
    vectors = np.zeros((len(ix), 2), np.float32)
    for k in range(len(ix)):
        i = ix[k]
        a, b = pts[i, 0] - pts[i - 1, 0], pts[i, 1] - pts[i - 1, 1]
        c, d = pts[i + 1, 0] - pts[i, 0], pts[i + 1, 1] - pts[i, 1]
        h, j = max(1e-5, np.hypot(a, b)), max(1e-5, np.hypot(c, d))
        nx, ny = b / h + d / j, -a / h - c / j
        length = np.hypot(nx, ny)
        if length < 0.25:
            vectors[k, 0] = 1.0
        else:
            vectors[k, 0], vectors[k, 1] = nx / length, ny / length
    return vectors


@njit(cache=True)
def sample(pm, x, y):
    c, r = min(max(int(x), 0), pm.shape[1] - 2), min(max(int(y), 0), len(pm) - 2)
    u, v = min(1.0, max(0.0, x - c)), min(1.0, max(0.0, y - r))
    return (1.0 - v) * ((1.0 - u) * pm[r, c] + u * pm[r, c + 1]) + v * (
        (1.0 - u) * pm[r + 1, c] + u * pm[r + 1, c + 1]
    )


@njit(cache=True)
def features(pts, lim, ix, norm, pm, pix, mode):
    out = np.zeros((len(ix), st.NF), np.uint8)
    part = 0
    for k in range(len(ix)):
        i = ix[k]
        while lim[part + 1] <= i:
            part += 1
        x, y = pts[i]
        nx, ny = norm[k]
        f = out[k]
        f[0], f[1] = 255, 128
        for channel in range(4):
            j = min(lim[part + 1] - 1, max(lim[part], i + (-2, -1, 1, 2)[channel]))
            dx, dy = pts[j, 0] - x, pts[j, 1] - y
            f[2 + channel] = st.cap(128 + 14 * (dx * nx + dy * ny))
            f[6 + channel] = st.cap(13 * np.hypot(dx, dy))
        f[10] = mode
        f[11] = st.cap(255 * abs(nx))
        for j in range(st.SPAN):
            u = x + (j - st.RADIUS) * nx
            v = y + (j - st.RADIUS) * ny
            c, r = min(max(round(u), 0), pm.shape[1] - 1), min(max(round(v), 0), len(pm) - 1)
            dark = min(pix[r, c, 0], pix[r, c, 1], pix[r, c, 2])
            light = max(pix[r, c, 0], pix[r, c, 1], pix[r, c, 2])
            f[st.GLOBAL + j] = 255 - dark
            f[st.GLOBAL + st.SPAN + j] = st.cap(sample(pm, u, v))
            f[st.GLOBAL + 2 * st.SPAN + j] = st.cap(sample(pm, u + 3 * ny, v - 3 * nx))
            f[st.GLOBAL + 3 * st.SPAN + j] = st.cap(sample(pm, u - 3 * ny, v + 3 * nx))
            f[st.GLOBAL + 4 * st.SPAN + j] = light - dark
        # Mark where another local segment crosses this normal.
        for j in range(max(lim[part], i - 30), min(lim[part + 1] - 1, i + 30)):
            x1, y1 = pts[j, 0] - x, pts[j, 1] - y
            x2, y2 = pts[j + 1, 0] - x, pts[j + 1, 1] - y
            a, b = nx * y1 - ny * x1, nx * y2 - ny * x2
            if min(a, b) > 1.0 or max(a, b) < -1.0:
                continue
            q = 0.5 if a == b else min(1.0, max(0.0, a / (a - b)))
            center = nx * (x1 + q * (x2 - x1)) + ny * (y1 + q * (y2 - y1)) + st.RADIUS
            for h in range(max(0, int(np.floor(center)) - 1), min(st.SPAN, int(np.floor(center)) + 3)):
                off = st.GLOBAL + 5 * st.SPAN + h
                f[off] = max(f[off], st.cap(255 - 140 * abs(center - h)))
    return out


@njit(cache=True)
def labels(points, norm, gt, lo, hi):
    out = np.full((len(points), st.NT), 255, np.uint8)
    g0 = 0
    for i in range(len(points)):
        x, y = points[i]
        nx, ny = norm[i]
        if y < lo or y > hi:
            continue
        while g0 < len(gt) and gt[g0, 1] < y - st.SEARCH - 10:
            g0 += 1
        d2 = np.full(st.NT, 256.0, np.float32)
        for k in range(g0, len(gt)):
            dx, dy = gt[k, 0] - x, gt[k, 1] - y
            if dy > st.SEARCH + 10:
                break
            if abs(dx) > st.SEARCH + 10:
                continue
            t, n = -dx * ny + dy * nx, dx * nx + dy * ny
            if abs(t) > 11:
                continue
            for j in range(st.NT):
                d2[j] = min(d2[j], t**2 + (n - (j - st.SEARCH)) ** 2)
        for j in range(st.NT):
            out[i, j] = min(254, int(round(np.sqrt(d2[j]) * 16)))
    return out


METHODS = {
    "quiet": (1.0, 0.024, 0.6),
    "small": (1.5, 0.012, 0.45),
    "medium": (2.3, 0.006, 0.55),
    "wide": (3.8, 0.002, 0.6),
    "sharp": (2.5, 0.006, 0.2),
    "slow": (2.5, 0.006, 1.1),
}


def shift(scores, option):
    limit, penalty, sigma = METHODS[option]
    off = np.arange(-st.SEARCH, st.SEARCH + 1, dtype=np.float32)
    mass = gaussian_filter1d(scores[:, : st.NT], 0.6, axis=1)
    mass = gaussian_filter1d(mass, sigma, axis=0)
    utility = mass - penalty * off**2 - 0.06 * np.maximum(np.abs(off) - limit, 0.0) ** 2
    best = utility.argmax(1)
    col = best.clip(1, st.NT - 2)[:, None] + np.array([-1, 0, 1])
    left, mid, right = np.take_along_axis(utility, col, 1).T
    sub = 0.5 * (right - left) / np.maximum(2 * mid - left - right, 1e-6)
    return (best - st.SEARCH + sub.clip(-0.5, 0.5)).clip(-limit, limit)


def adjust(pts, ix, vectors, scores, method):
    out = pts.copy()
    if len(ix):
        change = shift(scores, method)
        out[ix, 0] = (out[ix, 0] + vectors[:, 0] * change).round(2)
        out[:, 1] = vertical.constrain(pts[:, 1], ix, change * vectors[:, 1])
    return out


def case(key):
    a = JOB["args"]
    sol = JOB["truth"]
    g = w.metric._parse_curves(sol.at[key, "curves"], ValueError, key)
    c = w.parse(JOB["pred"][key])
    zone = np.asarray(json.loads(sol.at[key, "zone"]))
    out = {"id": key, "base": w.measure(g, c, zone)}
    pts, sizes, sid = w.metric._flat(c)
    lim = np.r_[0, np.cumsum(sizes)]
    ix = vertices(pts, lim)
    scores = np.load(a.probs / (key + ".npy")).reshape(-1, 2 * st.NT)[: len(ix)].astype(np.float32)
    norm = normals(pts, ix)
    for option in a.methods:
        dest = adjust(pts, ix, norm, scores, option)
        out[option] = w.measure(g, bundle.split(dest, lim, sid, len(c)), zone)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("probs", type=Path)
    p.add_argument("--methods", nargs="+", default=list(METHODS))
    p.add_argument("--jobs", type=int, default=24)
    p.add_argument("--save", type=Path, required=True)
    args = p.parse_args()
    gt = w.truth()
    frame = w.roster(gt.index)
    frame = frame[~frame.reserved]
    pred = {k: v for k, v in w.read_zip(args.name) if k in frame.index}
    JOB.update(truth=gt, pred=pred, args=args)
    with w.fork().Pool(args.jobs) as pool:
        rows = pool.map(case, sorted(pred, key=lambda k: -len(pred[k])), chunksize=1)
    scores = frame.join(pd.DataFrame(rows).set_index("id"))
    scores.to_csv(args.save)
    w.report(scores, args.methods)
