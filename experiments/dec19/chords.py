"""Replace brief unsupported reversals with a direct connection.

The reference label compares lost and recovered coverage in both directions.
All inputs describe the two possible paths on the same original scan.
"""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from numba import njit
from PIL import Image

import archive
import history
import strips as st
import wells as w

JOB = {}
SAMPLES = 12
OFFSETS = (-6, -3, -1, 0, 1, 3, 6)
C = 7
POINT = C * len(OFFSETS) + 11
HEAD = 32
WIDTH = HEAD + 2 * SAMPLES * POINT


@njit(cache=True)
def propose(p, lim, arc):
    # Each choice is centred on a reversal, and spans at most a few rows.
    table = np.empty((len(p) * 3, 5), np.int32)
    qualities = np.empty(len(table))
    n = 0
    for k in range(len(lim) - 1):
        start = lim[k]
        stop = lim[k + 1] - 1
        if p[stop, 1] - p[start, 1] < 70:
            continue
        last = -1
        for i in range(start + 1, stop):
            x, y = p[i]
            s = 1 if p[i - 1, 0] < x else -1
            if s * (x - p[i + 1, 0]) <= 0 or p[i - 1, 0] == x:
                continue
            if last >= 0 and (i <= last or y - p[last - 1, 1] < 2.75):
                continue
            win = int(y // 1600)
            if y - win * 1600 < 4 or (win + 1) * 1600 - y < 4:
                continue
            # Ignore small ripples. Keep a wider option if the sharp
            # reversal is part of a larger broken trajectory.
            h = i
            g = i
            while h > start and arc[i] - arc[h] < 4.0 and y - p[h, 1] < 3.2:
                h -= 1
            while g < stop and arc[g] - arc[i] < 4.0 and p[g, 1] - y < 3.2:
                g += 1
            if min(s * (x - p[h, 0]), s * (x - p[g, 0])) < 1.9:
                continue
            a = i
            b = i
            m = -1
            j = -1
            for r in (1.0, 3.3, 7.25):
                while a > start and (y - p[a, 1] < r or arc[i] - arc[a] < 4.0):
                    a -= 1
                while b < stop and (p[b, 1] - y < r or arc[b] - arc[i] < 4.0):
                    b += 1
                if (
                    (m == a and j == b)
                    or p[a, 1] < win * 1600 + 1
                    or p[b, 1] > (win + 1) * 1600 - 1
                ):
                    continue
                if (
                    b - a > 90
                    or arc[b] - arc[a] > 260
                    or not 0.5 <= p[b, 1] - p[a, 1] <= 23
                ):
                    continue
                d = np.hypot(p[b, 1] - p[a, 1], p[b, 0] - p[a, 0])
                if d < 1.8 or d > 92 or arc[b] - arc[a] - d < 4.2:
                    continue
                # Limit movement away from the existing line.
                dev = 0.0
                for u in range(a + 1, b):
                    if p[u, 1] < p[a, 1] or p[u, 1] > p[b, 1]:
                        dev = 1.0e6
                        break
                    rx = p[u, 0] - p[a, 0]
                    ry = p[u, 1] - p[a, 1]
                    vx = p[b, 0] - p[a, 0]
                    vy = p[b, 1] - p[a, 1]
                    z = max(0.0, min(1.0, (rx * vx + ry * vy) / (d * d)))
                    dev = max(dev, (rx - z * vx) ** 2 + (ry - z * vy) ** 2)
                if dev < 5.5 or dev > 30.0**2:
                    continue
                table[n, 0] = a
                table[n, 1] = b
                table[n, 2] = i
                table[n, 3] = k
                table[n, 4] = win
                qualities[n] = (
                    min(np.sqrt(dev), 15.0) / (4.0 + p[b, 1] - p[a, 1]) ** 0.72
                )
                n += 1
                m = a
                j = b
                last = i + 1
    out = 0
    for t in range(n):
        if out > 0 and table[out - 1, 2] == table[t, 2]:
            if qualities[out - 1] >= qualities[t]:
                continue
            out -= 1
        table[out] = table[t]
        qualities[out] = qualities[t]
        out += 1
    return table[:out].copy()


def options(curves):
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    delta = np.hypot(*np.diff(p, axis=0).T)
    delta[lim[1:-1] - 1] = 0.0
    arc = np.r_[0.0, np.cumsum(delta)]
    return p, lim, s, arc, propose(p, lim, arc)


@njit(cache=True)
def credit(table, idx, lim, bounds, p, arc, g, old, order, ys, zones, ratio):
    # Compare a straight stroke with the given interval. For each reference
    # point we need to know whether the unchanged portion already covers it.
    # The first and last covering sample suffice for this query.
    ans = np.zeros((len(idx), 5), np.float32)
    valid = np.zeros(len(idx), np.bool_)
    n = len(g)
    if not len(idx) or not n:
        return ans, valid
    left = np.full(n, len(old), np.int64)
    right = np.full(n, -1, np.int64)
    y0 = table[idx[0], 4] * 1600
    base = order[np.searchsorted(ys, y0 - 5) : np.searchsorted(ys, y0 + 1605)]
    if not len(base):
        return ans, valid
    first = np.min(base)
    last = np.max(base) + 1
    loss = np.zeros(last - first + 1, np.int64)
    u = 0
    for op in base:
        x, y = old[op]
        while u < n and g[u, 1] < y - 4.0:
            u += 1
        hit = False
        for j in range(u, n):
            dy = g[j, 1] - y
            if dy > 4.0:
                break
            dx = g[j, 0] - x
            if abs(dx) > 4.0:
                continue
            if dx * dx + dy * dy <= 16.0:
                left[j] = min(left[j], op)
                right[j] = max(right[j], op)
                hit = True
        loss[op - first + 1] = int(not hit)
    cum = np.cumsum(loss)
    bad = cum[-1] / len(base)
    mask = np.empty(128, np.int64)
    for t in range(len(idx)):
        a, b, i, k, _ = table[idx[t]]
        x0, y0 = p[a]
        x1, y1 = p[b]
        low = p[a : b + 1, 0].min()
        high = p[a : b + 1, 0].max()
        inside = False
        for z in zones:
            if z[0] <= low and z[2] >= high and z[1] <= y0 and z[3] >= y1:
                inside = True
                break
        if not inside:
            continue
        lo = bounds[k, 0] + int(np.ceil(arc[a] - arc[lim[k]]))
        hi = bounds[k, 0] + int(np.ceil(arc[b] - arc[lim[k]]))
        if lo < first or hi > min(last, bounds[k, 1]) or hi <= lo:
            continue
        dx, dy = x1 - x0, y1 - y0
        dist = np.hypot(dx, dy)
        size = max(1, int(np.round(dist)))
        mask[: size + 1] = 0
        added = lost = 0
        for j in range(np.searchsorted(g[:, 1], y0 - 4.01), n):
            if g[j, 1] > y1 + 4.01:
                break
            if g[j, 0] < low - 4.01 or g[j, 0] > high + 4.01:
                continue
            gx = g[j, 0] - x0
            gy = g[j, 1] - y0
            d = (gx * dy - gy * dx) / dist
            on = False
            if abs(d) <= 4.0:
                proj = (gx * dx + gy * dy) / dist
                radius = np.sqrt(max(0.0, 16.0 - d * d))
                j0 = int(np.ceil((proj - radius) * size / dist - 0.5))
                j1 = int(np.floor((proj + radius) * size / dist - 0.5)) + 1
                if j1 > 0 and j0 < size and j0 < j1:
                    on = True
                    mask[max(j0, 0)] += 1
                    mask[min(j1, size)] -= 1
            if right[j] < 0:
                added += on
            elif left[j] >= lo and right[j] < hi and not on:
                lost += 1
        hits = miss = 0
        for j in range(size):
            hits += mask[j]
            miss += hits == 0
        old_miss = cum[hi - first] - cum[lo - first]
        new_miss = miss * dist / size
        # Count changes to both proportions on the original sample scales.
        net = (old_miss - new_miss - bad * (hi - lo - dist)) / ratio
        ans[t, 0] = old_miss
        ans[t, 1] = new_miss
        ans[t, 2] = added
        ans[t, 3] = lost
        ans[t, 4] = net + added - lost
        valid[t] = True
    return ans, valid


def targets(key, curves, p, lim, s, arc, table):
    gt, zones = archive.load(JOB["a"].truth, key, True)
    true = w.metric._Parts(gt)
    pred = w.metric._Parts(curves)
    frames = dict(st.mu.zone_windows(zones))
    labels = np.zeros((len(table), 5), np.float32)
    good = np.zeros(len(table), bool)
    if not len(table):
        return labels, good
    bounds = np.zeros((len(s), 2), np.int64)
    for h, slot in enumerate(pred.curves):
        ix = np.flatnonzero(s == h)
        sizes = np.bincount(slot.part, minlength=len(ix))
        bounds[ix, 1] = np.cumsum(sizes)
        bounds[ix, 0] = bounds[ix, 1] - sizes
    codes = table[:, 4] * 1000 + s[table[:, 3]]
    order = codes.argsort(kind="stable")
    for idx in np.split(order, np.flatnonzero(np.diff(codes[order])) + 1):
        win, slot = divmod(codes[idx[0]], 1000)
        ya = win * w.W
        i = JOB["pairs"][key].get((ya, slot), -1)
        if i < 0:
            continue
        g = w.metric._clip_window(true.curves[i], frames[ya])
        g = g[g[:, 1].argsort(kind="stable")]
        prior = pred.curves[slot]
        prior_n = len(w.metric._clip_window(prior, frames[ya]))
        ratio = np.clip(prior_n / len(g), 0.4, 9.0)
        z, mask = credit(
            table,
            idx,
            lim,
            bounds,
            p,
            arc,
            g,
            prior.pts,
            prior.order,
            prior.ys,
            frames[ya],
            ratio,
        )
        labels[idx] = z
        good[idx] = mask
    return labels, good


@njit(cache=True)
def fields(p, lim, s, arc, table, im, prob, count, owner, mode):
    f = np.zeros((len(table), WIDTH), np.uint8)
    for h in range(len(table)):
        a, b, i, k, _ = table[h]
        row = f[h]
        x0, y0 = p[a]
        x1, y1 = p[b]
        dx, dy = x1 - x0, y1 - y0
        total = arc[b] - arc[a]
        size = np.hypot(dx, dy)
        sign = 1 if p[i, 0] > p[i - 1, 0] else -1
        row[0] = st.cap(255 * mode)
        row[1] = st.cap(total)
        row[2] = st.cap(2.5 * size)
        row[3] = st.cap(255 * size / total)
        row[4] = st.cap(10 * dy)
        row[5] = st.cap(127.5 + 1.35 * dx * sign)
        row[6] = st.cap(255 * (arc[i] - arc[a]) / total)
        row[7] = st.cap(128 + sign * 2.3 * (p[i, 0] - x0))
        row[8] = st.cap(128 + sign * 2.3 * (p[i, 0] - x1))
        row[9] = st.cap(255 * (p[i, 1] - y0) / max(0.01, dy))
        row[10] = st.cap(4 * (b - a))
        row[11] = st.cap(128 + 127 * sign)
        row[12] = st.cap(255 * dy / size)
        row[13] = st.cap(255 * abs(dx) / size)
        row[14] = st.cap(y0 - p[lim[k], 1])
        row[15] = st.cap(p[lim[k + 1] - 1, 1] - y1)
        for r, d in enumerate((1, 2, 5, 10)):
            left = max(lim[k], a - d)
            rgt = min(lim[k + 1] - 1, b + d)
            row[16 + 4 * r] = st.cap(128 + 3 * sign * (x0 - p[left, 0]))
            row[17 + 4 * r] = st.cap(12 * (y0 - p[left, 1]))
            row[18 + 4 * r] = st.cap(128 + 3 * sign * (p[rgt, 0] - x1))
            row[19 + 4 * r] = st.cap(12 * (p[rgt, 1] - y1))
        offset = HEAD
        j = a
        for line in range(2):
            for r in range(SAMPLES):
                t = (r + 0.5) / SAMPLES
                rx, ry = x0 + dx * t, y0 + dy * t
                if not line:
                    loc = arc[a] + t * total
                    while j < b - 1 and arc[j + 1] < loc:
                        j += 1
                    width = max(1.0e-8, arc[j + 1] - arc[j])
                    tx = (p[j + 1, 0] - p[j, 0]) / width
                    ty = (p[j + 1, 1] - p[j, 1]) / width
                    x = p[j, 0] + tx * (loc - arc[j])
                    y = p[j, 1] + ty * (loc - arc[j])
                else:
                    x = rx
                    y = ry
                    tx = dx / size
                    ty = dy / size
                row[offset] = st.cap(128 + 4 * (x - rx) * sign)
                row[offset + 1] = st.cap(128 + 16 * (y - ry))
                row[offset + 2] = st.cap(128 + 2 * (x - x0) * sign)
                row[offset + 3] = st.cap(10 * (y - y0))
                row[offset + 4] = st.cap(128 + 126 * tx * sign)
                row[offset + 5] = st.cap(255 * ty)
                row[offset + 6] = st.cap(127.5 + 246 * sign * (x - round(x)))
                row[offset + 7] = st.cap(127.5 + 246 * (y - round(y)))
                row[offset + 8] = st.cap(
                    128 + 9 * sign * ((x - x0) * dy - (y - y0) * dx) / size
                )
                row[offset + 9] = st.cap(127.5 + 127 * (tx * dx + ty * dy) / size)
                row[offset + 10] = st.cap(255 * line)
                offset += 11
                for dist in OFFSETS:
                    px = min(im.shape[1] - 1, max(0, round(x + dist * sign * ty)))
                    py = min(im.shape[0] - 1, max(0, round(y - dist * sign * tx)))
                    row[offset] = im[py, px, 0]
                    row[offset + 1] = im[py, px, 1]
                    row[offset + 2] = im[py, px, 2]
                    row[offset + 3] = prob[py, px]
                    row[offset + 4] = min(255, 90 * int(count[py, px]))
                    row[offset + 5] = 255 * int(owner[py, px] == s[k] + 1)
                    row[offset + 6] = 255 * int(
                        owner[py, px] != 0 and owner[py, px] != s[k] + 1
                    )
                    offset += C
    return f


def evaluate(key):
    a = JOB["a"]
    path = a.dest / (key + ".npz")
    if path.exists():
        with np.load(path) as z:
            return tuple(z["stats"])
    curves = archive.load(a.source, key)
    p, lim, s, arc, table = options(curves)
    total = np.sum(arc[table[:, 1]] - arc[table[:, 0]])
    if a.count:
        return len(p), len(table), total
    pm, cnt = [st.PixelMap(key, st.JOB["files"][v], (0, 0)).m for v in ("probs", "cnt")]
    with Image.open(st.JOB["paths"][key]) as image:
        im = np.asarray(image.convert("RGB"))
    mask = history.ownership(p, lim, s, *pm.shape)
    mode = {"1": 0.0, "P": 0.33, "L": 0.33, "RGB": 0.67, "RGBA": 1.0}[
        st.JOB["modes"][key]
    ]
    x = fields(p, lim, s, arc, table, im, pm, cnt, mask, mode)
    del im, pm, cnt, mask
    extra = {}
    valid = win = lose = 0
    if key in JOB["train"]:
        y, ok = targets(key, curves, p, lim, s, arc, table)
        extra = dict(y=y, valid=ok)
        valid = ok.sum()
        win = (y[:, 4] > 0.25).sum()
        lose = (y[:, 4] < -0.25).sum()
    stats = np.array([len(p), len(table), total, valid, win, lose], np.int64)
    with path.with_suffix(".tmp").open("wb") as file:
        np.savez(file, table=table, x=x, stats=stats, **extra)
    path.with_suffix(".tmp").replace(path)
    return tuple(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--jobs", type=int, default=15)
    parser.add_argument("--shard", nargs=2, type=int, default=[0, 1])
    parser.add_argument("--count", action="store_true")
    a = parser.parse_args()
    keys = archive.ids(a.source)
    i, n = a.shard
    keys = keys[i::n][: a.limit]
    keys.sort(key=lambda k: -(a.source / (k + ".npz")).stat().st_size)
    JOB.update(a=a, train=set())
    if not a.count:
        st.init("train" if a.truth or a.validation else "test")
    if a.truth:
        train = set(archive.development(a.source))
        df = pd.read_parquet(a.pairs / "pred.parquet")
        pairs = {
            key: dict(zip(zip(g.ya, g.pi), g.gi))
            for key, g in df.groupby("id")
            if key in train
        }
        JOB.update(train=train, pairs=pairs)
        smallest = next((k for k in reversed(keys) if k in train), keys[-1])
        keys.remove(smallest)
        keys.append(smallest)
    a.dest.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    rows = [evaluate(keys[-1])]
    print(f"Compiled {keys[-1]} {rows[0]} in {time.monotonic() - start:.1f}s")
    with w.fork().Pool(a.jobs) as pool:
        for t in pool.imap_unordered(evaluate, keys[:-1], chunksize=1):
            rows.append(t)
            if len(rows) % 100 == 0 or len(rows) == len(keys):
                print(
                    f"{len(rows)} wells {np.sum(rows, 0).round().astype(int).tolist()} in {time.monotonic() - start:.1f}s"
                )
