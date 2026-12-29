"""Measure both sides of the score after moving a turn between fixed anchors.

Crops are reflected horizontally so a peak always faces right. The anchors
stay on the incoming and outgoing arms. All proposals preserve depth order.
"""

import argparse
from pathlib import Path
import time

import numpy as np
from numba import njit
import pandas as pd
from PIL import Image

import archive
import contours
import history
import strips as st
import tips
import wells as w

H, W, C = 24, 40, 9
DX = [0.0, -1.0, 1.0, -2.2, 2.2, -4.0, 4.0, -6.5, 6.5, 10.0, 14.0]
MOVE = np.array(
    [(x, 0.0) for x in DX]
    + [(x, y) for x in (0.0, -3.0, 3.0, 6.0) for y in (-1.3, 1.3, -2.8, 2.8)]
)
JOB = {}
END_MOVES = np.array(
    [(0.0, 0.0)]
    + [
        (s * d, 0.0)
        for d in (0.8, 1.5, 2.5, 3.5, 4.5, 6.0, 7.5, 9.0, 11.0, 13.0, 15.0, 17.0, 19.0)
        for s in (-1.0, 1.0)
    ]
)
LONG_MOVES = np.array(
    [(0.0, 0.0)]
    + [
        (s * d, 0.0)
        for d in (
            1.5,
            3.0,
            5.0,
            7.0,
            10.0,
            13.0,
            17.0,
            21.0,
            26.0,
            32.0,
            38.0,
            46.0,
            55.0,
        )
        for s in (-1.0, 1.0)
    ]
)


@njit(cache=True)
def terminal_points(p, lim, arc):
    out = np.empty((2 * (len(lim) - 1), 6), np.int32)
    n = 0
    for part in range(len(lim) - 1):
        left = lim[part]
        right = lim[part + 1] - 1
        if p[right, 1] - p[left, 1] < 112.0:
            continue
        for step in (1, -1):
            i = left if step == 1 else right
            x, y = p[i]
            win = int(np.floor((y if step == 1 else y - 1.0e-6) / 1600))
            room = (win + 1) * 1600 - y if step == 1 else y - win * 1600
            if room < 100.0:
                continue
            k = i
            while abs(arc[k] - arc[i]) < 16.0 and abs(p[k, 1] - y) < 12.0:
                if k + step < left or k + step > right:
                    break
                k += step
            if not 9.0 <= abs(arc[k] - arc[i]) <= 35.0 or abs(p[k, 1] - y) < 1.6:
                continue
            s = 1 if x >= p[k, 0] else -1
            out[n, 0] = min(k, i)
            out[n, 1] = i
            out[n, 2] = max(k, i)
            out[n, 3] = s
            out[n, 4] = part
            out[n, 5] = win
            n += 1
    return out[:n].copy()


@njit(cache=True)
def lateral_ends(p, lim, arc):
    # Short in depth can still mean hundreds of pixels of stroke. Leave room
    # for two disjoint tapers and enough samples to survive both contractions.
    rows = np.empty((2 * (len(lim) - 1), 6), np.int32)
    n = 0
    for part in range(len(lim) - 1):
        first, last = lim[part], lim[part + 1] - 1
        if last - first < 2 or arc[last] - arc[first] < 92:
            continue
        for step in (1, -1):
            i = first if step == 1 else last
            x, y = p[i]
            win = int(np.floor(y / 1600.0))
            k = i
            while first <= k + step <= last:
                h = k + step
                if int(np.floor(p[h, 1] / 1600.0)) != win:
                    break
                if abs(arc[h] - arc[i]) > 36:
                    break
                k = h
                if abs(arc[h] - arc[i]) >= 20:
                    break
            if abs(arc[k] - arc[i]) < 11:
                continue
            a, b = min(i, k), max(i, k)
            if abs(x - p[k, 0]) < 2 and p[last, 1] - p[first, 1] > 112:
                continue
            if np.any(p[a + 1 : b + 1, 1] < p[a:b, 1]):
                continue
            rows[n, 0] = a
            rows[n, 1] = i
            rows[n, 2] = b
            rows[n, 3] = 1 if x >= p[k, 0] else -1
            rows[n, 4] = part
            rows[n, 5] = win
            n += 1
    return rows[:n].copy()


@njit(cache=True)
def span(p, lim, arc, chosen, signs):
    rows = np.empty((len(chosen), 6), np.int32)
    k = n = 0
    for i in chosen:
        if not signs[i]:
            continue
        while lim[k + 1] <= i:
            k += 1
        a = b = i
        win = int(p[i, 1] / 1600)
        while a > lim[k] and arc[i] - arc[a] < 14.0 and p[a - 1, 1] > win * 1600 + 1:
            a -= 1
        while (
            b + 1 < lim[k + 1]
            and arc[b] - arc[i] < 14.0
            and p[b + 1, 1] < win * 1600 + 1599
        ):
            b += 1
        u = arc[i] - arc[a]
        v = arc[b] - arc[i]
        if min(u, v) < 6.0 or max(u, v) > 32.0:
            continue
        s = signs[i]
        if (
            min(
                (p[i, 0] - np.min(p[a : i + 1, 0])) * s
                if s > 0
                else np.max(p[a : i + 1, 0]) - p[i, 0],
                (p[i, 0] - np.min(p[i : b + 1, 0])) * s
                if s > 0
                else np.max(p[i : b + 1, 0]) - p[i, 0],
            )
            < 3.0
        ):
            continue
        rows[n, 0] = a
        rows[n, 1] = i
        rows[n, 2] = b
        rows[n, 3] = s
        rows[n, 4] = k
        rows[n, 5] = win
        n += 1
    return rows[:n].copy()


def anchors(p, lim, terminals=False, lateral=False):
    delta = np.hypot(*np.diff(p, axis=0).T)
    delta[lim[1:-1] - 1] = 0.0
    arc = np.r_[0.0, np.cumsum(delta)]
    if lateral:
        return lateral_ends(p, lim, arc), arc
    if terminals:
        return terminal_points(p, lim, arc), arc
    chosen = contours.selected(p, lim)
    signs = tips.peaks(p, lim, 6.0, 4.8)
    return span(p, lim, arc, chosen, signs), arc


@njit(cache=True)
def factors(p, arc, a, i, b, s):
    if i == a or i == b:
        return s * min(1.0, (arc[b] - arc[a]) / 15.0), 0.0
    left = arc[i] - arc[a]
    right = arc[b] - arc[i]
    xt = s * min(1.0, min(left, right) / 14.0)
    y1 = max(0.0, p[i, 1] - p[a, 1])
    y2 = max(0.0, p[b, 1] - p[i, 1])
    yt = min(1.0, min(y1, y2) / 3.5)
    return xt, yt


@njit(cache=True)
def weights(p, arc, a, i, b, s, d, y):
    if i == a or i == b:
        u, _ = factors(p, arc, a, i, b, s)
        return u * max(0.0, 1.0 - abs(d - arc[i]) / (arc[b] - arc[a])), 0.0
    side = a if d < arc[i] else b
    u, v = factors(p, arc, a, i, b, s)
    wx = u * max(0.0, 1.0 - abs(d - arc[i]) / abs(arc[side] - arc[i]))
    wy = v * max(0.0, 1.0 - abs(y - p[i, 1]) / max(0.01, abs(p[i, 1] - p[side, 1])))
    return wx, wy


@njit(cache=True)
def warp_weights(p, arc, a, i, b, s, d, x):
    side = a if d < arc[i] else b
    width = min(s * (p[i, 0] - p[a, 0]), s * (p[i, 0] - p[b, 0]))
    if width <= 0:
        return 0.0, 0.0
    fraction = (x - p[side, 0]) / (p[i, 0] - p[side, 0])
    return s * min(1.0, width / 17.0) * min(1.0, max(0.0, fraction)), 0.0


@njit(cache=True)
def fields(p, arc, table, slots, pix, prob, cnt, owner, kind, warp=False):
    data = np.zeros((len(table), H, W, C), np.uint8)
    meta = np.zeros((len(table), 16), np.float32)
    for j in range(len(table)):
        a, i, b, s, k, _ = table[j]
        x, y = p[i]
        ox = round(x)
        oy = round(y)
        f = meta[j]
        f[0] = (x - ox) * s
        f[1] = y - oy
        f[2] = kind
        f[3] = s
        f[4] = min(1.0, min(y % 1600, 1600 - y % 1600) / 120.0)
        f[5] = min(1.0, (b - a) / 10.0)
        f[6], f[7] = factors(p, arc, a, i, b, s)
        for m, h in enumerate(
            (np.int64(a), np.int64(b), max(np.int64(a), i - 1), min(np.int64(b), i + 1))
        ):
            f[8 + 2 * m] = min(1.0, max(-1.0, s * (x - p[h, 0]) / 14.0))
            f[9 + 2 * m] = min(1.0, abs(y - p[h, 1]) / 11.0)
        for t in range(H):
            yy = min(max(oy + t - H // 2, 0), len(pix) - 1)
            for r in range(W):
                xx = min(max(ox + s * (r - W // 2), 0), pix.shape[1] - 1)
                z = data[j, t, r]
                z[0] = pix[yy, xx, 0]
                z[1] = pix[yy, xx, 1]
                z[2] = pix[yy, xx, 2]
                z[3] = prob[yy, xx]
                z[4] = min(255, 90 * int(cnt[yy, xx]))
                z[5] = 255 if owner[yy, xx] == slots[k] + 1 else 0
                z[6] = (
                    255 if owner[yy, xx] != 0 and owner[yy, xx] != slots[k] + 1 else 0
                )
        for z in range(a, b):
            u = arc[z + 1] - arc[z]
            n = max(1, int(np.ceil(2 * u)))
            for r in range(n + 1):
                t = r / n
                px = (p[z, 0] + t * (p[z + 1, 0] - p[z, 0]) - ox) * s + W // 2
                py = p[z, 1] + t * (p[z + 1, 1] - p[z, 1])
                if warp:
                    xx0 = p[z, 0] + t * (p[z + 1, 0] - p[z, 0])
                    wx, wy = warp_weights(p, arc, a, i, b, s, arc[z] + t * u, xx0)
                else:
                    wx, wy = weights(p, arc, a, i, b, s, arc[z] + t * u, py)
                py += H // 2 - oy
                for yy in range(int(py), int(py) + 2):
                    for xx in range(int(px), int(px) + 2):
                        coeff = 255 * (1.0 - abs(px - xx)) * (1.0 - abs(py - yy))
                        if 0 <= yy < H and 0 <= xx < W and coeff > 0:
                            pt = data[j, yy, xx]
                            pt[7] = max(pt[7], int(min(255.0, abs(wx) * coeff)))
                            pt[8] = max(pt[8], int(min(255.0, wy * coeff)))
    return data, meta


@njit(cache=True)
def credit(d):
    return min(1.0, max(0.0, (19.5 - d) / 7.0))


@njit(cache=True)
def depth_weights(p, arc, a, i, b, s, d, y):
    # Stretch by arclength. A contraction must taper by depth to avoid
    # reversing a horizontal stroke.
    extension = max(0.0, 1.0 - abs(d - arc[i]) / (arc[b] - arc[a]))
    anchor = b if i == a else a
    shortening = min(1.0, abs(p[anchor, 1] - y) / max(12.0, p[b, 1] - p[a, 1]))
    return s * extension, s * shortening


@njit(cache=True)
def response(
    p,
    arc,
    first,
    table,
    idx,
    starts,
    gt,
    prior,
    order,
    ys,
    zones,
    moves,
    warp=False,
    depth=False,
):
    # P samples in a moving interval can change their length weight. The
    # closest unaffected sample limits any recall loss at a crossing.
    ans = np.zeros((len(idx), len(moves), 2), np.float32)
    valid = np.zeros(len(idx), np.bool_)
    nearby = np.empty((len(gt), 3), np.float64)
    covered = np.zeros(len(gt))
    trace = np.empty((75, 4))
    for j in range(len(idx)):
        a, i, b, s, k, _ = table[idx[j]]
        terminal = i == a or i == b
        pad = 0.0 if terminal else 3.0
        okay = False
        for rect in zones:
            if (
                rect[0] + 6 <= p[i, 0] <= rect[2] - 6
                and rect[1] + pad <= p[i, 1] <= rect[3] - pad
            ):
                okay = True
                break
        if not okay:
            continue
        dx = arc[first[k]]
        base = starts[k, 0]
        lo = base + int(np.ceil(arc[a] - dx))
        hi = base + int(np.floor(arc[b] - dx)) + 1
        if i == b:
            hi = starts[k, 1]
        if hi > starts[k, 1] or hi <= lo or hi - lo > 74:
            continue
        xmin = min(np.min(p[a : b + 1, 0]), p[i, 0] + s * 14) - 7
        xmax = max(np.max(p[a : b + 1, 0]), p[i, 0] + s * 14) + 7
        if terminal or warp:
            reach = 6.0 + np.max(np.abs(moves[:, 0]))
            xmin = min(xmin, p[i, 0] - reach)
            xmax = max(xmax, p[i, 0] + reach)
        extra = 17 if depth else 5
        begin = np.searchsorted(gt[:, 1], p[a, 1] - extra)
        end = np.searchsorted(gt[:, 1], p[b, 1] + extra, side="right")
        ng = 0
        for z in range(begin, end):
            gx, gy = gt[z]
            if gx < xmin or gx > xmax:
                continue
            start = np.searchsorted(ys, gy - 4.43)
            nearest = 20.0
            for pos in range(start, len(ys)):
                row = order[pos]
                if ys[pos] > gy + 4.43:
                    break
                if lo <= row < hi:
                    continue
                dd = (prior[row, 0] - gx) ** 2 + (prior[row, 1] - gy) ** 2
                if dd < nearest:
                    nearest = dd
                if nearest < 12.0:
                    break
            nearby[ng, 0] = gx
            nearby[ng, 1] = gy
            nearby[ng, 2] = credit(nearest)
            ng += 1
        valid[j] = True
        if ng == 0:
            continue
        for r in range(lo, hi):
            x, y = prior[r]
            if depth:
                wx, wy = depth_weights(p, arc, a, i, b, s, dx + r - base, y)
            elif warp:
                wx, wy = warp_weights(p, arc, a, i, b, s, dx + r - base, x)
            else:
                wx, wy = weights(p, arc, a, i, b, s, dx + r - base, y)
            trace[r - lo, 0] = x
            trace[r - lo, 1] = y
            trace[r - lo, 2] = wx
            trace[r - lo, 3] = wy
        for u in range(len(moves)):
            for z in range(ng):
                covered[z] = nearby[z, 2]
            vx, vy = moves[u]
            lastx, lasty = p[a]
            if a == i and depth:
                lasty += vy * trace[0, 2 if vy >= 0 else 3]
            elif a == i:
                lastx += vx * trace[0, 2]
            cost = 0.0
            loss = 0.0
            start = 0
            for z in range(hi - lo):
                x = trace[z, 0] + vx * trace[z, 2]
                y = trace[z, 1] + vy * trace[z, 2 if depth and vy >= 0 else 3]
                d = 20.0
                while start < ng and nearby[start, 1] < y - 4.43:
                    start += 1
                for h in range(start, ng):
                    if nearby[h, 1] > y + 4.43:
                        break
                    ux = nearby[h, 0] - x
                    if abs(ux) > 4.43:
                        continue
                    dd = ux * ux + (nearby[h, 1] - y) ** 2
                    if dd < d:
                        d = dd
                    if dd < 19.5:
                        v = credit(dd)
                        if v > covered[h]:
                            covered[h] = v
                value = 1.0 - credit(d)
                ds = np.sqrt((x - lastx) ** 2 + (y - lasty) ** 2)
                if z == 0:
                    cost += value * ds
                else:
                    cost += (value + loss) * 0.5 * ds
                lastx, lasty = x, y
                loss = value
            if b != i:
                cost += loss * np.hypot(p[b, 0] - lastx, p[b, 1] - lasty)
            recall = 0.0
            for h in range(ng):
                recall += covered[h] - nearby[h, 2]
            ans[j, u, 0] = -cost
            ans[j, u, 1] = recall
    return ans, valid


def targets(key, c, p, lim, slots, arc, table, moves=MOVE, warp=False, depth=False):
    a = JOB["a"]
    truth, zones = archive.load(a.truth, key, True)
    gp = w.metric._Parts(truth)
    pp = w.metric._Parts(c)
    zone = dict(st.mu.zone_windows(zones))
    labels = np.zeros((len(table), len(moves), 2), np.float32)
    good = np.zeros(len(table), bool)
    owners = slots[table[:, 4]]
    code = table[:, 5] * 1000 + owners
    order = code.argsort(kind="stable")
    starts = np.zeros(len(lim), np.int64)
    # Score sample indices are local to one curve.
    for slot, v in enumerate(pp.curves):
        ids = np.flatnonzero(slots == slot)
        n = np.bincount(v.part, minlength=len(ids))
        starts[ids] = np.r_[0, n.cumsum()[:-1]]
        starts[ids[-1] + 1] = len(v.pts)
    lengths = np.concatenate(
        [np.bincount(v.part, minlength=len(c[i])) for i, v in enumerate(pp.curves)]
    )
    ends = starts[:-1] + lengths
    bounds = np.column_stack((starts[:-1], ends))
    pairs = JOB["pairs"][key]
    for ix in np.split(order, np.flatnonzero(np.diff(code[order])) + 1):
        if not len(ix):
            continue
        win, slot = divmod(code[ix[0]], 1000)
        ya = win * w.W
        gid = pairs.get((ya, slot), -1)
        if gid < 0:
            continue
        prior = pp.curves[slot]
        gt = w.metric._clip_window(gp.curves[gid], zone[ya])
        gt = gt[gt[:, 1].argsort(kind="stable")]
        t, v = response(
            p,
            arc,
            lim,
            table,
            ix,
            bounds,
            gt,
            prior.pts,
            prior.order,
            prior.ys,
            zone[ya],
            moves,
            warp,
            depth,
        )
        labels[ix] = t - t[:, :1]
        good[ix] = v
    return labels, good


def make(key):
    a = JOB["a"]
    path = a.dest / (key + ".npz")
    if path.exists():
        with np.load(path) as z:
            return len(z["table"])
    curves = archive.load(a.source, key)
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    table, arc = anchors(p, lim, a.terminals, a.lateral)
    prob, cnt = [
        st.PixelMap(key, st.JOB["files"][k], (0, 0)).m for k in ("probs", "cnt")
    ]
    with Image.open(st.JOB["paths"][key]) as im:
        pix = np.asarray(im.convert("RGB"))
    owner = history.ownership(p, lim, s, *prob.shape)
    mode = {"1": 0, "P": 0.33, "L": 0.33, "RGB": 0.67, "RGBA": 1.0}[
        st.JOB["modes"][key]
    ]
    x, m = fields(p, arc, table, s, pix, prob, cnt, owner, mode)
    del pix, prob, cnt, owner
    y = {}
    if key in JOB["train"]:
        t, ok = targets(
            key, curves, p, lim, s, arc, table, END_MOVES if a.terminals else MOVE
        )
        y = dict(target=t, valid=ok)
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, table=table, x=x, meta=m, **y)
    path.with_suffix(".tmp").replace(path)
    return len(table)


def main(build=make, description=__doc__):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    split = p.add_mutually_exclusive_group()
    split.add_argument("--truth", type=Path)
    split.add_argument("--validation", action="store_true")
    p.add_argument("--pairs", type=Path)
    p.add_argument("--prior", type=Path)
    p.add_argument("--jobs", type=int, default=18)
    p.add_argument("--terminals", action="store_true")
    p.add_argument("--lateral", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--shard", nargs=2, type=int, default=[0, 1])
    a = p.parse_args()
    if a.lateral:
        a.terminals = True
    a.dest.mkdir(exist_ok=True, parents=True)
    st.init("train" if a.truth or a.validation else "test")
    keys = archive.ids(a.source)
    JOB.update(a=a, train=set())
    if a.truth:
        fit = set(archive.development(a.source))
        pairs = pd.read_parquet(a.pairs / "pred.parquet")
        d = {
            k: dict(zip(zip(g.ya, g.pi), g.gi))
            for k, g in pairs.groupby("id")
            if k in fit
        }
        JOB.update(train=fit, pairs=d)
    j, n = a.shard
    keys = keys[j::n][: a.limit]
    keys.sort(key=lambda k: -(a.source / (k + ".npz")).stat().st_size)
    first = next((k for k in reversed(keys) if k in JOB["train"]), keys[-1])
    keys.remove(first)
    start = time.monotonic()
    total = build(first)
    print(f"Compiled with {first} in {time.monotonic() - start:.1f}s")
    with w.fork().Pool(a.jobs) as pool:
        for i, t in enumerate(pool.imap_unordered(build, keys, chunksize=1), 2):
            total += t
            if i % 80 == 0 or i == len(keys) + 1:
                print(f"{i} wells {total} bends in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
