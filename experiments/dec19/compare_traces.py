"""Measure agreement, disagreement and crowding in two independent decodes.

Rasterize at native depth. Each stroke occupies a closed horizontal interval
in a scan row. Compare its occupied pixels to other curves in the same
decode as well as the second model. No truth or evaluation zone is used.
"""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import linear_sum_assignment

import archive
import wells as w
import strips as st

JOB = {}
STEP = 2
HEIGHT = 1600 // STEP
COLS = "volume fraction xbar span upright vx pixels anyalt peers unique crosstwo surplus vsmax fine high empty thin predcount crowd over alone otherink soloink large away".split()


@njit(cache=True)
def raster(p, ends, s, number, bins):
    # Allocate bands only for (slot,window) keys that actually occur.
    keys = -np.ones((bins, number), np.int32)
    n = 0
    for k in range(len(s)):
        a = ends[k]
        b = ends[k + 1]
        first = max(0, int(np.min(p[a:b, 1]) // 1600))
        last = min(bins - 1, int(np.max(p[a:b, 1]) // 1600))
        for t in range(first, last + 1):
            if keys[t, s[k]] < 0:
                keys[t, s[k]] = n
                n += 1
    out = np.empty((n, HEIGHT, 2), np.float32)
    out[:, :, 0] = 1.0e6
    out[:, :, 1] = -1.0e6
    for k in range(len(s)):
        for i in range(ends[k], ends[k + 1] - 1):
            x, y = p[i]
            u, v = p[i + 1]
            if y > v:
                x, u = u, x
                y, v = v, y
            for j in range(
                max(0, int(y // STEP)), min(HEIGHT * bins, int(v // STEP) + 1)
            ):
                r = keys[j // HEIGHT, s[k]]
                if v - y > 1.0e-6:
                    dx = (u - x) / (v - y)
                    xmin = x + dx * max(j * STEP - y, 0.0)
                    xmax = x + dx * min((j + 1) * STEP - y, v - y)
                else:
                    xmin, xmax = x, u
                row = out[r, j % HEIGHT]
                row[0] = min(row[0], xmin, xmax)
                row[1] = max(row[1], xmin, xmax)
    return keys, out


@njit(cache=True)
def dilation(curves):
    broad = np.empty_like(curves)
    broad[:, :, 0] = 1.0e6
    broad[:, :, 1] = -1.0e6
    for i in range(len(curves)):
        for j in range(HEIGHT):
            for k in range(max(0, j - 2), min(j + 3, HEIGHT)):
                radius = 4.25 if j == k else 3.8 if abs(j - k) == 1 else 2.0
                broad[i, j, 0] = min(broad[i, j, 0], curves[i, k, 0] - radius)
                broad[i, j, 1] = max(broad[i, j, 1], curves[i, k, 1] + radius)
    return broad


@njit(cache=True)
def agree(paths, others, ya, prob, cnt):
    n, m = len(paths), len(others)
    table = np.zeros((n, 25))
    friends = dilation(paths)
    alt = dilation(others)
    cross = np.zeros((n, m))
    local = np.zeros((n, n))
    for i in range(n):
        f = table[i]
        xlo = 1.0e7
        xhi = -1.0e7
        seen = 0
        for r in range(HEIGHT):
            lo, hi = paths[i, r]
            if hi < lo:
                continue
            xlo = min(xlo, lo)
            xhi = max(xhi, hi)
            f[1] += 1.0
            f[4] += hi - lo < 1.0
            f[5] += hi - lo > 12.0
            if 0 < r < HEIGHT - 1:
                f[23] += (hi - lo) > 80
            length = STEP + hi - lo
            f[0] += length
            k = max(1, int(np.ceil(length / 4.0)))
            for b in range(k):
                x = lo + (hi - lo) * (b + 0.5) / k
                seen += 1
                f[2] += x
                nc = na = 0
                for j in range(n):
                    if j != i and friends[j, r, 0] <= x <= friends[j, r, 1]:
                        local[i, j] += 1.0
                        nc += 1
                for j in range(m):
                    if alt[j, r, 0] <= x <= alt[j, r, 1]:
                        cross[i, j] += 1.0
                        na += 1
                f[7] += na > 0
                f[8] += nc > 0
                f[9] += nc == 0 and na > 0
                f[10] += na >= 2
                f[11] += na < nc + 1
                f[12] += na == nc
                ix = min(prob.shape[1] - 1, max(0, int(round(x))))
                iy = min(prob.shape[0] - 1, ya + r * STEP + 1)
                q = prob[iy, ix] / 255.0
                copies = int(cnt[iy, ix])
                f[13] += q
                f[14] += q > 0.8
                f[15] += copies == 0
                f[16] += copies < nc + 1
                f[17] += copies
                f[18] += nc
                f[19] += nc + 1 > copies and nc + 1 > na
                f[20] += not na and not nc
                f[21] += q * (nc > 0)
                f[22] += q * (nc == 0)
                f[24] += q * (na == 0)
        if seen:
            f[3] = xhi - xlo
            f[4] /= f[1]
            f[5] /= f[1]
            f[23] /= f[1]
            f[1] /= HEIGHT
            f[2] /= seen
            f[6] = seen
            f[7:23] /= seen
            f[24] /= seen
            f[21] /= max(f[8], 1.0e-4)
            f[22] /= max(1.0 - f[8], 1.0e-4)
            f[24] /= max(1.0 - f[7], 1.0e-4)
            cross[i] /= seen
            local[i] /= seen
    return table, cross, local


def harmonic(a, b):
    return (2 * a * b.T) / np.maximum(1.0e-9, a + b.T)


def attributes(mat, similar, local, near):
    d = pd.DataFrame(mat, columns=COLS)
    d["twin"] = near.max(1, initial=0.0)
    d["twin_f"] = local.max(1, initial=0.0)
    d["town"] = np.sum(near > 0.35, axis=1)
    d["support"] = similar.max(1, initial=0.0)
    d["choices"] = (similar > 0.4).sum(1)
    d["total"] = similar.sum(1)
    d["reverse"] = 0.0
    d["shared"] = 0.0
    d["direct"] = 0.0
    d["drop_cost"] = 0.0
    if similar.shape[1]:
        j = similar.argmax(1)
        d["reverse"] = similar.max(0)[j]
        d["shared"] = np.sum(similar[:, j] > 0.4, axis=0)
        p, q = linear_sum_assignment(-similar)
        d.loc[p, "direct"] = similar[p, q]
        total = similar[p, q].sum()
        cost = np.zeros(len(d))
        for i in p:
            rest = np.delete(similar, i, 0)
            u, v = linear_sum_assignment(-rest)
            cost[i] = total - rest[u, v].sum()
        d["drop_cost"] = cost
    return d


def compare(key):
    a = JOB["a"]
    # Some older releases omitted short scans. A missing second opinion
    # is not evidence against a trace from the primary decoder.
    with np.load(a.alternative / (key + ".npz")) as ref:
        if not len(ref["slots"]):
            print(f"No comparison for {key}, empty alternative")
            return pd.DataFrame()
    prob, cnt = [
        st.PixelMap(key, st.JOB["files"][z], (0, 0)).m for z in ("probs", "cnt")
    ]
    bins = (len(prob) + 1599) // 1600

    def read(source):
        curves = archive.load(source, key)
        p, n, s = w.metric._flat(curves)
        return raster(p, np.r_[0, n.cumsum()], s, len(curves), bins)

    ka, aa = read(a.current)
    kb, bb = read(a.alternative)
    parts = []
    for k in range(bins):
        i, j = np.flatnonzero(ka[k] >= 0), np.flatnonzero(kb[k] >= 0)
        if not len(i) and not len(j):
            continue
        first, second = aa[ka[k, i]], bb[kb[k, j]]
        ya = k * 1600
        v, r, f = agree(first, second, ya, prob, cnt)
        u, s, g = agree(second, first, ya, prob, cnt)
        sim = harmonic(r, s)
        for label, slots, features, local, score in [
            (0, i, v, f, sim),
            (1, j, u, g, sim.T),
        ]:
            if not len(slots):
                continue
            d = attributes(features, score, harmonic(local, local), local)
            d["slot"] = slots
            d["ya"] = ya
            d["side"] = label
            d["window"] = len(slots)
            d["nalt"] = score.shape[1]
            d["section"] = ya / len(prob)
            parts.append(d[d.volume > 1])
    result = pd.concat(parts, ignore_index=True)
    result["mode"] = st.JOB["modes"][key]
    result["id"] = key
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("current", type=Path)
    p.add_argument("alternative", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--test", action="store_true")
    p.add_argument("--jobs", type=int, default=17)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    st.init("test" if args.test else "train")
    keys = archive.ids(args.current)
    if keys != archive.ids(args.alternative):
        raise ValueError("Different well inventories")
    keys.sort(key=lambda k: -(args.current / (k + ".npz")).stat().st_size)
    keys = keys[: args.limit]
    JOB.update(a=args)
    start = time.monotonic()
    result = [compare(keys[-1])]
    print(f"First {len(result[0])} in {time.monotonic() - start:.1f}s")
    with w.fork().Pool(args.jobs) as pool:
        result.extend(pool.imap_unordered(compare, keys[:-1], chunksize=1))
    out = pd.concat(result, ignore_index=True).sort_values(["id", "ya", "side", "slot"])
    out.to_parquet(args.result, index=False)
    print(
        f"Compared {len(out)} traces in {out.id.nunique()} wells in {time.monotonic() - start:.1f}s"
    )
