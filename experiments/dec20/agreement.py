"""Check pen continuity using the trajectories of independent full-scan decoders.

The slot of a raw decoder is meaningful through depth. Link a candidate in
the main trace to that slot and measure how often the same ink is recovered
above and below this window, including competitors for the same stroke.
"""

import argparse
from pathlib import Path
import time

import numpy as np
from numba import njit
import pandas as pd
from scipy.optimize import linear_sum_assignment

import archive
import compare_traces as ct
import strips as st
import wells as w
import zonecut

JOB = {}
VIEWS = ("main", "v19l", "v15", "v17", "v18", "v14", "v16", "v13")
GEOM = """rows start end mid sd xmin xmax width path speed steep returns vert stdx
    ink dark weak none high count many sideink novel ownink owncount spare
    pure uncovered pureink purefg deficit crowd startx endx
    startfg endfg distleft distright""".split()
MATCH = """best next precision recall alternatives competing margin unique
    direct benefit conflict area matchcount""".split()
HISTORY = """on back ahead prev future cont both avoid orig deep twice
    age growth largest gap attached lastseen firstseen surrounded""".split()
NG = len(GEOM)
NH = len(HISTORY)


def raster(c, bins):
    if not c:
        return (
            np.empty(0, int),
            np.empty(0, int),
            np.empty((0, ct.HEIGHT, 2), np.float32),
        )
    p, n, s = w.metric._flat(c)
    table, paths = ct.raster(p, np.r_[0, n.cumsum()], s, len(c), bins)
    k, slot = np.nonzero(table >= 0)
    q = paths[table[k, slot]]
    keep = (q[:, :, 0] <= q[:, :, 1]).sum(1) >= 11
    return k[keep], slot[keep], q[keep]


@njit(cache=True)
def likeness(q, dilated, a, b):
    mat = np.zeros((len(a), len(b)), np.float32)
    for i in range(len(a)):
        x = a[i]
        scale = 0.0
        for u in range(0, ct.HEIGHT, 3):
            left_x, r = q[x, u]
            if r < left_x:
                continue
            wt = 1.0 + min(6.0, 0.18 * (r - left_x))
            scale += wt
            for j in range(len(b)):
                y = b[j]
                left, right = dilated[y, u]
                if left_x > right or r < left:
                    continue
                if r <= right and left_x >= left:
                    mat[i, j] += wt
                else:
                    mat[i, j] += (
                        wt
                        * (1.0 + min(r, right) - max(left_x, left))
                        / (1.0 + r - left_x)
                    )
        if scale > 0:
            mat[i] /= scale
    return mat


@njit(cache=True)
def summary(q, dilated, win, base, pm, cnt):
    x = np.zeros((len(q), NG), np.float32)
    for i in range(len(q)):
        f = x[i]
        y0 = win * 1600
        f[1], f[5] = 1600.0, 1.0e5
        prev = -1
        mass = 0.0
        xs = np.empty(ct.HEIGHT, np.float32)
        n = 0
        for j in range(ct.HEIGHT):
            left_x, r = q[i, j]
            if r < left_x:
                continue
            y = min(len(pm) - 1, y0 + j * 2 + 1)
            m = 0.5 * (left_x + r)
            ink = pm[y, max(0, min(pm.shape[1] - 1, round(m)))] / 255.0
            if prev < 0:
                f[1] = j * 2
                f[32] = m
                f[34] = ink
            else:
                f[9] += min(45.0, abs(m - xs[n - 1]))
                f[11] += j > prev + 1
            prev = j
            f[33] = m
            f[35] = ink
            xs[n] = m
            n += 1
            f[2] = 1598 - 2 * j
            f[5] = min(f[5], left_x)
            f[6] = max(f[6], r)
            f[8] += r - left_x + 2
            f[10] += r - left_x >= 11
            f[12] += r - left_x <= 0.22
            f[13] += (r - left_x) ** 2
            count = max(1, min(15, 1 + int((r - left_x) / 5.0)))
            for s in range(count):
                u = left_x + (r - left_x) * (s + 0.5) / count
                pos = max(0, min(pm.shape[1] - 1, round(u)))
                p = pm[y, pos] / 255.0
                c = cnt[y, pos]
                k = 0
                near = 1.0e4
                for b in base:
                    if b == i:
                        continue
                    k += dilated[b, j, 0] <= u <= dilated[b, j, 1]
                    near = min(near, max(0.0, q[b, j, 0] - u, u - q[b, j, 1]))
                f[14] += p
                f[15] += p >= 0.45
                f[16] += p < 0.14
                f[17] += c == 0
                f[18] += p > 0.90
                f[19] += c
                f[20] += c >= 2
                f[21] += p * (k > 0)
                f[22] += near > 19
                f[23] += p * (near > 19)
                f[24] += c * (near > 19)
                f[25] += c > k
                f[26] += k == 0
                f[27] += min(36.0, near)
                f[28] += p * (k == 0)
                f[29] += k == 0 and c > 0
                f[30] += c < k + 1
                f[31] += k
                mass += 1
        f[0] = n / ct.HEIGHT
        f[3] = np.median(xs[:n])
        f[4] = xs[:n].std()
        f[7] = f[6] - f[5]
        f[9:11] /= max(1, n)
        f[12] /= n
        f[13] = np.sqrt(f[13] / n)
        f[14:32] /= mass
        f[21] /= max(0.001, 1.0 - f[26])
        f[23] /= max(0.001, f[22])
        f[24] /= max(0.001, f[22])
        f[28] /= max(0.001, f[26])
        f[36] = f[3] - f[5]
        f[37] = f[6] - f[3]
    return x


def mass(mat):
    return float(mat[linear_sum_assignment(-mat)].sum())


def alignment(mat, n):
    # A base piece competes with all other base pieces. A new pen competes
    # with the entire base. Marginal support is the difference between
    # optimal assignments with and without that pen.
    out = np.zeros(len(mat), np.float32)
    direct = np.zeros(len(mat), np.float32)
    if not mat.shape[1]:
        return out, direct
    b = mat[:n].astype(np.float64)
    p, v = linear_sum_assignment(-b)
    old = b[p, v].sum()
    direct[p] = b[p, v]
    for j in p:
        if direct[j] > 0:
            out[j] = max(0.0, old - mass(np.delete(b, j, axis=0)))
    if len(mat) > n:
        for j in range(n, len(mat)):
            if mat[j].max() <= 0.04:
                continue
            z = np.vstack([b, mat[j]])
            p, v = linear_sum_assignment(-z)
            out[j] = max(0.0, z[p, v].sum() - old)
            if len(p) and p[-1] == n:
                direct[j] = mat[j, v[-1]]
    return out, direct


def attributes(a, b, n, within=False):
    f = 2 * a * b / np.maximum(1.0e-7, a + b)
    if within:
        np.fill_diagonal(f[:n], 0.0)
    val = np.zeros((len(a), len(MATCH)), np.float32)
    best = np.full(len(a), -1, int)
    if not a.shape[1] or not len(a):
        return val, best
    i = np.arange(len(a))
    t = f.argmax(1)
    good = f[i, t] > 0.09
    best[good] = t[good]
    val[:, 0] = f[i, t]
    val[:, 1] = np.partition(f, -2, axis=1)[:, -2] if f.shape[1] > 1 else 0.0
    val[:, 2] = a[i, t]
    val[:, 3] = b[i, t]
    val[:, 4] = (f > 0.34).sum(1)
    r = f[:n, t].copy()
    j = np.arange(n)
    r[j, j] = 0.0
    rival = r.max(0, initial=0.0)
    val[:, 5] = rival
    val[:, 6] = val[:, 0] - rival
    val[:, 7] = val[:, 0] - val[:, 1]
    if not within:
        val[:, 9], val[:, 8] = alignment(np.where(f > 0.2, f, 0.0), n)
    val[:, 10] = (r > 0.46).sum(0)
    val[:, 11] = b.max(1)
    val[:, 12] = (f > 0.76).sum(1)
    val[~good, 5:8] = 0.0
    val[~good, 10] = 0.0
    return val, best


@njit(cache=True)
def history(window, shape, other, base_stats, index, slot):
    result = np.zeros((len(window), NH), np.float32)
    for i in range(len(window)):
        j = other[i]
        if j < 0:
            continue
        k = window[i]
        f = result[i]
        f[0] = 1.0
        total = 0
        best = 0.0
        parent = slot[j]
        for v in range(-5, 6):
            if v == 0 or k + v < 0 or k + v >= len(index):
                continue
            r = index[k + v, parent]
            if r < 0:
                continue
            total += 1
            best = max(best, base_stats[r, 0])
            f[9] += base_stats[r, 0]
            f[10] += base_stats[r, 0] > 0.75
            f[11] += shape[r, 0]
            f[12] += base_stats[r, 1]
            if abs(v) > 1:
                continue
            n = 0 if v < 0 else 1
            f[1 + n] = shape[r, 0]
            f[3 + n] = base_stats[r, 0]
            gap = shape[j, 1 + n] + shape[r, 2 - n]
            f[14] += min(640.0, gap)
            d = abs(shape[j, 32 + n] - shape[r, 33 - n])
            sim = 1.0 / (1.0 + 0.035 * d + 0.025 * gap)
            f[5] += sim
            f[15] += sim * base_stats[r, 0]
            f[16 + n] = max(0.0, base_stats[r, 0] - base_stats[r, 1])
        f[6] = min(f[3], f[4])
        f[7] = max(f[3], f[4])
        f[8] = total
        f[9] /= max(1, total)
        f[11] /= max(1, total)
        f[12] /= max(1, total)
        f[13] = best
        f[18] = min(f[16], f[17])
    return result


def extract(key, views):
    pm, cnt = [st.PixelMap(key, st.JOB["files"][k], (0, 0)).m for k in ("probs", "cnt")]
    nwin = (len(pm) + 1599) // 1600
    model = zonecut.Zone(key, "v1", "test" if JOB["a"].test else "b12")
    items = [raster(c, nwin) for c in views]
    k, slot, q = [np.concatenate(v) for v in zip(*items)]
    tag = np.repeat(np.arange(len(views)), [len(x[0]) for x in items])
    L = len(q)
    mat = np.zeros((L, len(GEOM)), np.float32)
    within = np.zeros((L, len(MATCH)), np.float32)
    best = np.full(L, -1, int)
    comparisons = np.zeros((L, len(VIEWS), len(MATCH)), np.float32)
    neighbors = np.full((L, len(VIEWS)), -1, int)
    zone = np.zeros((L, 11), np.float32)
    for win in np.unique(k):
        ix = np.flatnonzero(k == win)
        origin = tag[ix]
        base = np.flatnonzero(origin == 0)
        n = len(base)
        raw = q[ix]
        mat[ix] = info = summary(raw, ct.dilation(raw), win, base, pm, cnt)
        allix = np.arange(len(ix))
        rel = likeness(raw, ct.dilation(raw), allix, allix)
        u, j = attributes(rel[:, :n], rel[:n].T, n, True)
        within[ix] = u
        best[ix] = np.r_[ix[base], -1][j]
        # Context near the local track, inferred on the whole uncut scan.
        za = win * 1600
        zb = min(za + 1600, len(pm))
        _, top, bot, sm, edges = model.section((za + zb) * 0.5)
        wm = model.mean(za, zb)
        mid = info[:, 3]
        left = info[:, 5]
        right = info[:, 6]
        zone[ix, :5] = np.column_stack(
            [
                model.at(sm[0], mid),
                model.at(wm[0], mid),
                model.at(sm[0], left),
                model.at(sm[0], right),
                np.full(len(ix), n),
            ]
        )
        zone[ix, 5] = (abs(mid[:, None] - mid[:n]) < 150).sum(1) - (origin == 0)
        zone[ix, 6] = min(max(0, za - top), max(0, bot - zb))
        for side, positions in enumerate(edges):
            if not positions:
                continue
            loc, certainty, _ = np.array(positions).T
            d = loc[:, None] - mid
            end = right if side == 0 else left
            signed = (1 - 2 * side) * (end - loc[:, None])
            ok = (1 - 2 * side) * d > -22
            val = np.where(ok, abs(signed) / np.maximum(0.25, certainty[:, None]), 1e6)
            inn = val.argmin(axis=0)
            combo = (inn, np.arange(len(mid)))
            zone[ix, 7 + side] = np.where(ok[combo], signed[combo], -500.0)
            zone[ix, 9 + side] = np.where(ok[combo], certainty[inn], 0.0)
        for view in range(len(VIEWS)):
            alt = np.flatnonzero(origin == view + 1)
            match, j = attributes(rel[:, alt], rel[alt].T, n)
            comparisons[ix, view] = match
            neighbors[ix, view] = np.r_[ix[alt], -1][j]

    hist = []
    for v in range(len(VIEWS)):
        ids = np.flatnonzero(tag == v + 1)
        index = np.full((nwin, int(slot[ids].max(initial=-1) + 1)), -1, int)
        index[k[ids], slot[ids]] = ids
        hist.append(history(k, mat, neighbors[:, v], within, index, slot))
    histories = np.stack(hist, axis=1)
    # Focus on distinct candidate paths and the current instances.
    keep = (tag == 0) | (
        (tag <= JOB["a"].donors) & (within[:, 0] < 0.925) & (mat[:, 8] >= 54)
    )
    ix = np.flatnonzero(keep)
    if not len(ix):
        return pd.DataFrame()
    cols = {
        "id": key,
        "win": k[ix],
        "ya": k[ix] * 1600,
        "view": tag[ix],
        "slot": slot[ix],
        "closest": np.r_[slot, -1][best[ix]],
        "family": np.full(
            len(ix), {"1": 0, "P": 1, "L": 1, "RGB": 2, "RGBA": 3}[st.JOB["modes"][key]]
        ),
        "height": len(pm),
        "wide": pm.shape[1],
        "position": (k[ix] + 0.5) / nwin,
        "below": len(pm) - 1600 * (k[ix] + 1),
    }

    def fields(prefix, values, names):
        if values.shape[1] != len(names):
            raise ValueError((prefix, values.shape, len(names)))
        cols.update({prefix + col: values[:, i] for i, col in enumerate(names)})

    fields("", mat[ix], GEOM)
    fields("peer_", within[ix], MATCH)
    fields(
        "zone_",
        zone[ix],
        "section block xmin xmax pieces nearby edge left right pl pr".split(),
    )
    current = best[ix]
    dup = np.where(current[:, None] >= 0, mat[current], 0.0)
    fields("rival_", dup, GEOM)
    fields("delta_", mat[ix] - dup, GEOM)
    combined = np.concatenate([comparisons, histories], axis=2)
    full = combined[ix]
    sections = full[:, 1:]
    v = np.arange(2, len(views))
    # A candidate does not vote for itself.
    used = (
        tag[ix, None]
        != v[
            None,
            :,
        ]
    )
    count = used.sum(1, keepdims=True)
    avg = (sections * used[:, :, None]).sum(1) / count
    stdev = np.sqrt(
        (used[:, :, None] * (sections - avg[:, None, :]) ** 2).sum(1) / count
    )
    wide = MATCH + HISTORY
    fields("mean_", avg.astype(np.float32), wide)
    fields("std_", stdev.astype(np.float32), wide)
    fields("max_", np.where(used[:, :, None], sections, -1e6).max(1), wide)
    fields("min_", np.where(used[:, :, None], sections, 1e6).min(1), wide)
    fields("prior_", np.where(tag[ix, None] == 1, -1.0, full[:, 0]), wide)
    fields(
        "trace_",
        np.where(tag[ix, None] > 1, full[np.arange(len(ix)), tag[ix] - 1], 0.0),
        wide,
    )
    # Contrast against evidence supporting the matching current trace.
    base_context = combined[current, 1:].mean(1)
    fields(
        "versus_",
        np.where(current[:, None] >= 0, avg - base_context, 0.0).astype(np.float32),
        wide,
    )
    return pd.DataFrame(cols)


def process(key):
    a = JOB["a"]
    out = a.dest / (key + ".parquet")
    if out.exists():
        return len(pd.read_parquet(out, columns=["id"]))
    views = [archive.load(a.source, key, allow_empty=True)]
    for v in VIEWS:
        views.append(archive.load(a.views / v, key, allow_empty=True))
    frame = extract(key, views)
    if not len(frame):
        print("No features", key)
        frame = pd.DataFrame({"id": []})
    file = out.with_suffix(".tmp")
    frame.to_parquet(file, index=False)
    file.replace(out)
    return len(frame)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("views", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--donors", type=int, default=4)
    p.add_argument("--test", action="store_true")
    p.add_argument("--jobs", type=int, default=30)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    start = time.monotonic()
    a.dest.mkdir(parents=True, exist_ok=True)
    JOB.update(a=a)
    st.init("test" if a.test else "train")
    keys = archive.ids(a.source)
    if not all(archive.ids(a.views / v) == keys for v in VIEWS):
        raise ValueError("Missing inputs")
    keys.sort(key=lambda k: -(a.source / (k + ".npz")).stat().st_size)
    keys = keys[: a.limit]
    tot = process(keys[len(keys) // 2])
    print(f"First {tot} pieces in {time.monotonic() - start:.1f}s")
    with w.fork().Pool(a.jobs) as pool:
        tot = 0
        for i, n in enumerate(pool.imap_unordered(process, keys, chunksize=1), 1):
            tot += n
            if i % 50 == 0 or i == len(keys):
                print(f"{i} wells {tot:,} pieces in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
