"""Compare each trace to its neighbours across the upper and lower boundaries.

Match pieces by location, slope, print colour and the image model's identity
features. Row indices reference predictions only. A dummy assignment lets a
piece start or end without claiming another curve's continuation.
"""

import argparse
from pathlib import Path
import time

import numpy as np
from numba import njit
import pandas as pd
from scipy.optimize import linear_sum_assignment

import archive
import compare_traces
import strips as st
import wells as w

JOB = {}
B = compare_traces.HEIGHT
KEYS = ["id", "ya", "slot"]
SIG = "shift med mean std wiggle edge bar fg prob count gap nearby crossing over ghost mobile pencol support dispersion".split()
CON = "exists gap dx close style family shape within nextcare nextfg margin assigned link distance rank cover frac lane adjoin competitor lost".split()


NUM_STATS = len(SIG)


@njit(cache=True)
def profiles(curve, window, prob, count, colors, yp, x0, x1, emb):
    stats = np.zeros((len(curve), 3, NUM_STATS))
    codes = np.zeros((len(curve), 3, 8))
    color = np.zeros((len(curve), 3, 16))
    for i in range(len(curve)):
        s = curve[i]
        ix = np.flatnonzero(s[:, 1] >= s[:, 0])
        if len(ix) == 0:
            continue
        for k in range(3):
            h = ix if k == 0 else ix[:80] if k == 1 else ix[::-1][:80]
            f = stats[i, k]
            xs = (s[h, 0] + s[h, 1]) * 0.5
            f[0] = (h[0] if k != 2 else B - 1 - h[0]) * 2
            f[1] = np.median(xs)
            f[2] = xs.mean()
            f[3] = xs.std()
            f[4] = np.abs(np.diff(xs)).sum()
            f[5] = np.median(xs[:4])
            f[6] = np.mean(xs[:14])
            c = 0
            for z, j in enumerate(h):
                u = xs[z]
                y = window[i] * 1600 + 2 * j
                if y >= len(prob):
                    continue
                a = int(round(u))
                best = 0.0
                gain = 0.0
                strong = 0
                for b in range(max(a - 4, 0), min(prob.shape[1], a + 5)):
                    v = prob[y, b] / 255.0
                    best = max(best, v)
                    if abs(b - a) < 2:
                        gain = max(gain, v)
                        strong = max(strong, int(count[y, b]))
                    code = colors[y, b]
                    if 0 < code <= 16:
                        color[i, k, code - 1] += 1.0 / (1.0 + 0.2 * (b - u) ** 2)
                f[7] += best
                f[8] += gain
                f[9] += strong
                f[10] += best < 0.2
                f[11] += best > 0.95
                f[12] += s[j, 1] - s[j, 0] >= 8
                f[13] += s[j, 1] - s[j, 0] >= 32
                f[14] += strong == 0
                f[15] += s[j, 1] - s[j, 0] > 0.2
                loc = -1
                md = 6.0
                for b in range(yp[y], yp[y + 1]):
                    d = max(x0[b] - a, a - x1[b], 0)
                    if d < md:
                        loc = b
                        md = d
                if loc >= 0:
                    c += 1
                    for j0 in range(8):
                        v = emb[loc, j0]
                        codes[i, k, j0] += v
                        f[18] += v * v
            f[4] /= len(h)
            f[7:16] /= len(h)
            mass = color[i, k].sum()
            f[16] = mass / len(h)
            color[i, k] /= max(0.00001, mass)
            f[17] = c / len(h)
            codes[i, k] /= max(1, c)
            f[18] = max(0.0, f[18] / max(c, 1) - (codes[i, k] ** 2).sum())
    return stats, codes, color


def neighbors(i, j, k, stats, embed, palette, fraction):
    m = len(i)
    if not m:
        return np.empty((0, len(CON))), np.empty(0, int)
    out = np.zeros((m, len(CON)))
    adjacent = np.full(m, -1, int)
    if not len(j):
        return out, adjacent
    a, b = stats[i, k], stats[j, 3 - k]

    def diff(x, y):
        return abs(x[:, None] - y[None, :])

    gap = a[:, None, 0] + b[None, :, 0]
    x = diff(a[:, 5], b[:, 5])
    short = diff(a[:, 6], b[:, 6])
    long = diff(stats[i, 0, 1], stats[j, 0, 1])
    ink = diff(palette[i, 0], palette[j, 0]).sum(2) * 0.5
    identity = np.linalg.norm(diff(embed[i, 0], embed[j, 0]), axis=-1)
    local = np.linalg.norm(diff(embed[i, k], embed[j, 3 - k]), axis=-1)
    shape = abs(np.log((a[:, None, 3] + 2) / (b[None, :, 3] + 2)))
    noise = 2.0 + 0.18 * (a[:, None, 4] + b[None, :, 4])
    d = (
        x / (noise + 1.5)
        + 0.28 * short / (noise + 2)
        + 0.004 * long
        + 2.25 * ink
        + 0.17 * shape
        + 0.9 * identity
        + 0.63 * local
        + 0.11 * gap
    )
    quality = 1.0 / (1.0 + d)
    edge = np.clip((6.5 - d) / 6.5, 0.0, 1.0)
    order = quality.argmax(1)
    pos = np.arange(m)
    nnear = (long < 100).sum(1)
    same = (diff(stats[i, 0, 1], stats[i, 0, 1]) < 100).sum(1)
    comps = edge.copy()
    # The advantage of a continuation over starting again must be positive.
    p, q = linear_sum_assignment(-edge)
    assigned = np.zeros(m)
    advantage = np.zeros(m)
    for r, t in zip(p, q):
        if edge[r, t] <= 0:
            continue
        assigned[r] = edge[r, t]
        adjacent[r] = j[t]
        old = comps[r, t]
        comps[r, t] = 0
        u, v = linear_sum_assignment(-comps)
        advantage[r] = edge[p, q].sum() - comps[u, v].sum()
        comps[r, t] = old
    chosen = (pos, order)
    competitor = edge.max(0)[order]
    rank = (edge[:, order] > edge[chosen]).sum(0)
    out[:] = np.column_stack(
        [
            np.ones(m),
            gap[chosen],
            x[chosen],
            short[chosen],
            ink[chosen],
            identity[chosen],
            shape[chosen],
            long[chosen],
            local[chosen],
            b[order, 7],
            advantage,
            assigned,
            edge[chosen],
            d[chosen],
            rank,
            competitor,
            fraction[j[order]],
            same,
            nnear,
            competitor - edge[chosen],
            same - nnear,
        ]
    )
    return out, adjacent


def extract(key):
    a = JOB["args"]
    with np.load(a.source / (key + ".npz")) as recorded:
        if not len(recorded["slots"]):
            return pd.DataFrame()
    curves = archive.load(a.source, key)
    p, lens, slot = w.metric._flat(curves)
    prob, cnt = [
        st.PixelMap(key, st.JOB["files"][k], (0, 0)).m for k in ("probs", "cnt")
    ]
    ink = st.classes(st.JOB["paths"][key])[0]
    y, x0, x1, emb, _ = st.ef.read_table(key)
    yp = np.searchsorted(y, np.arange(len(prob) + 1))
    bins = (len(prob) + 1599) // 1600
    keys, paths = compare_traces.raster(
        p, np.r_[0, lens.cumsum()], slot, len(curves), bins
    )
    band, sid = np.nonzero(keys >= 0)
    paths = paths[keys[band, sid]]
    rows = (paths[..., 1] >= paths[..., 0]).sum(1)
    use = rows >= 12
    paths, band, sid = paths[use], band[use], sid[use]
    if not len(paths):
        return pd.DataFrame()
    frac = rows[use] / B
    stats, embed, palette = profiles(paths, band, prob, cnt, ink, yp, x0, x1, emb)
    links = np.zeros((len(paths), 2, len(CON)))
    adjacent = np.full((len(paths), 2), -1, int)
    indices = {k: np.flatnonzero(band == k) for k in np.unique(band)}
    for k, i in indices.items():
        for side, direction in enumerate([-1, 1]):
            j = indices.get(k + direction, np.empty(0, int))
            links[i, side], adjacent[i, side] = neighbors(
                i, j, side + 1, stats, embed, palette, frac
            )
    data = pd.DataFrame(
        dict(
            id=key,
            ya=band * 1600,
            slot=sid,
            index=np.arange(len(paths)),
            prev=adjacent[:, 0],
            after=adjacent[:, 1],
            span=frac,
            width=prob.shape[1],
            height=len(prob),
        )
    )
    for j, prefix in enumerate(["all", "start", "end"]):
        data = data.join(
            pd.DataFrame(stats[:, j], columns=[prefix + "_" + c for c in SIG])
        )
    for j, prefix in enumerate(["up", "down"]):
        data = data.join(
            pd.DataFrame(links[:, j], columns=[prefix + "_" + c for c in CON])
        )
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=20)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    st.init("test" if args.test else "train")
    JOB["args"] = args
    keys = sorted(
        archive.ids(args.source),
        key=lambda k: -(args.source / (k + ".npz")).stat().st_size,
    )
    start = time.monotonic()
    data = [extract(keys.pop())]
    # Workers must open their own embedding ZIPs after the fork. An
    # inherited open handle would share a file position across processes.
    for handle in st.ef.JOB["open"].values():
        handle.close()
    st.ef.JOB["open"].clear()
    print(f"First well in {time.monotonic() - start:.1f}s")
    with w.fork().Pool(args.jobs) as pool:
        for j, table in enumerate(pool.imap_unordered(extract, keys, chunksize=1), 2):
            data.append(table)
            if j % 80 == 0:
                print(f"{j} wells in {time.monotonic() - start:.1f}s")
    d = pd.concat(data, ignore_index=True).sort_values(KEYS)
    d.to_parquet(args.out, index=False)
    print(f"Finished {len(d)} pieces in {time.monotonic() - start:.1f}s")
