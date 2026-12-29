"""Evaluate native column support under each traced path and its neighbours."""

import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
from numba import njit
from scipy.ndimage import maximum_filter1d

import archive
import bundle
import upright
import wells as w

STEP = upright.STEP
CELLS = w.W // STEP
JOB = {}
ATTRS = tuple(
    "span solid live mid xmean spread width90 jump pin outside drift power stationary straight slope near strong weak agree weak3 best center steady high column missing".split()
)


@njit(cache=True)
def samples(x):
    n, h = x.shape
    out = np.full((n, (h + STEP - 1) // STEP), np.nan, np.float32)
    for k in range(n):
        for i in range(out.shape[1]):
            total = 0.0
            count = 0
            for j in range(i * STEP, min(h, (i + 1) * STEP), 2):
                if np.isfinite(x[k, j]):
                    total += x[k, j]
                    count += 1
            if count >= 7:
                out[k, i] = total / count
    return out


@njit(cache=True)
def profile(cols, times, left, top, lhs, rhs, grid, slot, prob, smooth, raw):
    # A scan can have a small drift or skew. Measure near-verticality
    # after removing a fitted linear trend.
    out = np.zeros(len(ATTRS), np.float32)
    total = len(cols)
    out[0] = (times[-1] - times[0] + 1) / CELLS
    out[1] = total / (times[-1] - times[0] + 1)
    out[2] = total / CELLS
    mean = cols.mean()
    out[3] = (mean - lhs) / (rhs - lhs)
    out[4] = mean
    out[5] = cols.std()
    m = np.sort(cols.copy())
    out[6] = m[-1 - total // 10] - m[total // 10]
    out[7] = np.max(np.abs(np.diff(cols)))
    zbar = times.mean()
    angle = ((cols - mean) * (times - zbar)).sum() / max(
        1.0, ((times - zbar) ** 2).sum()
    )
    out[10] = abs(angle) * CELLS
    out[11] = np.sqrt(np.mean((cols - mean - angle * (times - zbar)) ** 2))
    out[12] = np.abs(np.diff(cols)).mean()
    out[13] = np.mean(np.abs(np.diff(cols)) < 2)
    out[14] = np.mean(np.abs(np.diff(cols)) < 5)
    for i in range(total):
        x = cols[i]
        t = times[i]
        col = int(round(x - left))
        row = t - top
        out[8] += min(abs(x - lhs), abs(x - rhs)) <= 10
        out[9] += x < lhs - 1 or x > rhs + 1
        if t < grid.shape[1]:
            for j in range(grid.shape[0]):
                if j != slot and abs(x - grid[j, t]) < 7:
                    out[15] += 1
                    break
        p = prob[row, col]
        s = smooth[row, col]
        out[16] += s[0] > 168
        out[17] += s[0] < 68
        out[18] += p[0] / 255.0
        out[19] += s[0] < 100 and s[2] < 64
        out[20] += s[0] / 255.0
        out[21] += s[1] / 255.0
        out[22] += s[2] / 255.0
        out[23] += s[2] > 127
        peak = 0
        for v in range(max(0, col - 2), min(col + 3, len(prob[row]))):
            peak = max(peak, int(raw[row, v, 8]))
        out[24] += peak / 255.0
        out[25] += peak < 88
    out[8:10] /= total
    out[15:] /= total
    return out


@njit(cache=True)
def per_track(grid, index, meta, prob, smooth, raw):
    left, start, width, height, low, high, lhs, rhs, pl, pr = meta
    top = int(start // STEP)
    lo = max(top, int(np.ceil(low / STEP - 0.5)))
    hi = min(top + height // STEP, int(np.ceil(high / STEP - 0.5)), grid.shape[1])
    last = int(np.ceil(hi / CELLS))
    first = lo // CELLS
    result = np.empty(
        (max(0, last - first) * grid.shape[0], len(ATTRS) + 8), np.float64
    )
    times = np.empty(CELLS, np.int64)
    cols = np.empty(CELLS, np.float32)
    n = 0
    for win in range(first, last):
        for k in range(len(grid)):
            m = seen = 0
            for t in range(max(lo, win * CELLS), min(int(hi), (win + 1) * CELLS)):
                x = grid[k, t]
                if not np.isfinite(x):
                    continue
                seen += 1
                if 0 <= int(round(x - left)) < width:
                    cols[m] = x
                    times[m] = t
                    m += 1
            if m < 10 or m < seen * 0.70:
                continue
            row = result[n]
            row[0] = win * w.W
            row[1] = k
            row[2] = index
            row[3] = lhs
            row[4] = rhs
            row[5] = pl
            row[6] = pr
            row[7] = m / seen
            row[8:] = profile(
                cols[:m],
                times[:m],
                int(left),
                top,
                lhs,
                rhs,
                grid,
                k,
                prob,
                smooth,
                raw,
            )
            n += 1
    return result[:n].copy()


def grid(curves):
    return samples(bundle.info(curves)[-1])


def one(key):
    a = JOB["a"]
    paths = [grid(archive.load(a.source, key))]
    if key in JOB["train"]:
        paths.append(grid(archive.load(a.truth, key)))
    boxes = []
    with np.load(a.maps / (key + ".npz")) as pm, np.load(a.raw / (key + ".npz")) as raw:
        np.testing.assert_array_equal(pm["meta"], raw["meta"])
        for j, meta in enumerate(pm["meta"]):
            p = pm[f"p{j}"]
            broad = maximum_filter1d(p, 5, axis=1)
            v = raw[f"x{j}"]
            for kind, g in enumerate(paths):
                a0 = per_track(g, j, meta, p, broad, v)
                if len(a0):
                    boxes.append(np.column_stack((a0, np.full(len(a0), kind))))
    if boxes:
        return np.vstack(boxes)
    return np.empty((0, len(ATTRS) + 9))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("maps", type=Path)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--truth", type=Path)
    p.add_argument("--jobs", type=int, default=15)
    a = p.parse_args()
    keys = sorted(archive.ids(a.maps))
    if not set(keys) <= set(archive.ids(a.source)):
        raise ValueError("Unknown scans")
    start = time.monotonic()
    JOB.update(a=a, train=set(archive.development(a.source)) if a.truth else set())
    result = [one(keys[0])]
    print(f"First well {len(result[0])} in {time.monotonic() - start:.1f}s")
    with w.fork().Pool(a.jobs) as pool:
        result += pool.map(one, keys[1:], chunksize=1)
    df = pd.DataFrame(
        np.vstack(result),
        columns="ya slot track x0 x1 pl pr ratio".split() + list(ATTRS) + ["truth"],
    )
    df["id"] = np.repeat(keys, list(map(len, result)))
    for k in ("ya", "slot", "track", "truth"):
        df[k] = df[k].astype(int)
    df["weight"] = (
        df.live * df.ratio * (0.08 + np.sqrt(df.pl * df.pr)) * (1.05 - df.outside)
    )
    df = df.sort_values(["id", "ya", "truth", "slot", "weight"]).drop_duplicates(
        ["id", "ya", "truth", "slot"], keep="last"
    )
    df.to_parquet(a.out, index=False)
    print(
        f"{len(df)} traces in {df.id.nunique()} wells {time.monotonic() - start:.1f}s"
    )


if __name__ == "__main__":
    main()
