"""Extract scan-wide and within-track statistics for a curve-count experiment.

Training uses b01..b11 rectangles. Validation and test use the predictions
of the earlier zone model. Validation targets are separate from the image
and trace features. Only development wells are evaluated by default.
"""

import argparse
from pathlib import Path
import time

from numba import njit
import numpy as np
import pandas as pd

import margins
import wells as w
import wrap
import zonecut

JOB = {}
W = w.W
STEP = 8


@njit(cache=True)
def rows(pts, lim, owners, n, height):
    x = np.full((n, height // STEP + 1), -1.0e4, np.float32)
    for j, k in enumerate(owners):
        for i in range(lim[j], lim[j + 1] - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            if y1 <= y0:
                continue
            b = max(0, int(np.ceil((y0 - 3) / STEP)))
            e = min(x.shape[1], int(np.ceil((y1 - 3) / STEP)))
            for t in range(b, e):
                x[k, t] = x0 + (x1 - x0) * (t * STEP + 3 - y0) / (y1 - y0)
    return x


def chart(curves, h):
    p, n, i = w.metric._flat(curves)
    return rows(p, np.r_[0, np.cumsum(n)], i, len(curves), h)


@njit(cache=True)
def signature(im, lo, hi, top, end, samples):
    """Summarize colors, widths and grid repetition at distributed rows."""
    width = hi - lo
    hist = np.zeros(125)
    paint = np.zeros((samples, width), np.uint8)
    columns = np.zeros((width, 2))
    q = np.zeros((samples, 9, 6))
    for i in range(samples):
        y = int(top + (end - top) * (i + 0.5) / samples)
        for j in range(width):
            r, g, b = im[y, lo + j]
            r, g, b = int(r), int(g), int(b)
            u = (
                min(4, (r + 32) // 64) * 25
                + min(4, (g + 32) // 64) * 5
                + min(4, (b + 32) // 64)
            )
            hist[u] += 1.0
            v = max(r, g, b)
            z = min(r, g, b)
            if v - z > 42:
                k = 2 if r == v else (3 if g == v else 4)
                if r > g + 35 and b > g + 35:
                    k = 5
                elif g > b + 35 and r > b + 35:
                    k = 6
                elif g > r + 35 and b > r + 35:
                    k = 7
            elif v < 88:
                k = 1
            elif v < 200:
                k = 8
            else:
                continue
            paint[i, j] = k
            if k < 8:
                columns[j, int(k != 1)] += 1.0
            if lo + j > 0:
                q[i, k, 5] += 1.0 if min(im[y + 2, lo + j]) < 160 else 0.0
    for i in range(samples):
        pre = 0
        for j in range(width):
            k = paint[i, j]
            if k == 0:
                pre = k
                continue
            isolated = int(columns[j, int(k != 1)] < 0.64 * samples)
            for m in range(2):
                c = k if m == 0 else 0
                v = q[i, c]
                v[0] += 1.0
                v[1] += k != pre
                v[2] += isolated
                v[3] += isolated * (k != pre)
                if j > 4 and paint[i, j - 4] == k:
                    v[4] += 1.0
            pre = k
    return hist / samples, columns / samples, q


def signals(image, left_edge, right_edge, a, b):
    h, width = image.shape[:2]
    lo = max(0, int(np.rint(left_edge)) + 3)
    hi = min(width, int(np.rint(right_edge)) - 2)
    top, end = max(0, int(a)), min(h - 3, int(b))
    if hi - lo < 48 or end - top < 200:
        return {}
    hist, cols, values = signature(image, lo, hi, top, end, 512)
    x = np.delete(hist, [31, 62, 93, 124])
    strong = np.sort(x)[::-1][:12]
    vector = [
        width,
        h,
        end - top,
        hi - lo,
        left_edge / width,
        right_edge / width,
        lo,
        width - hi,
        top / h,
        end / h,
        x.sum(),
        (x > 0.15).sum(),
        (x > 0.6).sum(),
        (x > 1.2).sum(),
        (x > 3.2).sum(),
    ]
    m = values.mean(axis=0)
    v = np.stack(
        [
            m,
            values.std(axis=0),
            (values > 0).mean(axis=0),
            (values > 1).mean(axis=0),
            (values > 3).mean(axis=0),
            np.mean(values.reshape(32, 16, 9, 6), axis=1).std(axis=0),
        ]
    )
    q = np.percentile(values, [10, 50, 90], axis=0)
    c0 = cols.max(axis=1)
    shape = [(c0 > s).mean() for s in (0.05, 0.1, 0.25, 0.5, 0.65, 0.8, 0.95)]
    density = np.column_stack((cols.mean(0), cols.std(0), cols.max(0))).ravel()
    return np.hstack([vector, hist, strong, shape, density, v.ravel(), q.ravel()])


def per_window(grid, left_edge, right_edge, a, b):
    """Assign slots independently at each scoring window.

    Upstream predictions may reuse a curve ID across different windows.
    A single identity over the entire well would undercount the print.
    """
    for ya in range(int(a // W) * W, int(b), W):
        left = max(0, int(max(ya, a) / STEP))
        right = min(grid.shape[1], int(min(ya + W, b) / STEP))
        if right - left < 0.33 * W / STEP:
            continue
        x = grid[:, left:right]
        overlap = ((x >= left_edge - 10) & (x <= right_edge + 10)).sum(1)
        good = (overlap > 0.48 * (right - left)) & (overlap >= 0.78 * (x > -1e3).sum(1))
        yield ya, np.flatnonzero(good), overlap[good] / (right - left)


def assigned(grid, left_edge, right_edge, a, b):
    windows = list(per_window(grid, left_edge, right_edge, a, b))
    if not windows:
        return [-1.0] * 6
    counts = np.array([len(k) for _, k, _ in windows], int)
    return [
        int(np.bincount(counts).argmax()),
        counts.mean(),
        counts.std(),
        counts.max(),
        len(np.unique(np.concatenate([k for _, k, _ in windows]))),
        np.mean([v.sum() for _, _, v in windows]),
    ]


def association(grid, left_edge, right_edge, a, b):
    start = max(0, int(a / STEP))
    end = min(grid.shape[1], int(b / STEP))
    n = int((end - start) * STEP / W + 0.5)
    if n < 1:
        return []
    sample = grid[:, start:end]
    x = (sample >= left_edge - 10) & (sample <= right_edge + 10)
    ok = sample > -1e3
    # Use a dominant count over complete blocks of about one scoring window.
    active = (x.sum(1) > 16) & (x.sum(1) >= 0.78 * ok.sum(1))
    if not active.any():
        return [0, 0.0, 0.0, 0.0, 0, 0.0]
    masks = x[active]
    c = np.array([(v.mean(1) > 0.48).sum() for v in np.array_split(masks, n, axis=1)])
    return [
        int(np.bincount(c).argmax()),
        c.mean(),
        c.std(),
        c.max(),
        int(active.sum()),
        masks.mean(1).sum(),
    ]


def clean_ranges(ranges):
    out = []
    for i, (left_edge, right_edge, a, b, pl, pr) in enumerate(ranges):
        if min(pl, pr) < 0.23 or b - a < 1250 or right_edge - left_edge < 85:
            continue
        # Reject wide unions of neighboring tracks where the interior
        # boundaries have comparable support.
        splits = [
            min(x[4], x[5])
            for x in ranges
            if x[2] == a
            and x[3] == b
            and x[0] > left_edge + 60
            and x[1] <= right_edge + 5
            and x[1] > x[0] + 90
        ]
        if splits and max(splits) > 0.78 * min(pl, pr):
            continue
        out.append((left_edge, right_edge, a, b, pl, pr))
    return out


def process(key):
    batch, cell, zone = JOB["items"][key]
    img = margins.get_image(key, batch)
    train = batch not in ("test", "b12")
    if train:
        ranges = wrap.true_ranges(zone)
        curves = w.metric._parse_curves(cell, ValueError, key)
        truth = None
    else:
        curves = w.parse(cell)
        ranges = wrap.net_ranges(zonecut.Zone(key, "v1", batch))
        truth = None
        if batch == "b12":
            truth = chart(
                w.metric._parse_curves(JOB["gt"][key], ValueError, key), len(img)
            )
    grid = chart(curves, len(img))
    rows = []
    width = img.shape[1]
    global_vec = signals(img, 0, width, 0, len(img))
    for left_edge, right_edge, a, b, pl, pr in clean_ranges(ranges):
        v = signals(img, left_edge, right_edge, a, b)
        count = (
            association(grid, left_edge, right_edge, a, b)
            if train
            else assigned(grid, left_edge, right_edge, a, b)
        )
        if not len(v) or not count:
            continue
        actual = (
            assigned(truth, left_edge, right_edge, a, b)
            if truth is not None
            else [-1.0] * 6
        )
        header = [
            key,
            batch,
            JOB["modes"][key],
            left_edge,
            right_edge,
            a,
            b,
            pl,
            pr,
            *count,
            *actual,
        ]
        desc = np.concatenate([v, global_vec[:158], global_vec[158::5]])
        rows.append((header, desc.astype(np.float32)))
    return rows


def items(a):
    raw = w.DATA / "kaggle_ds/train-zone/crops.csv"
    modes = pd.read_csv(raw, dtype=str).set_index("id")["mode"].to_dict()
    items = {}
    if a.tag == "train":
        for i in range(1, 12):
            tag = f"b{i:02d}"
            data = pd.read_csv(w.DATA / f"train_curves_{tag}.csv", dtype={"id": str})
            items.update({r.id: (tag, r.curves, r.zone) for r in data.itertuples()})
    elif a.tag == "validation":
        data = w.truth()
        roster = w.roster(data.index)
        gt = data.loc[~roster.reserved]
        JOB.update(gt=gt.curves.to_dict())
        items = {k: ("b12", c, None) for k, c in w.read_zip(a.name) if k in gt.index}
    else:
        modes = (
            pd.read_csv(w.DATA / "test_modes.csv", dtype=str)
            .set_index("id")["mode"]
            .to_dict()
        )
        items = {k: ("test", c, None) for k, c in w.read_zip(a.name, True)}
    JOB.update(modes=modes, items=items)
    return sorted(items, key=lambda k: (items[k][0], -len(items[k][1])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=["train", "validation", "test"])
    p.add_argument("save", type=Path)
    p.add_argument("--jobs", type=int, default=14)
    p.add_argument("--name", default="d18-pens")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    t = time.monotonic()
    keys = items(a)[: a.limit]
    cols = "id batch mode l r y0 y1 left right".split()
    fields = "major mean std high ids cover".split()
    cols += fields + ["real_" + k for k in fields]
    rows = process(keys[0])
    print(f"Processing {len(keys)} wells, first after {time.monotonic() - t:.1f}s")
    with w.fork().Pool(a.jobs) as pool:
        for i, out in enumerate(pool.imap_unordered(process, keys[1:], chunksize=1), 2):
            rows += out
            if i % 200 == 0:
                print(f"{i} wells, {len(rows)} tracks in {time.monotonic() - t:.1f}s")
    ids, v = zip(*rows)
    f = pd.DataFrame(ids, columns=cols)
    x = pd.DataFrame(np.stack(v), columns=[f"x{k}" for k in range(len(v[0]))])
    f.join(x).sort_values(["id", "y0", "l", "r"]).to_parquet(a.save, index=False)
    print(f"Finished {len(rows)} tracks in {time.monotonic() - t:.1f}s")


if __name__ == "__main__":
    main()
