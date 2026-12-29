"""Read full-depth intervals from original scans, with pen locations for b01 to b11.

Inference obtains its track edges and section limits solely from the pre-existing
zone predictor. All batches use the original pixel coordinates.
"""

import argparse
from pathlib import Path
import time
from zlib import crc32

import numpy as np
from numba import njit
import pandas as pd

import margins
import track_data
import wells as w
import wrap
import zonecut

W = 192
H = 100
R = 16
C = 6
CAP = 12
JOB = {}


@njit(cache=True)
def picture(im, left_x, r, ya):
    a = np.empty((H, W, C), np.uint8)
    for j in range(W):
        lo = int(round(left_x + (r - left_x) * j / W))
        hi = max(lo + 1, int(round(left_x + (r - left_x) * (j + 1) / W)))
        x0 = max(0, lo)
        x1 = min(hi, im.shape[1])
        for y in range(H):
            start = ya + R * y
            end = min(start + R, len(im))
            p = q = t = 0
            rp = rq = rt = 255
            for k in range(start, end, 2):
                for i in range(x0, x1):
                    u, v, w = im[k, i]
                    p += u
                    q += v
                    t += w
                    rp = min(rp, int(u))
                    rq = min(rq, int(v))
                    rt = min(rt, int(w))
            n = max(0, x1 - x0) * max(0, (end - start + 1) // 2)
            if n > 0:
                a[y, j, 0] = 255 - p // n
                a[y, j, 1] = 255 - q // n
                a[y, j, 2] = 255 - t // n
                a[y, j, 3] = 255 - rp
                a[y, j, 4] = 255 - rq
                a[y, j, 5] = 255 - rt
            else:
                a[y, j] = 0
    return a


def marked(x, ya, left_x, r):
    # Target positions at two depths per output row, in 1/8-column units.
    v = x[:, ya // 8 : ya // 8 + H * 2]
    hit = (v >= left_x - 9) & (v <= r + 9)
    n = hit.sum(1)
    keep = (n >= 5) & (n >= 0.6 * (v > -1000.0).sum(1))
    order = np.argsort(-n, kind="stable")
    ids = order[keep[order]][:CAP]
    y = np.full((CAP, 2 * H), -1, np.int16)
    pos = np.floor((v[ids] - left_x) * (8 * W / (r - left_x))).clip(0, W * 8 - 1)
    y[: len(ids), : v.shape[1]] = np.where(hit[ids], pos, -1)
    return y


def extract(key):
    batch, cell, zone = JOB["items"][key]
    args = JOB["a"]
    path = args.dest / (key + ".npz")
    if path.exists():
        with np.load(path) as a:
            return a["meta"].tolist()
    train = batch not in ("b12", "test")
    im = margins.get_image(key, batch)
    if train:
        rect = wrap.true_ranges(zone)
        grid = track_data.chart(w.metric._parse_curves(cell, ValueError, key), len(im))
    else:
        rect = wrap.net_ranges(zonecut.Zone(key, "v1", batch))
        grid = None
    rng = np.random.default_rng(200905 + crc32(key.encode()))
    examples = []
    labels = []
    meta = []
    for i, (left_x, r, a, b, pl, pr) in enumerate(track_data.clean_ranges(rect)):
        if r - left_x > 1750 or b - a < 1470:
            continue
        wins = [
            ya
            for ya in range(max(0, int(a // 1600) * 1600), min(int(b), len(im)), 1600)
            if min(ya + 1600, b, len(im)) - max(a, ya) > 1450
        ]
        if train and len(wins) > args.sample:
            wins = sorted(rng.choice(wins, args.sample, replace=False).tolist())
        for ya in wins:
            if train:
                lo = left_x + rng.uniform(-1.5, 1.5)
                hi = r + rng.uniform(-1.5, 1.5)
                truth = marked(grid, ya, lo, hi)
                labels.append(truth)
                count = int(((truth >= 0).sum(1) > 94).sum())
                visible = int(((truth >= 0).sum(1) >= 10).sum())
                volume = float((truth >= 0).sum() / (2 * H))
            else:
                count = visible = volume = -1
                lo, hi = left_x, r
            examples.append(picture(im, lo, hi, ya))
            meta.append((i, ya, lo, hi, a, b, pl, pr, count, visible, volume))
    x = np.asarray(examples, np.uint8).reshape(-1, H, W, C)
    y = np.asarray(labels, np.int16).reshape(-1, CAP, 2 * H)
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, x=x, y=y, meta=np.asarray(meta))
    temp.replace(path)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["train", "b12", "test"])
    p.add_argument("dest", type=Path)
    p.add_argument("--jobs", type=int, default=18)
    p.add_argument("--sample", type=int, default=10)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    t = time.monotonic()
    a.dest.mkdir(exist_ok=True, parents=True)
    modes = pd.read_csv(
        w.DATA
        / ("test_modes.csv" if a.split == "test" else "kaggle_ds/train-zone/crops.csv"),
        dtype=str,
    ).set_index("id")["mode"]
    items = {}
    if a.split == "train":
        for i in range(1, 12):
            tag = f"b{i:02d}"
            d = pd.read_csv(w.DATA / f"train_curves_{tag}.csv", dtype={"id": str})
            items.update({r.id: (tag, r.curves, r.zone) for r in d.itertuples()})
    else:
        for key in w.truth().index if a.split == "b12" else modes.index:
            items[key] = (a.split, None, None)
    JOB.update(a=a, items=items)
    ids = sorted(items, key=lambda k: (items[k][0], k))[: a.limit]
    picture(np.ones((4, 10, 3), np.uint8), 1.0, 8.0, 0)
    rows = []
    with w.fork().Pool(a.jobs, maxtasksperchild=55) as pool:
        for j, (key, res) in enumerate(
            zip(ids, pool.imap(extract, ids, chunksize=1)), 1
        ):
            rows.extend(
                (key, items[key][0], modes.at[key], k, *v) for k, v in enumerate(res)
            )
            if j % 300 == 0 or j == len(ids):
                print(
                    f"{j}/{len(ids)} wells, {len(rows)} panels in {time.monotonic() - t:.1f}s"
                )
    d = pd.DataFrame(
        rows,
        columns="id batch mode index region ya l r top bot p0 p1 count visible mass".split(),
    )
    d[["region", "ya", "count", "visible"]] = d[
        ["region", "ya", "count", "visible"]
    ].astype("i")
    d.to_parquet(a.dest / "panels.parquet", index=False)
    print(d.groupby("mode")["count"].describe())


if __name__ == "__main__":
    main()
