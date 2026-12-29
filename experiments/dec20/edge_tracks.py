"""Locate track strips for the two-border detector on a complete scan.

The section model emits the edges of the evaluation zones, which are
usually 25 pixels outside the scale. At the two outer edges of a page this
location can be beyond the image, so consider a scale against the page too.
"""

import argparse
from pathlib import Path
import time

import cv2
from PIL import Image
import numpy as np
import pandas as pd

import agreement
import archive
import two_sides as ts
import wells as w
import zonecut

JOB = {}
STRIDE = 384


def candidates(model, y):
    marker, lo, hi, maps, edges = model.section(y)
    result = []
    for side in range(2):
        # The two zone maps often see the same physical frame, once as
        # the end of the left track and once as the start of its neighbour.
        values = []
        for j in (side, 1 - side):
            for pos, conf, _ in edges[j]:
                v = pos + (1 - 2 * j) * 25
                if v < 0.1 or v >= model.W:
                    continue
                scale = conf if side == j else 0.65 * conf
                if scale >= 0.115:
                    values.append((v, scale, int(j != side)))
        values.append(((2.0 if side == 0 else model.W - 4.0), 0.48, 2))
        ordered = []
        for v in sorted(values, key=lambda item: -item[1]):
            if not any(abs(q[0] - v[0]) < 10.0 for q in ordered):
                ordered.append(v)
        result.append(ordered[:13])
    return [
        (round(left_x, 2), round(r, 2), pl, pr, kind, k, lo, hi)
        for left_x, pl, kind in result[0]
        for r, pr, k in result[1]
        if 86 <= r - left_x <= 1770
    ]


def ranges(key):
    a = JOB["a"]
    curves = archive.load(a.source, key, allow_empty=True)
    z = zonecut.Zone(key, "v1", "test" if a.test else "b12")
    bins, slots, paths = agreement.raster(curves, (z.H + 1599) // 1600)
    by_sec = {}
    records = []
    tiles = set()
    for key0, slot, q in zip(bins, slots, paths):
        yy = np.flatnonzero(q[:, 0] <= q[:, 1])
        if len(yy) < 25:
            continue
        ya = key0 * 1600
        coord = yy * 2 + ya + 1
        row = coord[len(yy) // 2]
        marker = z.section(row)[0]
        if marker not in by_sec:
            by_sec[marker] = candidates(z, row)
        x = q[yy]
        edge = np.sort(x.ravel())
        left, right = edge[len(edge) // 35], edge[-1 - len(edge) // 35]
        actual_l, actual_r = edge[0], edge[-1]
        options = []
        for left_x, r, pl, pr, j, k, top, bot in by_sec[marker]:
            if left < left_x - 19.0 or right > r + 19.0:
                continue
            if actual_l > left_x + 24.0 and actual_r < r - 24.0:
                continue
            # Narrower scales containing the pen are usually correct.
            # Avoid attaching unrelated adjacent tracks to the same curve.
            reach = max(0.0, left_x - actual_l, actual_r - r)
            price = (
                np.sqrt(pl * pr)
                / (r - left_x) ** 0.6
                / (1.0 + max(0.0, reach - 20.0) * 0.003)
            )
            options.append((price, left_x, r, pl, pr, j, k, top, bot))
        accepted = []
        max_price = 0.0
        for value in sorted(options, reverse=True):
            _, left_x, r, pl, pr, j, k, top, bot = value
            if accepted and any(abs(left_x - u) + abs(r - v) < 20 for u, v in accepted):
                continue
            if accepted and value[0] < 0.58 * max_price:
                continue
            near = (
                ((x[:, 0] <= left_x + 25.0) | (x[:, 1] >= r - 25.0))
                & (coord >= top - 5)
                & (coord <= bot + 5)
            )
            if not near.any():
                continue
            if not accepted:
                max_price = value[0]
            accepted.append((left_x, r))
            records.append(
                (ya, slot, left_x, r, pl, pr, j, k, top, bot, len(yy), int(near.sum()))
            )
            starts = (coord[near] // STRIDE) * STRIDE - 64
            for start in np.unique(starts):
                tiles.add((left_x, r, start))
            if len(accepted) >= 2:
                break
    # Always include scales where the earlier decoder proposed a line.
    for left_x, r, y in JOB["extra"].get(key, []):
        tiles.add((left_x, r, int(y // STRIDE) * STRIDE - 64))
    return key, records, sorted(tiles)


def prepare(a, keys):
    from rim import candidate_table

    df = candidate_table("test" if a.test else "val")
    groups = {key: tab[["l", "r", "y"]].to_numpy() for key, tab in df.groupby("id")}
    JOB.update(extra=groups)
    ranges(keys[-1])
    with w.fork().Pool(a.jobs) as pool:
        groups = pool.map(ranges, keys, chunksize=1)
    summary = pd.DataFrame(
        [(key, *row) for key, rows, _ in groups for row in rows],
        columns="""
              id ya slot l r pl pr jl jr top bot rows touched""".split(),
    )
    summary.to_parquet(a.dest / "scales.parquet", index=False)
    tiles = pd.DataFrame(
        [(key, *row) for key, _, rows in groups for row in rows],
        columns="id l r start".split(),
    )
    tiles.to_parquet(a.dest / "tiles.parquet", index=False)
    t = summary[(summary.jl == 2) | (summary.jr == 2)]
    print(
        len(summary),
        "ranges",
        len(t),
        "outer",
        len(tiles),
        "tiles",
        round(len(tiles) * ts.HEIGHT * ts.WIDTH * 3 / 2**30, 2),
        "GiB",
    )


def data(key):
    coords = JOB["plan"][key]
    dst = JOB["a"].dest / (key + ".npz")
    if dst.exists():
        with np.load(dst) as z:
            if not np.array_equal(coords, z["coords"]):
                raise ValueError(key)
        return len(coords)
    with Image.open(JOB["paths"][key]) as im:
        mode = {"1": 0, "P": 1, "L": 1, "RGB": 2, "RGBA": 3}[im.mode]
        pix = np.asarray(im.convert("RGB"))
    x = np.stack([ts.pixels(pix, left_x, r, int(s)) for left_x, r, s in coords])
    with dst.with_suffix(".tmp").open("wb") as f:
        np.savez(f, x=x, coords=coords, mode=mode)
    dst.with_suffix(".tmp").replace(dst)
    return len(x)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--test", action="store_true")
    p.add_argument("--jobs", type=int, default=22)
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    start = time.monotonic()
    a.dest.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(0)
    JOB.update(a=a)
    keys = archive.ids(a.source)
    keys.sort(key=lambda k: -(a.source / (k + ".npz")).stat().st_size)
    if not (a.dest / "tiles.parquet").is_file():
        prepare(a, keys)
    if a.plan:
        return
    d = pd.read_parquet(a.dest / "tiles.parquet")
    folders = ["test_images_01", "test_images_02"] if a.test else ["train_images_b12"]
    plan = {k: g[["l", "r", "start"]].to_numpy() for k, g in d.groupby("id")}
    paths = {q.stem: q for f in folders for q in (w.DATA / f).glob("*.tif")}
    JOB.update(plan=plan, paths=paths)
    keys = sorted(plan, key=lambda k: -len(plan[k]))
    total = 0
    with w.fork().Pool(a.jobs) as pool:
        for i, v in enumerate(pool.imap_unordered(data, keys, chunksize=1), 1):
            total += v
            if i % 100 == 0 or i == len(keys):
                print(f"{i} scans {total} tiles, {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
