"""Condition two-axis corrections on the full probability map of one pen.

Each curve has one pen assignment for the entire window. The image evidence
includes colour, competing pens, uncertainty across image orientations and
coverage at two tolerances, on both sides of the current line.
"""

import argparse
from pathlib import Path
import time
from numba import njit
import numpy as np
import pandas as pd

import archive
import axis
import bundle
import contours
import history
import joint
import pen_apply
import strips as st
import tent as t
import wells as w

RADIUS = 8.0
LIMIT = 17.0
MAX = (12.0, 4.8)
JOB = {}


@njit(cache=True)
def lookup(heat, center, k, pen, x, y, c):
    h = min(799, max(0, int(np.rint(y * 0.5))))
    z = 0.5 * (x - center[k, h] + 47.5)
    if z < 0 or z >= 47:
        return 0
    j = int(z)
    return (1.0 - z + j) * heat[k, pen, h, j, c] + (z - j) * heat[k, pen, h, j + 1, c]


@njit(cache=True)
def fields(p, lim, ix, kid, pens, heat, center, raw, prior, style):
    out = np.zeros((len(ix), history.WIDTH), np.uint8)
    group = 0
    for i, index in enumerate(ix):
        k, pen = kid[i], pens[i]
        while lim[group + 1] <= index:
            group += 1
        x, y0 = p[index]
        y = y0 % 1600
        a, b = int(round(x)), int(round(y))
        row = out[i]
        row[0] = 255
        row[1] = 20 + 30 * pen
        row[2] = st.cap(128 + 240 * (x - a))
        row[3] = st.cap(128 + 240 * (y - b))
        for z, jump in enumerate((-11, -5, -2, -1, 1, 2, 5, 11)):
            j = min(lim[group + 1] - 1, max(lim[group], index + jump))
            size = 1.0 / abs(jump) ** 0.63
            row[4 + z] = st.cap(128 + 13 * size * (p[j, 0] - x))
            row[12 + z] = st.cap(128 + 13 * size * (p[j, 1] - y0))
        row[20] = st.cap(12 * (index - lim[group]))
        row[21] = st.cap(12 * (lim[group + 1] - index - 1))
        row[22] = st.cap(4 * y)
        row[23] = st.cap(4 * (1600 - y))
        for z, jump in enumerate((-6, -3, -1, 0, 1, 3, 6)):
            j = min(lim[group + 1] - 1, max(lim[group], index + jump))
            h = min(799, max(0, int(np.rint((p[j, 1] - y0 + y) / 2))))
            u = prior[k, pen, h, 0] + center[k, h]
            row[24 + z] = st.cap(128 + 8 * (u - p[j, 0]))
            row[31 + z] = st.cap(128 + 7 * (p[j, 1] - y0))
        mid = min(799, max(0, int(np.rint(y / 2))))
        row[38] = st.cap(128 + 4 * (x - center[k, mid]))
        row[39] = 50 + 75 * style
        expected = (0, 0, 4, 4, 100, 100, 20, 20)[pen]
        if pen == 7 and style == 1:
            expected = 62
        for axisid in range(2):
            for j in range(history.SPAN):
                dx = (j - contours.R) * 2 if axisid == 0 else 0
                dy = (j - contours.R) if axisid else 0
                xx, yy = a + dx, b + dy
                loc = history.G + axisid * history.C * history.SPAN + j
                h = min(799, max(0, (yy + 1) // 2))
                u = xx - center[k, h] + 64
                if 0 <= u < 128:
                    code = raw[k, h, u, 1 - (yy % 2)]
                    row[loc + 7 * history.SPAN] = 255 * int(code == expected)
                    row[loc + 8 * history.SPAN] = 255 * int(code != 124 and code != 62)
                for channel in range(4):
                    row[loc + channel * history.SPAN] = st.cap(
                        lookup(heat, center, k, pen, xx, yy, channel)
                    )
                for offset, d in enumerate((-3, 3)):
                    x1 = xx + (d if axisid else 0)
                    y1 = yy + (0 if axisid else d)
                    row[loc + (4 + offset) * history.SPAN] = st.cap(
                        lookup(heat, center, k, pen, x1, y1, 1)
                    )
                    row[loc + (9 + offset) * history.SPAN] = st.cap(
                        lookup(heat, center, k, pen, x1, y1, 2)
                    )
                best = 0.0
                z = int(round((xx - center[k, h] + 47.5) * 0.5))
                if 0 <= z < 48:
                    for other in range(8):
                        if other != pen:
                            best = max(best, heat[k, other, h, z, 2])
                row[loc + 6 * history.SPAN] = st.cap(best)
                v = xx - prior[k, pen, h, 0] - center[k, h]
                row[loc + 11 * history.SPAN] = st.cap(
                    255 * prior[k, pen, h, 1] / (1.0 + 0.085 * v * v)
                )
    return out


def locate(p, lim, s, grid, slot, ya, center, prior):
    orig = pen_apply.raster_rows(grid, slot, ya)
    padded = np.concatenate([prior, np.zeros_like(prior[:, :1])], axis=1)
    pos = padded[..., 0] + center[:, None, :]
    _, assigned, quality = joint.align(orig, pos, padded[..., 1])
    chosen = (
        ((slot >= 0).sum(1) >= 6)[:, None]
        & (slot >= 0)
        & (assigned < 8)
        & (quality > 0.075)
    )
    codes = ya[:, None] // w.W * 1000 + slot
    direct = np.full((1 + int(p[:, 1].max() // w.W)) * 1000 + 1000, -1, np.int32)
    ids, cols = np.nonzero(chosen)
    if len(np.unique(codes[chosen])) != len(ids):
        raise ValueError("Repeated assignments")
    direct[codes[chosen]] = np.arange(len(ids))
    ix = contours.selected(p, lim)
    owner = s[np.searchsorted(lim[1:], ix, side="right")]
    entry = direct[(p[ix, 1] // w.W).astype(int) * 1000 + owner]
    mask = entry >= 0
    h = entry[mask]
    return ix[mask], ids[h], assigned[ids[h], cols[h]]


def make(key):
    a = JOB["a"]
    root = a.dest / key
    root.mkdir(parents=True)
    curves = archive.load(a.source, key)
    p, lim, s, grid = bundle.info(curves)
    slot, ya, center, _ = pen_apply.get_meta(a.swath, key)
    with np.load(a.prior / (key + ".npz")) as d:
        prior = d["position"].astype("f")
        style = int(d["family"])
    ix, ids, pen = locate(p, lim, s, grid, slot, ya, center, prior)
    if key in JOB["train"]:
        part, pos = axis.locations(p, lim, ix)
        q = p[ix]
        normal = np.zeros_like(q)
        labels = []
        for k in (0, 1):
            normal[:, k] = 1.0
            y = t.targets(key, curves, q, part, s, pos, normal, RADIUS, MAX[k], LIMIT)
            normal[:, k] = 0.0
            if (y[:, t.SEARCH : -2 : t.N] > 0).any():
                raise ValueError("Translation error")
            labels.append(y if k else y[:, :-2])
        np.save(root / "target.npy", contours.pad(np.column_stack(labels)))
    heat = np.load(a.maps / (key + ".npy"), mmap_mode="r")
    raw = np.load(a.swath / (key + ".npy"), mmap_mode="r")
    x = fields(p, lim, ix, ids, pen, heat, center, raw, prior, style)
    np.save(root / "input.npy", contours.pad(x))
    np.save(root / "index.npy", ix)
    return len(ix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["source", "swath", "prior", "maps", "dest"]:
        parser.add_argument(name, type=Path)
    parser.add_argument("--jobs", type=int, default=13)
    parser.add_argument("--pairs", type=Path)
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--truth", type=Path)
    split.add_argument("--test", action="store_true")
    a = parser.parse_args()
    keys = sorted(
        pen_apply.select(a.swath, a.test, 0.91),
        key=lambda k: -(a.source / (k + ".npz")).stat().st_size,
    )
    train = set()
    if a.truth:
        train = set(archive.development(a.source)) & set(keys)
        pred = pd.read_parquet(a.pairs / "pred.parquet")
        pairs = {
            k: dict(zip(zip(g.ya, g.pi), g.gi))
            for k, g in pred.groupby("id")
            if k in train
        }
        t.JOB.update(args=a, pairs=pairs)
    JOB.update(a=a, train=train)
    t0 = time.monotonic()
    first = next((k for k in reversed(keys) if k in train), keys[-1])
    keys.remove(first)
    total = make(first)
    print(f"Prepared {first} in {time.monotonic() - t0:.1f}s")
    with w.fork().Pool(a.jobs) as pool:
        total += sum(pool.map(make, keys, chunksize=1))
    print(f"{total:,} vertices in {len(keys) + 1} wells, {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
