"""Candidate rows for changes of scale, including the earlier detector."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d
from scipy.spatial import cKDTree

import rim
import wells as w
import wrap

JOB = {}
COLUMNS = "p J PL PR pk_near npk dmin dmax_ Wph WJ Ln selected rim sd".split()


def old(test):
    d = rim.candidate_table("test" if test else "val")
    pr = pd.read_parquet(
        w.DATA / "dec19" / ("rim-test.parquet" if test else "rim-val.parquet")
    )
    if len(d) != len(pr) or not d.index.equals(pr.index):
        raise ValueError("Wrong table")
    d = d.join(pr)
    d["selected"] = d.index.isin(wrap.choose(d, 0.4).index)
    return d[["id", "ya", "slot", "l", "r", "yl", "yr", *COLUMNS]]


def peak(data):
    # The two sides of the line can be at different depths.
    p = data[:, :, :2]
    score = np.sqrt(
        p[:, :, 0] * maximum_filter1d(p[:, :, 1], 11, axis=1, mode="constant")
    )
    valid = (score > 0.185) & (
        score == maximum_filter1d(score, 5, axis=1, mode="constant")
    )
    valid[:, :24] = False
    valid[:, -24:] = False
    tile, left = np.nonzero(valid)
    right = (
        left
        + np.argmax(p[tile[:, None], left[:, None] + np.arange(-5, 6), 1], axis=1)
        - 5
    )

    def center(ix, side):
        y = ix[:, None] + np.arange(-1, 2)
        wt = p[tile[:, None], y, side] ** 2
        return np.sum(y * wt, 1) / np.maximum(1.0e-8, np.sum(wt, 1)) * 2.0 + 0.5

    return tile, center(left, 0), center(right, 1), score[tile, left]


def lookup(key):
    a = JOB["a"]
    with np.load(a.maps / (key + ".npz")) as t:
        coords = t["coords"]
        p = t["prob"].astype(np.float32)
    tile, yl, yr, score = peak(p)
    left_x, r, b = coords[tile].T
    yl += b
    yr += b
    ya = (np.minimum(yl, yr) // 1600) * 1600
    hits = pd.DataFrame(
        {
            "l": left_x,
            "r": r,
            "ya": ya.astype(np.int64),
            "yl": yl,
            "yr": yr,
            "peak": score,
        }
    )
    hits["y"] = (hits.yl + hits.yr) * 0.5
    hits = hits[
        (np.minimum(hits.yl, hits.yr) > hits.ya + 1.0)
        & (np.maximum(hits.yl, hits.yr) < hits.ya + 1598.0)
    ]
    scales = JOB["scales"].get(key)
    d = JOB["old"].get(key)
    if scales is not None and len(hits):
        near = hits.merge(scales, on=["l", "r", "ya"])
        near = near[(near.y >= near.top - 4) & (near.y <= near.bot + 4)].copy()
        near["prior"] = 0
    else:
        near = pd.DataFrame()
    if d is not None:
        o = d[["ya", "slot", "l", "r", "yl", "yr"]].copy()
        o["y"] = (o.yl + o.yr) * 0.5
        o["prior"] = 1
        if scales is not None:
            o = o.merge(scales, on=["l", "r", "slot", "ya"], how="left")
        near = pd.concat([near, o], ignore_index=True)
    if not len(near):
        return pd.DataFrame()
    near = near.reset_index(drop=True)

    # Associate all traces by the endpoints of the actual proposed line.
    def coords3(df):
        return np.column_stack([df.l / 3, df.r / 3, 0.5 * (df.yl + df.yr)])

    prior = np.zeros((len(near), len(COLUMNS)))
    fromslot = np.zeros(len(near))
    known = np.zeros(len(near))
    strength = np.zeros(len(near))
    gap = np.full(len(near), 99.0)
    check = np.zeros(len(near))
    if d is not None and len(d):
        arr = coords3(near)
        distance, index = cKDTree(coords3(d)).query(arr, k=5, distance_upper_bound=8.0)
        ps = np.r_[d.p.to_numpy(), 0.0]
        slots = d.slot.to_numpy()
        good = index < len(d)
        same = (np.r_[slots, -1][index] == near.slot.to_numpy()[:, None]) & good
        best = np.argmax((ps[index] + 0.19 * same) * np.exp(-distance * 0.16), axis=1)
        r0 = np.arange(len(near))
        pos = index[r0, best]
        valid = pos < len(d)
        prior[valid] = d[COLUMNS].to_numpy(float)[pos[valid]]
        gap[valid] = distance[r0, best][valid]
        known[valid] = 1.0
        strength = np.max(ps[index], axis=1)
        fromslot = same[r0, best].astype(int)
        check = (np.r_[d.selected.to_numpy(), False][index] & (distance <= 5)).any(1)
    for j, col in enumerate(COLUMNS):
        near["old_" + col] = prior[:, j]
    near["agrees"] = fromslot
    near["close"] = known
    near["distance"] = gap
    near["best_prior"] = strength
    near["already"] = check.astype(np.float32)
    # Read logits for the closest centre, retaining the full context on
    # either side of a row even for candidates of the original detector.
    points = np.column_stack((near.l * 1000, near.r * 1000, near.y))
    pos = np.column_stack(
        (coords[:, 0] * 1000, coords[:, 1] * 1000, coords[:, 2] + 256)
    )
    distance, ix = cKDTree(pos).query(points)
    if (distance > 225.0).any():
        raise ValueError(f"Missing strip {key} {distance.max()}")
    y = near.y.to_numpy()
    for label, depth, j in [
        ("L", near.yl, 0),
        ("R", near.yr, 1),
        ("forward", y, 2),
        ("back", y, 3),
        ("overL", near.yl, 4),
        ("overR", near.yr, 5),
        ("reachL", near.yl, 6),
        ("reachR", near.yr, 7),
    ]:
        i = np.rint((np.asarray(depth) - coords[ix, 2] - 0.5) / 2).astype(int)
        win = p[ix[:, None], np.clip(i[:, None] + np.arange(-10, 11), 0, 255), j]
        near[label] = win[:, 9:12].max(1)
        near[label + "mass"] = win[:, 7:14].mean(1)
        near[label + "outer"] = win[:, [0, 1, 2, 3, 4, 5, 15, 16, 17, 18, 19, 20]].max(
            1
        )
    near["joint"] = np.sqrt(near.L * near.R)
    near["peak"] = near.peak.fillna(near.joint) if "peak" in near else near.joint
    near["id"] = key
    near = near.drop(columns=["top", "bot"], errors="ignore").fillna(-1.0)
    keep = (
        (near.joint > 0.18)
        | (near.old_p > 0.07)
        | (near.old_J > 0.23)
        | (near.old_selected > 0)
    )
    # Prefer the original location only if its two heat maps are equally strong.
    u = near[keep].copy().reset_index(drop=True)
    u["strength"] = u.joint + 0.03 * u.prior + 0.18 * u.old_p
    order = np.argsort(-u.strength.to_numpy(), kind="stable")
    valid = np.zeros(len(u), bool)
    points = u[["l", "r", "y", "slot"]].to_numpy()
    groups = {}
    for i in order:
        l1, r1, t, j = points[i]
        g = groups.setdefault((l1, r1, j), [])
        if all(abs(x - t) > 4.0 for x in g):
            g.append(t)
            valid[i] = True
    return u[valid]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("data", "maps", "out"):
        p.add_argument(label, type=Path)
    p.add_argument("--test", action="store_true")
    p.add_argument("--jobs", type=int, default=21)
    a = p.parse_args()
    t = time.monotonic()
    scales = pd.read_parquet(a.data / "scales.parquet")
    d = old(a.test)
    JOB.update(
        a=a, scales=dict(list(scales.groupby("id"))), old=dict(list(d.groupby("id")))
    )
    keys = sorted(f.stem for f in a.maps.glob("*.npz"))
    covered = set(scales.id) | set(d.id)
    if not covered.issubset(keys):
        raise ValueError("Missing prediction")
    keys.sort(key=lambda k: -(a.maps / (k + ".npz")).stat().st_size)
    with w.fork().Pool(a.jobs) as pool:
        data = pd.concat(pool.map(lookup, keys, chunksize=1), ignore_index=True)
    data.to_parquet(a.out, index=False)
    print(
        f"{len(data)} potential lines on {data.id.nunique()} wells in {time.monotonic() - t:.1f}s"
    )
    print(pd.crosstab(pd.cut(data.joint, [0, 0.2, 0.4, 0.6, 0.8, 1.0]), data.prior))


if __name__ == "__main__":
    main()
