"""Compare the printed curves on a predicted scale with the current paths.

Every input is extracted from a submission, image or predicted scale. Scoring
labels are joined afterwards, at the original window and curve indices.
"""

import argparse
from pathlib import Path
import time
from numba import njit
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import archive
import panels as pa
from experiments.dec17 import strips as st
import wells as w

JOB = {}
H, W, K = pa.H, pa.W, pa.K


@njit(cache=True)
def shape(p, ends, s, slots, low, high, x0, x1, prob, count):
    # Sample each segment by arc length so steep and horizontal strokes
    # contribute in proportion to how much ink they contain.
    feat = np.zeros((len(slots), 21), np.float32)
    feat[:, 1] = 1.0e8
    for j in range(len(s)):
        i = s[j]
        f = feat[i]
        for r in range(ends[j], ends[j + 1] - 1):
            x, y = p[r]
            a, b = p[r + 1]
            dx = a - x
            dy = b - y
            length = np.sqrt(dx * dx + dy * dy)
            if length < 0.0001 or max(y, b) < low or min(y, b) >= high:
                continue
            m = max(1, int(np.ceil(length / 3)))
            weight = length / m
            for t in range(m):
                u = (t + 0.5) / m
                xx = x + dx * u
                yy = y + dy * u
                if yy < low or yy >= high:
                    continue
                f[0] += weight
                f[1] = min(f[1], xx)
                f[2] = max(f[2], xx)
                f[3] += weight * xx
                f[4] += weight * xx * xx
                edge = min(xx - x0, x1 - xx)
                f[5] += weight * (edge < 0)
                f[6] += weight * (edge < 7)
                f[7] += weight * (edge < 22)
                f[8] += weight * (edge < -22)
                f[9] += weight * (abs(dx) < 0.03 * length)
                f[10] += weight * (abs(dy) < 0.14 * length)
                f[11] += abs(dy) / m
                f[12] += weight * (length >= 50)
                f[13] += weight * (length < 4)
                ix = int(round(xx))
                iy = int(round(yy))
                if ix < 0 or iy < 0 or ix >= prob.shape[1] or iy >= len(prob):
                    continue
                v = float(prob[iy, ix])
                c = float(count[iy, ix])
                q = v
                for off in (-3, -1, 1, 3):
                    if 0 <= ix + off < prob.shape[1]:
                        q = max(q, float(prob[iy, ix + off]))
                        c = max(c, float(count[iy, ix + off]))
                    if 0 <= iy + off < len(prob):
                        q = max(q, float(prob[iy + off, ix]))
                f[14] += weight * v / 255
                f[15] += weight * q / 255
                f[16] += weight * (q > 145)
                f[17] += weight * (q < 32)
                f[18] += weight * min(255.0, c)
                f[19] += weight * (c >= 2)
                f[20] += weight * (c == 0)
    for r in feat:
        r[3:] /= max(r[0], 1.0)
        r[4] = np.sqrt(max(0.0, r[4] - r[3] * r[3]))
        r[1] -= x0
        r[2] = x1 - r[2]
        r[3] = (r[3] - x0) / (x1 - x0)
    return feat


NAMES = "length left_gap right_gap pos spread out edge close outside straight flat depth longstep little fg field strong blank cnt many empty".split()


def subset(points, lim, s, indices):
    # Only a small subset of the polyline parts reaches a given scale.
    slots, t = np.unique(s[indices], return_inverse=True)
    n = lim[indices + 1] - lim[indices]
    q = np.concatenate([points[lim[i] : lim[i + 1]] for i in indices])
    return q, np.r_[0, np.cumsum(n)], t.reshape(-1), slots


def score_weight(mat):
    if not mat.size:
        return 0.0
    return mat[linear_sum_assignment(-mat)].sum()


def match(frame, maps, keep):
    # All arrays here are bounded by a single scoring window. For every
    # trace, measure the loss of agreement with the image if it were absent.
    n = len(frame)
    x = frame.reshape(n, -1).astype(np.float32)
    lengths = x.sum(1)
    norm = lengths.clip(1)
    group = x.sum(0)
    unique = x * (group < 1.5)
    unique_n = unique.sum(1)
    inter = x @ x.T
    np.fill_diagonal(inter, 0)
    nearest = 2 * inter / (lengths + lengths[:, None]).clip(1)
    props = {
        "unique": unique_n / norm,
        "dup": nearest.max(1),
        "contained": inter.max(1) / norm,
        "covers": (inter / norm).max(1),
        "multi": (x @ (group >= 3).astype(np.float32)) / norm,
    }
    raw = maps.astype(np.float32) / 255
    raw *= keep[None, None, :, None]
    out = []
    for m in raw:
        scores = m[:K].reshape(K, -1)
        union = m[K].ravel()
        amount = scores.sum(1)
        overlap = x @ scores.T
        precision = overlap / norm[:, None]
        recall = overlap / amount.clip(1)
        dice = 2 * overlap / (lengths[:, None] + amount + 1)
        utility = np.maximum(0, dice - 0.23)
        matched = score_weight(utility)
        charge = np.array(
            [matched - score_weight(np.delete(utility, i, 0)) for i in range(n)]
        )
        best = dice.argmax(1)
        row = np.arange(n)
        cross = dice[:, best].copy()
        np.fill_diagonal(cross, 0)
        occupied = group > 0
        other = (scores[:, occupied].sum(1)[None, :] - unique @ scores.T) / amount.clip(
            1
        )
        unique_mass = (unique @ scores.T) / amount.clip(1)
        penalty = unique @ (1.0 - union)
        ink = x @ union
        u_ink = unique @ union
        v = union.reshape(H, W)
        peak = v.max(1) > 0.60
        hit = ((frame * v) > 0.45).any(2)
        rows = frame.any(2)
        ntr = m[:K].max(-1)
        confidence = (ntr > 0.50).sum(1) / max(1, keep.sum())
        r2 = np.maximum(0.0, recall - other)
        out.append(
            {
                "best": dice.max(1),
                "next": np.partition(dice, -2, axis=1)[:, -2],
                "prec": precision[row, best],
                "rec": recall[row, best],
                "cost": charge,
                "share": cross.max(0),
                "marginal": dice.max(1) - cross.max(0),
                "one": unique_mass.max(1),
                "solo": r2.max(1),
                "perpen": confidence[best],
                "npen": np.full(n, np.sum(confidence > 0.43)),
                "conf": np.full(n, confidence.sum()),
                "visibility": np.full(n, peak.sum() / max(1, keep.sum())),
                "sup": ink / norm,
                "covered": (x @ (union > 0.50).astype(np.float32)) / norm,
                "dark": (x @ (union < 0.09).astype(np.float32)) / norm,
                "supunique": u_ink / unique_n.clip(1),
                "against": penalty / norm,
                "line_coverage": hit.sum(1) / rows.sum(1).clip(1),
                "row_share": (hit & (hit.sum(0) == 1)).sum(1) / max(1, keep.sum()),
            }
        )
    for k in out[0]:
        props[k] = np.mean([v[k] for v in out], 0)
        if k in ("best", "cost", "marginal", "sup", "conf", "one"):
            props[k + "_std"] = np.std([v[k] for v in out], 0)
    return props


def support(curves, meta, raw, counts, prob, cnt):
    points, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    bot = np.maximum.reduceat(points[:, 1], lim[:-1])
    top = np.minimum.reduceat(points[:, 1], lim[:-1])
    xlo = np.minimum.reduceat(points[:, 0], lim[:-1])
    xhi = np.maximum.reduceat(points[:, 0], lim[:-1])
    records = []
    for i, box in enumerate(meta):
        x0, x1, start, y0, y1, pl, pr = box
        ya = int(start)
        lo, hi = max(ya, y0), min(ya + w.W, y1)
        left, right = pa.bounds(x0, x1)
        v = ya + 4 + np.arange(H) * 8
        live = (v >= lo) & (v < hi)
        near = (top < hi) & (bot >= lo)
        keys = np.unique(s[near & (xhi >= left) & (xlo <= right)])
        if not len(keys):
            continue
        # Include the other fragments belonging to the same slot, even
        # outside the crop. Removing a slot would also affect those parts.
        q, ends, t, slots = subset(
            points, lim, s, np.flatnonzero(near & np.isin(s, keys))
        )
        m = pa.raster(q, ends, t, lo, hi, left, right, ya, len(slots))
        m[:, ~live] = 0
        presence = m.any(2)
        rows = presence.sum(1)
        use = rows > 3
        if not use.any() or use.sum() > 8:
            continue
        features = shape(q, ends, t, slots, ya, ya + w.W, x0, x1, prob, cnt)[use]
        slots = slots[use]
        m = m[use]
        rows = rows[use]
        duration = rows / live.sum()
        majority = int((duration > 0.48).sum())
        desc = match(m, raw[i], live)
        count = counts[i]
        predicted = count @ np.arange(len(count))
        common = dict(
            i=i,
            ya=ya,
            x0=x0,
            x1=x1,
            y0=y0,
            y1=y1,
            pl=pl,
            pr=pr,
            width=x1 - x0,
            span=y1 - y0,
            live=live.sum(),
            n=int(len(m)),
            num=majority,
            mass=duration.sum(),
            avg=predicted,
            peak=count.max(),
            maximum=int(count.argmax()),
            excess=majority - predicted,
            surplus=duration.sum() - predicted,
            prob_less=count[:majority].sum(),
            prob_more=count[majority + 1 :].sum(),
            first=(lo - y0) < w.W,
            last=(y1 - hi) < w.W,
        )
        for k in ("best", "cost", "sup", "rec", "prec", "line_coverage", "one"):
            common[k + "_avg"] = desc[k].mean()
            common[k + "_high"] = desc[k].max()
        for j, slot in enumerate(slots):
            loc = np.flatnonzero(m[j].any(1))
            a = dict(
                common,
                slot=int(slot),
                duration=duration[j],
                first_row=loc[0],
                last_row=loc[-1],
                skipped=loc[-1] - loc[0] + 1 - len(loc),
                thickness=m[j].sum() / len(loc),
            )
            a.update(zip(NAMES, features[j]))
            a.update({k: v[j] for k, v in desc.items()})
            records.append(a)
    return records


def one(file):
    key = file.stem
    a = JOB["args"]
    prob, cnt = (
        st.PixelMap(key, st.JOB["files"][k], (0, 0)).m for k in ("probs", "cnt")
    )
    curves = archive.load(a.source, key)
    with np.load(file) as z:
        records = support(curves, z["meta"], z["maps"], z["counts"], prob, cnt)
    for a in records:
        a.update(
            id=key, mode=st.JOB["modes"][key], height=len(prob), wscan=prob.shape[1]
        )
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("maps", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--jobs", type=int, default=17)
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    st.init("test" if a.test else "train")
    JOB.update(args=a)
    paths = sorted(a.maps.glob("*.npz"), key=lambda f: -f.stat().st_size)
    t = time.monotonic()
    res = [one(paths[0])]
    print(f"First {len(res[0])} rows in {time.monotonic() - t:.1f}s")
    with w.fork().Pool(a.jobs) as pool:
        for j, r in enumerate(pool.imap_unordered(one, paths[1:], chunksize=1), 2):
            res.append(r)
            if j % 100 == 0 or j == len(paths):
                print(f"{j} wells in {time.monotonic() - t:.1f}s")
    df = pd.DataFrame([r for rows in res for r in rows])
    df = df.sort_values(["id", "i", "slot"]).reset_index(drop=True)
    df.to_parquet(a.result, index=False)
    print(df.shape, df.id.nunique())


if __name__ == "__main__":
    main()
