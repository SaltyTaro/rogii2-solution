"""Wide colour profiles linking an existing trace to the two image predictors.

Use only the input curves and the TIFF for the features. A separate pass
constructs the labelled coverage targets and never runs on held-out wells.
"""

import argparse
import json
from pathlib import Path
import sys
import time

from numba import njit
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dec17"))
import bundle
import dense
import groups
import joint
import reconcile
import strips as st
import wells as w

R, L = 16, w.W // 2
N = 2 * R + 1
G, C = 24, 13
WIDTH = G + C * N
PAL = dense.palette()
JOB = {}


def files(root, tag, key, variant):
    if variant == "old":
        return [
            root / "old" / tag / v / (key + ".npz")
            for v in ("original", "reflect", "reverse", "both")
        ]
    if variant == "paired":
        return [
            root / "paired" / tag / ("offset0-" + v) / (key + ".npz")
            for v in reconcile.VIEWS
        ]
    raise ValueError(variant)


def paths(root, tag, key, prior, variant):
    coords, quality, counts = [], [], []
    for path in files(root, tag, key, variant):
        with np.load(path) as z:
            x, q = np.moveaxis(z["trace"].astype(np.float32), -1, 0)
            counts.append(z["count"])
        coords.append(x)
        quality.append(q)
    # First align image views to each other, then assign the channels to
    # the submitted curves. Also retain each independent prior assignment.
    x, q, support = reconcile.correspond(np.stack(coords), np.stack(quality))
    r, cols, fit = joint.align(prior, x[:, :, 1::2], q[:, :, 1::2])
    consensus = x[r, cols]
    confidence = support[r, cols]
    conf_vote = []
    individual = []
    for x0, q0 in zip(coords, quality):
        row, col, _ = joint.align(prior, x0[:, :, 1::2], q0[:, :, 1::2])
        individual.append(x0[row, col])
        conf_vote.append(q0[row, col])
    xx = np.array(individual)
    center = np.median(xx, axis=0)
    strength = np.array(conf_vote) / (1 + ((xx - center) / 4.5) ** 2)
    vote = np.average(xx, axis=0, weights=strength + 0.01)
    return np.stack([consensus, vote, confidence, strength.mean(0)], axis=-1), np.mean(
        counts, axis=0
    )


@njit(cache=True)
def colour_features(x, old, paired, center, pixels):
    # Estimate the fraction of each ink belonging to each trajectory over
    # a complete window. Suppress the grey grid and unmarked paper.
    n = len(x)
    own = np.zeros((n, 125))
    total = np.zeros(125)
    for i in range(n):
        for t in range(L):
            if not np.isfinite(x[i, t]):
                continue
            xo = x[i, t] - center[t] + groups.HALF
            for k in range(max(0, int(xo) - 3), min(groups.WD, int(xo) + 5)):
                val = max(0.0, 1.0 - abs(k - xo) * 0.27)
                for row in range(2):
                    color = pixels[t, k, row]
                    own[i, color] += val
                    total[color] += val
    out = np.zeros((n, L, WIDTH), np.uint8)
    for i in range(n):
        style = np.zeros(125)
        for j in range(125):
            r, g, b = PAL[j]
            if r == g == b and r > 0:
                continue
            style[j] = min(1.0, 2.1 * own[i, j] / (total[j] + 4))
        for t in range(L):
            if not np.isfinite(x[i, t]):
                continue
            row = out[i, t]
            base = round(x[i, t])
            row[0] = 255
            row[1] = st.cap(128 + 240 * (x[i, t] - base))
            for k, jump in enumerate((-14, -5, -2, -1, 1, 2, 5, 14)):
                q = max(0, min(L - 1, t + jump))
                d = x[i, q] - x[i, t] if np.isfinite(x[i, q]) else 0.0
                row[2 + k] = st.cap(128 + 11 * d / (abs(jump) ** 0.45))
            row[10] = st.cap(128 + 5 * (x[i, t] - center[t]))
            row[11] = st.cap(n * 28)
            for m in range(2):
                for k in range(2):
                    model = old if m == 0 else paired
                    row[12 + 2 * m + k] = st.cap(128 + 7 * (model[i, t, k] - x[i, t]))
                    row[16 + 2 * m + k] = st.cap(255 * model[i, t, k + 2])
            for k, color in enumerate((0, 4, 20, 100)):
                row[20 + k] = st.cap(255 * style[color])
            for k in range(N):
                u = base + k - R
                col = u - center[t] + groups.HALF
                if not 0 <= col < groups.WD:
                    continue
                loc = G + k
                a = pixels[t, col, 1]
                b = pixels[t, col, 0]
                c = pixels[min(L - 1, t + 1), col, 0]
                for j in range(3):
                    row[loc + j * N] = PAL[a, j]
                    row[loc + (3 + j) * N] = (int(PAL[b, j]) + int(PAL[c, j])) // 2
                row[loc + 6 * N] = st.cap(255 * style[a])
                row[loc + 7 * N] = st.cap(127.5 * (style[b] + style[c]))
                for m in range(2):
                    for j in range(2):
                        model = old if m == 0 else paired
                        v = np.exp(-(((model[i, t, j] - u) / 4.0) ** 2))
                        row[loc + (8 + 2 * m + j) * N] = st.cap(
                            255 * v * (0.3 + 0.7 * model[i, t, 2 + j])
                        )
            for j in range(n):
                if i == j or not np.isfinite(x[j, t]):
                    continue
                d = x[j, t] - base + R
                for k in range(max(0, int(d) - 3), min(N, int(d) + 5)):
                    pos = G + 12 * N + k
                    row[pos] = st.cap(
                        row[pos] + 115 * max(0.0, 1.0 - abs(k - d) * 0.32)
                    )
    return out


@njit(cache=True)
def distances(x, ya, start, end, g):
    out = np.full((L, N), 255, np.uint8)
    d2 = np.full((L, N), 144.0, np.float32)
    for a, b in g:
        j = int((b - ya) * 0.5)
        for t in range(max(0, j - 4), min(L, j + 6)):
            if not np.isfinite(x[t]):
                continue
            rx = a - round(x[t]) + R
            if rx < -10 or rx >= N + 10:
                continue
            dy = b - ya - 2 * t
            for k in range(max(0, int(rx) - 9), min(N, int(rx) + 11)):
                d2[t, k] = min(d2[t, k], (k - rx) ** 2 + dy * dy)
    for t in range(L):
        if np.isfinite(x[t]) and start <= 2 * t + ya <= end:
            for k in range(N):
                out[t, k] = min(254, round(16 * np.sqrt(d2[t, k])))
    return out


def labels(key, x, meta):
    sol = JOB["gt"]
    gt = w.metric._Parts(w.metric._parse_curves(sol.at[key, "curves"], ValueError, key))
    zone = dict(st.mu.zone_windows(np.asarray(json.loads(sol.at[key, "zone"]), float)))
    matched = JOB["pairs"][key]
    target = np.full((len(meta), L, N), 255, np.uint8)
    for i, (window, slot) in enumerate(meta):
        ya = window * w.W
        j = matched.get((ya, slot), -1)
        if j >= 0:
            z = zone[ya]
            g = w.metric._clip_window(gt.curves[j], z)
            target[i] = distances(x[i], ya, z[:, 1].min(), z[:, 3].max(), g)
    return target


def make(key):
    a, tag = JOB["args"], JOB["tag"]
    folder = a.dest / key
    if (folder / "meta.npy").exists():
        return len(np.load(folder / "meta.npy"))
    folder.mkdir(exist_ok=True, parents=True)
    with np.load(a.root / "group" / tag / (key + ".npz")) as z:
        prior, slots = z["prior"], z["slots"]
        starts = z["info"][:, 0].astype(int)
    with np.load(a.root / "high" / tag / (key + ".npz")) as z:
        centers = z["center"]
    pix = np.load(a.root / "high" / tag / (key + ".npy"), mmap_mode="r")
    net1, counts = paths(a.root, tag, key, prior, "old")
    net2, counts2 = paths(a.root, tag, key, prior, "paired")
    allowed = ((slots >= 0).sum(1) >= 6) & ((counts + counts2)[:, 7:9].sum(1) > 0.8)
    rows, channels = np.nonzero((slots >= 0) & allowed[:, None])
    meta = np.column_stack((starts[rows] // w.W, slots[rows, channels]))
    if not len(meta):
        return 0
    if len(set(map(tuple, meta))) != len(meta):
        raise ValueError("Duplicated slots")
    yy = starts[rows, None] + np.arange(L) * 2
    raster = bundle.info(w.parse(JOB["pred"][key]))[-1]
    x = raster[meta[:, 1:2], yy.clip(max=raster.shape[1] - 1)]
    x[yy >= raster.shape[1]] = np.nan
    out = np.empty((len(meta), L, WIDTH), np.uint8)
    for i in np.flatnonzero(allowed):
        ix = np.flatnonzero(rows == i)
        ch = channels[ix]
        ns = [n[i, ch].copy() for n in (net1, net2)]
        for v in ns:
            v[:, :, :2] += centers[i, :, None]
        out[ix] = colour_features(x[ix], *ns, centers[i], pix[i])
    if key in JOB["train"]:
        np.save(folder / "distance.npy", labels(key, x, meta))
    np.save(folder / "input.npy", out)
    np.save(folder / "meta.npy", meta)
    return len(meta)


def eligible(source, tag):
    df = pd.read_csv(source, dtype={"id": str})
    df = df[(df.tag == tag) & (df.windows >= 4) & (df.p7 + df.p8 > 0.5)]
    if tag == "test":
        modes = pd.read_csv(w.DATA / "test_modes.csv", dtype=str).set_index("id")[
            "mode"
        ]
    elif tag == "validation":
        modes = w.roster(pd.Index(df.id))["mode"]
    else:
        raise ValueError(tag)
    return sorted(set(df.id) & set(modes[modes.isin(["RGB", "RGBA"])].index))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--family", type=Path, default=w.DATA / "dec17/family.csv")
    parser.add_argument("--audit", default="d18_base")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--features-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=14)
    a = parser.parse_args()
    start = time.monotonic()
    tag = "test" if a.test else "validation"
    selected = set(eligible(a.family, tag))
    pred = {k: v for k, v in w.read_zip(a.name, a.test) if k in selected}
    if set(pred) != selected:
        raise ValueError("Missing wells")
    JOB.update(tag=tag, pred=pred, args=a, train=set())
    if not a.test and not a.features_only:
        train = sorted(
            selected
            - set((w.DATA / "rounds/lockbox-v4-pool8.txt").read_text().split())
        )
        audit = pd.read_parquet(w.DATA / "audit" / a.audit / "pred.parquet")
        pair = {
            k: dict(zip(zip(g.ya, g.pi), g.gi))
            for k, g in audit.groupby("id")
            if k in train
        }
        JOB.update(train=set(train), gt=w.truth().loc[train], pairs=pair)
    keys = sorted(pred, key=lambda k: -len(pred[k]))
    first = next((k for k in reversed(keys) if k in JOB["train"]), keys[-1])
    total = make(first)
    keys.remove(first)
    print(f"First well {first}, {total} traces in {time.monotonic() - start:.1f}s")
    with w.fork().Pool(a.jobs) as pool:
        for i, count in enumerate(pool.imap_unordered(make, keys, chunksize=1)):
            total += count
            if (i + 2) % 20 == 0:
                print(
                    f"{i + 2} wells {total} traces in {time.monotonic() - start:.1f}s"
                )
    print(f"Finished {total} traces in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
