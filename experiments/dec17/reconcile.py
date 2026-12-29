"""Correct sustained disagreements between traced curves and independent image views."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment

import bundle
import joint
import polish
import wells as w


JOB = {}
VIEWS = ("normal", "reflect", "reverse", "both")


def correspond(coords, weights):
    """Align model channels to one image view before considering the input trace."""
    if coords.shape != weights.shape or not np.isfinite(coords).all() or not np.isfinite(weights).all():
        raise ValueError("Incomplete image predictions")
    row = np.arange(coords.shape[1])
    strongest = weights.mean((-1, -2)).argmax(0)
    ref = coords[strongest, row]
    qref = weights[strongest, row]
    aligned = []
    for x, q in zip(coords, weights):
        d2 = (ref[:, :, None, ::4] - x[:, None, :, ::4]) ** 2
        quality = np.sqrt(qref[:, :, None, ::4] * q[:, None, :, ::4])
        merit = (np.exp(-d2 / 24.0) * quality).mean(-1)
        cols = np.array([linear_sum_assignment(-s)[1] for s in merit])
        aligned.append((x[row[:, None], cols], q[row[:, None], cols]))
    x = np.array([a for a, _ in aligned])
    q = np.array([b for _, b in aligned])
    mid = np.median(x, axis=0)
    trust = q / (1.0 + ((x - mid) / 3.0) ** 2)
    return np.average(x, axis=0, weights=trust + 0.006), q.mean(0), trust.mean(0)


def profiles(key, a):
    tag = "test" if a.test else "validation"
    file = key + ".npz"
    with np.load(a.root / "group" / tag / file) as z:
        prior, slots, info = z["prior"], z["slots"], z["info"]
    with np.load(a.root / "high" / tag / file) as z:
        centers = z["center"]
    counts, coords, weights = [], [], []
    for offset in a.offsets:
        for view in VIEWS:
            with np.load(a.views / f"offset{offset}-{view}" / file) as z:
                trace = z["trace"].astype(np.float32)
                counts.append(z["count"])
            coords.append(trace[..., 0] + offset)
            weights.append(trace[..., 1])
    pred, presence, trust = correspond(np.stack(coords), np.stack(weights))
    # The joint model estimates both stroke positions and how many are present.
    # Restrict the correction to the log types represented in its training set.
    counts = np.mean(counts, axis=0)
    active = ((slots >= 0).sum(1) >= 6) & (counts[:, 7:9].sum(1) > 0.40)
    use = (slots >= 0) & active[:, None]
    if not np.any(use):
        return None
    rows, cols, _ = joint.align(prior, pred[:, :, 1::2], presence[:, :, 1::2])
    absolute = pred + centers[:, None, :]
    start = np.broadcast_to(info[:, :1], slots.shape)
    meta = np.column_stack([(start[use] / w.W).astype(int), slots[use]])
    return meta, absolute[rows, cols][use], trust[rows, cols][use]


def correction(dx, q, gain=2.0, sigma=3.0, threshold=1.6):
    # Estimate the local offset of a stroke, preserving rapid changes in shape
    # already present in the input curves. Small residuals receive no correction.
    density = gaussian_filter1d(q, sigma, axis=1)
    delta = gaussian_filter1d(dx * q, sigma, axis=1) / np.maximum(0.04, density)
    weight = np.clip(density * gain, 0.0, 1.0)
    weight *= np.clip((np.abs(delta) - threshold) / 2.0, 0.0, 1.0)
    return delta.clip(-24.0, 24.0) * weight


def apply(curves, model, a):
    if model is None:
        return curves
    meta, target, trust = model
    pts, lim, sid, x = bundle.info(curves)
    ix, ids, *_ = polish.index_rows(pts, lim, sid, meta, True)
    depth = (meta[:, 0:1] * w.W + np.arange(w.W // 2) * 2).clip(max=x.shape[1] - 1)
    prev = x[meta[:, 1:2], depth]
    diff = target - prev
    usable = np.isfinite(prev) & (np.abs(diff) < 34.0) & (depth < x.shape[1] - 1)
    dx = np.where(usable, diff, 0.0)
    move = correction(dx, trust * usable, a.gain, a.sigma, a.threshold)
    j = ((pts[ix, 1] % w.W) * 0.5).clip(0.0, w.W // 2 - 1.001)
    left = j.astype(int)
    change = move[ids, left] + (j - left) * (move[ids, left + 1] - move[ids, left])
    out = pts.copy()
    out[ix, 0] = np.round(out[ix, 0] + change, 2)
    return bundle.split(out, lim, sid, len(curves))


def write(row):
    key, cell = row
    if key not in JOB["selected"]:
        return row
    a = JOB["args"]
    return key, w.pack(apply(w.parse(cell), profiles(key, a), a))


def score(key):
    a = JOB["args"]
    labels = JOB["labels"]
    truth = w.metric._parse_curves(labels.at[key, "curves"], ValueError, key)
    zone = np.asarray(json.loads(labels.at[key, "zone"]))
    curves = w.parse(JOB["pred"][key])
    base = w.measure(truth, curves, zone)
    value = base
    if key in JOB["selected"]:
        value = w.measure(truth, apply(curves, profiles(key, a), a), zone)
    return {"id": key, "base": base, "reconciled": value}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("root", type=Path)
    parser.add_argument("views", type=Path)
    parser.add_argument("family", type=Path)
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--offsets", nargs="+", type=int, default=[0])
    parser.add_argument("--gain", type=float, default=2.0)
    parser.add_argument("--sigma", type=float, default=3.0)
    parser.add_argument("--threshold", type=float, default=1.6)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    if a.test and not a.write:
        parser.error("Test mode requires --write")
    fam = pd.read_csv(a.family, dtype={"id": str})
    tag = "test" if a.test else "validation"
    keep = (fam.tag == tag) & (fam.windows >= 4) & (fam.p7 + fam.p8 > 0.5)
    selected = set(fam.loc[keep, "id"])
    JOB.update(args=a, selected=selected)
    if a.write:
        with w.fork().Pool(a.jobs) as pool:
            w.dump_zip(pool.imap(write, w.read_zip(a.name, a.test), chunksize=1), a.save)
    else:
        labels = w.truth()
        frame = w.roster(labels.index)
        frame = frame[~frame.reserved]
        pred = {k: cell for k, cell in w.read_zip(a.name) if k in frame.index}
        keys = sorted(frame.index, key=lambda k: (k not in selected, -len(pred[k])))
        JOB.update(labels=labels, pred=pred)
        with w.fork().Pool(a.jobs) as pool:
            data = pool.map(score, keys, chunksize=1)
        stats = frame.join(pd.DataFrame(data).set_index("id"))
        w.report(stats, ["reconciled"], bootstrap=True)
        stats.to_csv(a.save)
    print(f"Saved {a.save}")


if __name__ == "__main__":
    main()
