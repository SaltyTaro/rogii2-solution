"""Correct lateral trajectories from the wider colour profiles."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

import ribbons as r
import wells as w
import bundle
import polish

RECIPES = {
    # movement range, quadratic penalty, depth sigma, auxiliary influence
    "fine": (2.0, 0.005, 1.0, 0.0),
    "mid": (5.5, 0.001, 1.5, 0.0),
    "long": (9.0, 0.0003, 1.5, 0.0),
    "far": (14.0, 0.00008, 1.5, 0.0),
    "steady": (11.0, 0.00016, 3.5, 0.0),
    "direct": (12.0, 0.00014, 0.40, 0.0),
    "prior": (11.0, 0.00016, 1.2, 0.15),
    "center": (11.0, 0.00012, 1.25, 0.55),
    "tight": (6.0, 0.001, 0.45, 0.25),
    "reach": (15.5, 0.00002, 1.60, 0.0),
    "loose": (15.5, 0.0, 1.0, 0.0),
    "longer": (15.5, 0.00004, 2.8, 0.0),
    "point": (15.5, 0.00004, 0.55, 0.0),
}
# Combine the correction computed on the original with another model's
# subpixel offsets. Never use the updated trace to register the old profiles.
BLENDS = {
    "add": (1.0, 1.0),
    "partial": (0.55, 1.0),
    "replace": (0.0, 1.0),
    "agree": (0.85, 0.85),
    "greater": (1.0, 1.12),
    "conditional": (-1.0, 1.0),
}
JOB = {}


def shift(x, prediction, recipe):
    limit, cost, sigma, mix = RECIPES[recipe]
    valid = x[..., 0] > 0
    fraction = (x[..., 1].astype(np.float32) - 128) / 240.0
    delta = (
        np.arange(-r.R, r.R + 1, dtype=np.float32)[None, None, :] - fraction[..., None]
    )
    p = prediction[..., : r.N]
    if mix:
        center = uniform_filter1d(
            prediction[..., r.N :], 7, axis=2, mode="constant"
        ) * (7.0 / 3.89)
        p = (1.0 - mix) * p + mix * center
    merit = gaussian_filter1d(p, 0.70, axis=-1, mode="nearest") - cost * delta**2
    merit *= valid[..., None]
    merit = gaussian_filter1d(merit, sigma, axis=1)
    merit -= 0.10 * np.maximum(0.0, np.abs(delta) - limit) ** 2
    k = merit.argmax(-1)
    near = k.clip(1, r.N - 2)[..., None] + np.array([-1, 0, 1])
    a, b, c = np.moveaxis(np.take_along_axis(merit, near, axis=-1), -1, 0)
    d = 0.5 * (c - a) / np.maximum(2 * b - a - c, 1.0e-6)
    dx = k - r.R + d.clip(-0.5, 0.5) - fraction
    return np.where(valid, dx.clip(-limit, limit), 0.0)


def transfer(pts, ix, rows, field):
    j = ((pts[ix, 1] % w.W) / 2).clip(max=r.L - 1.001)
    m = j.astype(int)
    return field[rows, m] + (j - m) * (field[rows, m + 1] - field[rows, m])


def load_score(key, a):
    root = a.folder / key
    meta = np.load(root / "meta.npy")
    x = np.load(root / "input.npy", mmap_mode="r")
    pred = np.load(a.probs[0] / (key + ".npy")).astype(np.float32)
    for path in a.probs[1:]:
        pred += np.load(path / (key + ".npy"))
    pred /= len(a.probs)
    if pred.shape == (len(meta), r.L, 3 * r.N):
        precision, recall, center = np.split(pred, 3, axis=-1)
        pred = np.concatenate([0.5 * (precision + recall), center], -1)
    if pred.shape != (len(meta), r.L, 2 * r.N) or not np.isfinite(pred).all():
        raise ValueError(f"Bad profile for {key}")
    return meta, x, pred


def changes(key, pts, lim, sid, a):
    meta, x, pred = load_score(key, a)
    ix, rows, *_ = polish.index_rows(pts, lim, sid, meta, True)
    for method in a.recipes:
        field = shift(x, pred, method)
        yield method, ix, transfer(pts, ix, rows, field)


def edit(key, cell):
    a = JOB["args"]
    parent = w.parse(cell)
    curves = w.parse(JOB["anchor"][key]) if a.anchor else parent
    pts, sizes, sid = w.metric._flat(curves)
    current, n, s = w.metric._flat(parent)
    if not np.array_equal(sizes, n) or not np.array_equal(sid, s):
        raise ValueError("Curve structure mismatch")
    lim = np.r_[0, np.cumsum(sizes)]
    for name, ix, dx in changes(key, pts, lim, sid, a):
        for blend in a.blends:
            old, new = BLENDS[blend]
            q = current.copy()
            if old < 0:
                old = np.clip(1.0 - np.abs(dx) / 5.0, 0.2, 1.0)
            q[ix, 0] = (
                pts[ix, 0] + old * (current[ix, 0] - pts[ix, 0]) + new * dx
            ).round(2)
            field = name + "_" + blend if a.anchor else name
            yield field, bundle.split(q, lim, sid, len(curves))


def score(key):
    gt = JOB["gt"]
    truth = w.metric._parse_curves(gt.at[key, "curves"], ValueError, key)
    zone = np.asarray(json.loads(gt.at[key, "zone"]), float)
    cell = JOB["pred"][key]
    result = {"id": key, "base": w.measure(truth, w.parse(cell), zone)}
    if key in JOB["active"]:
        for name, curves in edit(key, cell):
            result[name] = w.measure(truth, curves, zone)
    return result


def write(row):
    key, cell = row
    if key not in JOB["active"]:
        return row
    ((_, output),) = edit(key, cell)
    return key, w.pack(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("folder", type=Path)
    p.add_argument("probs", nargs="+", type=Path)
    p.add_argument("--save", type=Path, required=True)
    p.add_argument("--recipes", choices=list(RECIPES), nargs="+", default=list(RECIPES))
    p.add_argument("--jobs", type=int, default=18)
    p.add_argument("--anchor")
    p.add_argument("--blends", choices=list(BLENDS), nargs="+", default=["add"])
    p.add_argument("--test", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    start = time.monotonic()
    active = {p.parent.name for p in a.folder.glob("*/meta.npy")}
    if not active:
        raise ValueError("No eligible curves")
    JOB.update(args=a, active=active)
    if a.anchor:
        JOB["anchor"] = {k: v for k, v in w.read_zip(a.anchor, a.test) if k in active}
    elif a.blends != ["add"]:
        p.error("Blending requires an anchor")
    if a.write:
        if len(a.recipes) * len(a.blends) != 1:
            p.error("One recipe required")
        with w.fork().Pool(a.jobs) as pool:
            w.dump_zip(
                pool.imap(write, w.read_zip(a.name, a.test), chunksize=1), a.save
            )
        return
    if a.test:
        p.error("Use --write for test")
    gt = w.truth()
    roster = w.roster(gt.index)
    dev = roster[~roster.reserved]
    pred = {k: v for k, v in w.read_zip(a.name) if k in dev.index}
    JOB.update(gt=gt, pred=pred)
    with w.fork().Pool(a.jobs) as pool:
        rows = pool.map(
            score,
            sorted(pred, key=lambda k: (k not in active, -len(pred[k]))),
            chunksize=1,
        )
    results = dev.join(pd.DataFrame(rows).set_index("id"))
    recipes = (
        [m + "_" + b for m in a.recipes for b in a.blends] if a.anchor else a.recipes
    )
    for recipe in recipes:
        results.loc[~results.index.isin(active), recipe] = results.base
    results.to_csv(a.save)
    w.report(results, recipes)
    print(f"Finished in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
