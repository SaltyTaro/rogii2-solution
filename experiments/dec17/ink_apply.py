"""Measure colour-conditioned lateral corrections on development wells."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

import bundle
import polish
import strips as st
import wells as w


# Maximum shift, cost per squared pixel, smoothing in rows, centre preference.
OPTIONS = {
    "small": (2.0, 0.009, 2.0, 0.0),
    "soft": (3.5, 0.003, 2.0, 0.0),
    "moderate": (5.0, 0.0015, 3.0, 0.0),
    "sharp": (5.0, 0.0015, 1.0, 0.0),
    "centre": (5.0, 0.0015, 3.0, 0.13),
    "wide": (7.0, 0.0005, 3.0, 0.0),
    "direct": (8.0, 0.00015, 1.0, 0.0),
    "steady": (7.0, 0.0005, 6.0, 0.0),
}
JOB = {}


def colour_wells(available, modes):
    # The training strips contain direct RGB colours. An alpha channel is
    # discarded before extraction. Indexed colour palettes differ substantially.
    subset = modes.loc[sorted(available)]
    return set(subset[subset.isin(["RGB", "RGBA"])].index)


def displacement(x, p, params):
    limit, penalty, smooth, center = params
    valid = x[..., 0] > 0
    off = np.arange(-st.SEARCH, st.SEARCH + 1, dtype=np.float32)
    frac = (x[..., 1].astype(np.float32) - 128.0) / 240.0
    dx = off - frac[..., None]
    mass = p[..., : st.NT]
    if center:
        near = uniform_filter1d(p[..., st.NT :], 7, axis=-1, mode="constant") * (7.0 / 3.76)
        mass = center * near + (1.0 - center) * mass
    utility = gaussian_filter1d(mass, 0.65, axis=-1, mode="nearest") - penalty * dx**2
    utility *= valid[..., None]
    utility = gaussian_filter1d(utility, smooth / 2, axis=1)
    utility -= 0.1 * np.maximum(0.0, np.abs(dx) - limit) ** 2
    best = utility.argmax(-1)
    ix = best.clip(1, st.NT - 2)[..., None] + np.array([-1, 0, 1])
    left, mid, right = np.moveaxis(np.take_along_axis(utility, ix, -1), -1, 0)
    subpixel = 0.5 * (right - left) / np.maximum(2 * mid - left - right, 1.0e-6)
    value = best - st.SEARCH + subpixel.clip(-0.5, 0.5) - frac
    return np.where(valid, value.clip(-limit, limit), 0.0)


def corrections(key, curves, a):
    factor = a.input / key
    meta = np.load(factor / "meta.npy")
    x = np.load(factor / "input.npy", mmap_mode="r")
    p = np.mean([np.load(path / (key + ".npy")).astype(np.float32) for path in a.probs], axis=0)
    if not np.isfinite(p).all() or x.shape[:2] != p.shape[:2] or x.shape[1] != w.W // 2:
        raise ValueError(f"Unexpected profile for {key}")
    pts, sizes, sid = w.metric._flat(curves)
    lim = np.r_[0, np.cumsum(sizes)]
    ix, rows, *_ = polish.index_rows(pts, lim, sid, meta, True)
    pos = (pts[ix, 1] % w.W * 0.5).clip(max=w.W // 2 - 1.001)
    j = pos.astype(int)
    for name in a.methods:
        delta = displacement(x, p, OPTIONS[name])
        change = delta[rows, j] + (pos - j) * (delta[rows, j + 1] - delta[rows, j])
        out = pts.copy()
        out[ix, 0] = np.round(out[ix, 0] + change, 2)
        yield name, bundle.split(out, lim, sid, len(curves))


def evaluate(key):
    gt = JOB["gt"]
    curves = w.parse(JOB["pred"][key])
    truth = w.metric._parse_curves(gt.at[key, "curves"], ValueError, key)
    zone = np.asarray(json.loads(gt.at[key, "zone"]))
    row = {"id": key, "base": w.measure(truth, curves, zone)}
    if key in JOB["active"]:
        for name, out in corrections(key, curves, JOB["args"]):
            row[name] = w.measure(truth, out, zone)
    return row


def write(row):
    key, cell = row
    if key not in JOB["active"]:
        return row
    [(_, out)] = corrections(key, w.parse(cell), JOB["args"])
    return key, w.pack(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("input", type=Path)
    parser.add_argument("probs", type=Path, nargs="+")
    parser.add_argument("--methods", choices=list(OPTIONS), nargs="+", default=list(OPTIONS))
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--jobs", type=int, default=24)
    a = parser.parse_args()
    active = {p.parent.name for p in a.input.glob("*/meta.npy")}
    if not active:
        parser.error("No colour profiles found")
    if a.test:
        modes = pd.read_csv(w.DATA / "test_modes.csv", dtype=str).set_index("id")["mode"]
    else:
        modes = w.roster(pd.Index(sorted(active)))["mode"]
    active = colour_wells(active, modes)
    JOB.update(active=active, args=a)
    if a.write:
        if len(a.methods) != 1:
            parser.error("Select exactly one method")
        with w.fork().Pool(a.jobs) as pool:
            w.dump_zip(pool.imap(write, w.read_zip(a.name, a.test), chunksize=1), a.save)
        return
    if a.test:
        parser.error("The test set requires --write")
    gt = w.truth()
    frame = w.roster(gt.index)
    frame = frame[~frame.reserved]
    pred = {k: v for k, v in w.read_zip(a.name) if k in frame.index}
    keys = sorted(frame.index, key=lambda k: (k not in active, -len(pred[k])))
    JOB.update(gt=gt, pred=pred)
    with w.fork().Pool(a.jobs) as pool:
        data = pool.map(evaluate, keys, chunksize=1)
    results = frame.join(pd.DataFrame(data).set_index("id"))
    for method in a.methods:
        results.loc[~results.index.isin(active), method] = results.base
    w.report(results, a.methods)
    results.to_csv(a.save)


if __name__ == "__main__":
    main()
