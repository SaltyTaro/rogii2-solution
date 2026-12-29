"""Estimate one continuous path from localization probabilities and rescore it."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

import bundle
import strips as st
import wells as w

# Maximum lateral correction, quadratic penalty, smoothing in rows, auxiliary weight.
OPTIONS = {
    "small": (2.0, 0.011, 4.0, 0.0),
    "medium": (3.0, 0.004, 4.0, 0.0),
    "large": (5.0, 0.0015, 4.0, 0.0),
    "blend": (3.0, 0.003, 4.0, 0.25),
    "sharp": (3.0, 0.004, 1.6, 0.0),
    "wide": (7.0, 0.0006, 4.0, 0.0),
    "crowded": (6.0, 0.0011, 4.0, 0.0),
    "follow": (6.0, 0.0011, 4.0, 0.0),
    "fluid": (7.0, 0.0006, 3.0, 0.0),
    "stable": (5.0, 0.0015, 5.0, 0.0),
}
JOB = {}


def estimate(feat, scores, name):
    limit, penalty, smooth, mix = OPTIONS[name]
    pos = np.arange(-st.SEARCH, st.SEARCH + 1, dtype=np.float32)[None, None, :]
    valid = feat[..., 0] > 0
    dense = (feat[..., 10].max(axis=1) > 52)[:, None, None]
    if name in ("crowded", "follow", "fluid", "stable"):
        limit = np.where(dense, limit, 1.6).astype(np.float32)
        penalty = np.where(dense, penalty, 0.016).astype(np.float32)
    frac = (feat[..., 1].astype(np.float32) - 128.0) / 240.0
    off = pos - frac[..., None]
    p = scores[..., : st.NT].astype(np.float32)
    if mix:
        center = scores[..., st.NT :].astype(np.float32)
        local = uniform_filter1d(center, 7, axis=-1, mode="constant") * (7.0 / 3.76)
        p = (1 - mix) * p + mix * local
    utility = gaussian_filter1d(p, 0.7, axis=-1, mode="nearest") - penalty * off**2
    utility *= valid[..., None]
    # At each depth choose one displacement, smoothing evidence over adjacent rows.
    if smooth > 0:
        utility = gaussian_filter1d(utility, smooth / st.STEP, axis=1)
    utility -= 0.04 * np.maximum(np.abs(off) - limit, 0) ** 2
    best = utility.argmax(-1)
    # Subpixel estimate from the three local values around the peak.
    idx = best.clip(1, st.NT - 2)[..., None] + np.array([-1, 0, 1])
    left, mid, right = np.moveaxis(np.take_along_axis(utility, idx, -1), -1, 0)
    delta = 0.5 * (right - left) / np.maximum(2 * mid - left - right, 1e-6)
    shift = best - st.SEARCH + delta.clip(-0.5, 0.5) - frac
    limit = np.squeeze(limit)
    if np.ndim(limit):
        limit = limit[:, None]
    return np.where(valid, shift.clip(-limit, limit), 0.0).astype(np.float32)


def index_rows(pts, lim, sid, meta, all_slopes=False):
    # map original vertices to two adjacent depth samples
    lo = np.zeros((len(meta), st.L), np.float32)
    if not len(meta):
        return None
    y = pts[:, 1]
    win = np.floor(y / w.W).astype(int)
    imap = np.full((int(win.max()) + 1 + 1, int(sid.max()) + 1), -1, np.int32)
    imap[meta[:, 0], meta[:, 1]] = np.arange(len(lo))
    slot = np.repeat(sid, np.diff(lim))
    segment = imap[win, slot]
    dx, dy = np.abs(np.diff(pts, axis=0)).T
    slope = dx / np.maximum(dy, 0.01)
    tilt = np.maximum(np.r_[0.0, slope], np.r_[slope, 0.0])
    use = (segment >= 0) & ((tilt < 4.0) | all_slopes)
    use[lim[:-1]] = False
    use[lim[1:] - 1] = False
    ix = np.flatnonzero(use)
    sample = ((y[ix] - w.W * win[ix] - st.OFFSET) / st.STEP).clip(0, st.L - 1.001)
    j = sample.astype(int)
    damp = np.ones(len(ix)) if all_slopes else (1.0 - 0.35 * np.maximum(0.0, tilt[ix] - 1.0)).clip(0.0, 1.0)
    return ix, segment[ix], j, sample - j, damp


def apply(pts, lim, sid, n, index, field):
    dest = pts.copy()
    if index is not None:
        ix, s, j, u, damp = index
        v = damp * ((1 - u) * field[s, j] + u * field[s, j + 1])
        dest[ix, 0] = np.round(dest[ix, 0] + v, 2)
    return bundle.split(dest, lim, sid, n)


def inputs(key, cell):
    a = JOB["args"]
    curves = w.parse(cell)
    pts, sizes, sid = w.metric._flat(curves)
    lim = np.r_[0, np.cumsum(sizes)]
    meta = np.load(a.folder / key / "meta.npy")
    index = index_rows(pts, lim, sid, meta)
    feat = np.load(a.folder / key / "input.npy", mmap_mode="r")
    files = [p / (key + ".npy") for p in a.probs]
    scores = np.load(files[0]).astype(np.float32)
    for f in files[1:]:
        scores += np.load(f)
    scores /= len(files)
    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite localization scores for {key}")
    alt = index_rows(pts, lim, sid, meta, True) if {"follow", "fluid"} & set(a.options) else None
    for name in a.options:
        field = estimate(feat, scores, name)
        use = alt if name in ("follow", "fluid") else index
        yield name, apply(pts, lim, sid, len(curves), use, field)


def measure(key):
    sol = JOB["gt"]
    gt = w.metric._parse_curves(sol.at[key, "curves"], ValueError, "truth")
    zone = np.array(json.loads(sol.at[key, "zone"]))
    cell = JOB["pred"][key]
    scores = {"id": key, "base": w.measure(gt, w.parse(cell), zone)}
    for name, y in inputs(key, cell):
        scores[name] = w.measure(gt, y, zone)
    return scores


def write_one(data):
    key, cell = data
    [(name, y)] = inputs(key, cell)
    return key, w.pack(y)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("folder", type=Path)
    p.add_argument("probs", type=Path, nargs="+")
    p.add_argument("--options", choices=list(OPTIONS), nargs="+", default=list(OPTIONS))
    p.add_argument("--save", type=Path, required=True)
    p.add_argument("--write", choices=["eval", "test"])
    p.add_argument("--reserved", action="store_true")
    p.add_argument("--all", action="store_true")
    p.add_argument("--jobs", type=int, default=28)
    a = p.parse_args()
    JOB.update(args=a)
    start = time.time()
    if a.write:
        if len(a.options) != 1:
            p.error("Pick one option to write")
        with w.fork().Pool(a.jobs) as pool:
            w.dump_zip(pool.imap(write_one, w.read_zip(a.name, a.write == "test")), a.save)
    else:
        gt = w.truth()
        r = w.roster(gt.index)
        if not a.all:
            r = r[r.reserved == a.reserved]
        pred = dict(w.read_zip(a.name))
        keys = sorted(r.index, key=lambda k: -len(pred[k]))
        JOB.update(gt=gt, pred=pred)
        with w.fork().Pool(a.jobs) as pool:
            table = pd.DataFrame(pool.map(measure, keys, chunksize=1))
        scores = r.join(table.set_index("id"))
        w.report(scores, a.options, bootstrap=a.all)
        scores.to_csv(a.save)
    print(f"Saved {a.save} in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
