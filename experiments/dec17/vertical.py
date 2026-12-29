"""Estimate subpixel vertical offsets and preserve depth order on each line."""

import argparse
import json
from pathlib import Path

from numba import njit
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

import bundle
import strips as st
import wells as w

OPTIONS = {
    "ysmall": (1.1, 0.027, 1.0, 0.0),
    "ymid": (2.0, 0.007, 1.0, 0.0),
    "ylarge": (3.4, 0.002, 1.0, 0.0),
    "ysoft": (2.0, 0.006, 2.5, 0.0),
    "ysharp": (2.0, 0.01, 0.25, 0.0),
    "ycenter": (2.0, 0.007, 1.0, 0.10),
    "yfine": (2.0, 0.006, 0.55, 0.0),
    "yfollow": (3.0, 0.003, 0.35, 0.0),
    "ymeasured": (1.7, 0.014, 0.65, 0.0),
}
JOB = {}


@njit(cache=True)
def constrain(y, ix, change):
    # Isotonic least squares within each consecutive run of eligible vertices.
    out = y.copy()
    start = 0
    while start < len(ix):
        end = start + 1
        while end < len(ix) and ix[end] == ix[end - 1] + 1:
            end += 1
        a, b = ix[start], ix[end - 1] + 1
        low, high = y[a - 1], y[b]
        if low > high or (y[a - 1 : b] > y[a : b + 1]).any():
            start = end
            continue
        count = np.empty(end - start, np.int32)
        mean = np.empty(end - start, np.float64)
        k = 0
        for i in range(start, end):
            count[k] = 1
            mean[k] = y[ix[i]] + change[i]
            while k > 0 and mean[k - 1] > mean[k]:
                x, z = count[k - 1], count[k]
                mean[k - 1] = (mean[k - 1] * x + mean[k] * z) / (x + z)
                count[k - 1] += count[k]
                k -= 1
            k += 1
        q = a
        for i in range(k):
            v = min(max(round(mean[i], 2), low), high)
            for _ in range(count[i]):
                out[q] = v
                q += 1
        start = end
    return out


def load(root, key, test=False, models=("y",)):
    suffix = "t" if test else ""
    ix = np.load(root / ("steep" + suffix) / key / "meta.npy")
    scores = np.mean(
        [np.load(root / ("loc" + m + suffix) / (key + ".npy")).astype(np.float32) for m in models], axis=0
    )
    scores = scores.reshape(-1, 2 * st.NT)[: len(ix)]
    if len(ix) != len(scores) or not np.isfinite(scores).all():
        raise ValueError(key)
    return ix, scores


def offsets(y, ix, scores, method):
    limit, penalty, smoothing, center = OPTIONS[method]
    if not len(ix):
        return np.zeros(0)
    frac = (y[ix] - y[ix].round()).astype(np.float32)
    off = np.arange(-st.SEARCH, st.SEARCH + 1, dtype=np.float32)[None, :] - frac[:, None]
    p = scores[:, : st.NT]
    if center:
        p = p + center * scores[:, st.NT :]
    v = gaussian_filter1d(p, 0.7, axis=-1)
    v = (
        gaussian_filter1d(v, smoothing, axis=0)
        - penalty * off**2
        - 0.18 * np.maximum(np.abs(off) - limit, 0.0) ** 2
    )
    best = v.argmax(1)
    idx = best.clip(1, st.NT - 2)[:, None] + np.array([-1, 0, 1])
    left, mid, right = np.take_along_axis(v, idx, 1).T
    sub = 0.5 * (right - left) / np.maximum(2 * mid - left - right, 1e-6)
    return (best - st.SEARCH + sub.clip(-0.5, 0.5) - frac).clip(-limit, limit)


def adjust(y, ix, scores, method):
    change = offsets(y, ix, scores, method)
    out = constrain(y, ix, change)
    if np.any((np.diff(y) >= 0) & (np.diff(out) < 0)):
        raise AssertionError("Depth reversal")
    return out


def measure(key):
    args = JOB["args"]
    gt = JOB["truth"]
    c = w.parse(JOB["pred"][key])
    truth = w.metric._parse_curves(gt.at[key, "curves"], ValueError, key)
    zone = np.asarray(json.loads(gt.at[key, "zone"]))
    pts, lengths, sid = w.metric._flat(c)
    lim = np.r_[0, np.cumsum(lengths)]
    ix, scores = load(args.root, key, models=args.models)
    row = {"id": key, "base": w.measure(truth, c, zone)}
    for method in args.methods:
        dest = pts.copy()
        dest[:, 1] = adjust(pts[:, 1], ix, scores, method)
        row[method] = w.measure(truth, bundle.split(dest, lim, sid, len(c)), zone)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("root", type=Path)
    p.add_argument("--methods", nargs="+", default=list(OPTIONS), choices=list(OPTIONS))
    p.add_argument("--models", nargs="+", default=["y"])
    p.add_argument("--jobs", type=int, default=24)
    p.add_argument("--save", type=Path, required=True)
    a = p.parse_args()
    truth = w.truth()
    frame = w.roster(truth.index)
    frame = frame[~frame.reserved]
    pred = {k: v for k, v in w.read_zip(a.name) if k in frame.index}
    JOB.update(truth=truth, pred=pred, args=a)
    constrain(np.arange(4.0), np.array([1, 2], np.int32), np.zeros(2))
    with w.fork().Pool(a.jobs) as pool:
        rows = pool.map(measure, sorted(frame.index, key=lambda k: -len(pred[k])), chunksize=1)
    scores = frame.join(pd.DataFrame(rows).set_index("id"))
    scores.to_csv(a.save)
    w.report(scores, a.methods)


if __name__ == "__main__":
    main()
