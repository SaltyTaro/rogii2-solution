"""Adjust the outermost vertex based on the estimated end of the stroke."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import bundle
from peak_data import MIN, MAX
from zonecut import Zone
import wells as w


# Relative value of covering more of the stroke, displacement penalty,
# inward and outward displacement limits.
TESTS = {
    "advance": (1.0, 0.018, 0.0, 16.0),
    "retract": (1.0, 0.018, 7.0, 0.0),
    "balanced": (1.0, 0.018, 7.0, 16.0),
    "long": (1.4, 0.01, 6.0, 25.0),
    "short": (0.8, 0.06, 4.0, 10.0),
    "confident": (1.2, 0.04, 0.0, 12.0),
    "more": (2.0, 0.013, 0.0, 20.0),
}
JOB = {}


def reliable(pts, lim, ix, key, test):
    # A small fragment cannot establish the trend of the line. Also avoid
    # extending points across the estimated edge of an adjacent track.
    part = np.searchsorted(lim, ix, side="right") - 1
    left, right = pts[lim[part], 1], pts[lim[part + 1] - 1, 1]
    x, y = pts[ix].T
    start = np.floor(y / w.W) * w.W
    use = np.minimum(right, start + w.W) - np.maximum(left, start) > 80.0
    zone = Zone(key, "v1", "test" if test else "b12")
    ids = np.searchsorted(zone.sec, y, side="right") - 1
    for i in np.unique(ids):
        rows = np.flatnonzero(ids == i)
        sides = zone.section(y[rows[0]])[-1]
        for side in sides:
            for edge, strength, _ in side:
                if strength > 0.09:
                    use[rows] &= np.abs(x[rows] - edge) > 24.0
    return use


def correct(pts, ix, sign, p, method, allow=None):
    weight, cost, inward, outward = TESTS[method]
    if not len(ix):
        return pts, 0, 0
    hit, n, reach = p.transpose(1, 0, 2)
    # A true continuation beyond the tip supplies uncovered recall. Adding
    # segments past the actual end costs precision on both arms.
    marginal = hit - 1 + weight * (0.7 * n + 0.3 * reach)
    shift = np.arange(MIN, MAX + 1)
    score = np.column_stack([np.zeros(len(ix)), marginal.cumsum(1)])
    score -= cost * np.abs(shift)
    score -= 0.0009 * shift**2
    score[:, (shift < -inward) | (shift > outward)] = -1e6
    delta = shift[score.argmax(1)]
    # A shortened tip must remain the outer vertex.
    gap = np.minimum(sign * (pts[ix, 0] - pts[ix + 1, 0]), sign * (pts[ix, 0] - pts[ix - 1, 0]))
    delta = np.maximum(delta, -0.9 * np.maximum(gap, 0.0))
    if allow is not None:
        delta = np.where(allow, delta, 0.0)
    out = pts.copy()
    out[ix, 0] = (pts[ix, 0] + sign * delta).round(2)
    return out, int((delta > 0).sum()), int((delta < 0).sum())


def inputs(key, args):
    ix, direction = np.load(args.folder / key / "index.npy").T
    p = np.load(args.pred / (key + ".npy")).astype(np.float32)
    if len(ix) != len(p) or not np.isfinite(p).all():
        raise ValueError(f"Invalid peak data for {key}")
    return ix, direction, p


def search(key):
    a = JOB["args"]
    sol = JOB["gt"]
    gt = w.metric._parse_curves(sol.at[key, "curves"], ValueError, "truth")
    zone = np.array(json.loads(sol.at[key, "zone"]))
    c = w.parse(JOB["pred"][key])
    pts, lengths, sid = w.metric._flat(c)
    lim = np.r_[0, np.cumsum(lengths)]
    data = inputs(key, a)
    allow = reliable(pts, lim, data[0], key, False)
    out = {"id": key, "base": w.measure(gt, c, zone)}
    for method in a.options:
        q, add, cut = correct(pts, *data, method, allow)
        out["extend_" + method] = add
        out["trim_" + method] = cut
        out[method] = w.measure(gt, bundle.split(q, lim, sid, len(c)), zone)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("folder", type=Path)
    p.add_argument("pred", type=Path)
    p.add_argument("--options", nargs="+", choices=list(TESTS), default=list(TESTS))
    p.add_argument("--jobs", type=int, default=28)
    p.add_argument("--save", required=True)
    a = p.parse_args()
    gt = w.truth()
    r = w.roster(gt.index)
    r = r[~r.reserved]
    pred = dict(w.read_zip(a.name))
    JOB.update(args=a, gt=gt, pred=pred)
    with w.fork().Pool(a.jobs) as pool:
        raw = pool.map(search, sorted(r.index, key=lambda k: -len(pred[k])), chunksize=1)
    stats = r.join(pd.DataFrame(raw).set_index("id"))
    print(stats.filter(regex="^extend_|^trim_").sum())
    w.report(stats, a.options)
    stats.to_csv(a.save)


if __name__ == "__main__":
    main()
