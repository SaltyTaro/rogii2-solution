"""Score and apply supported changes to lateral turning points."""

import argparse
import json
from pathlib import Path
import time

from numba import njit
import numpy as np
import pandas as pd

import apices as a
import bundle
import wells as w

# Relative recall value, conservative stroke cost, reach, retreat,
# scale factor, weight of the unconditioned label response.
POLICIES = {
    "safe": (1.20, 0.040, 16, 0, 1.0, 0.0),
    "medium": (1.60, 0.014, 20, 0, 1.0, 0.0),
    "out": (2.0, 0.007, 22, 0, 1.0, 0.0),
    "plus": (2.7, 0.008, 22, 0, 1.0, 0.0),
    "extra": (3.6, 0.012, 24, 0, 1.0, 0.0),
    "shorter": (1.65, 0.025, 0, 9, 1.0, 0.0),
    "both": (1.8, 0.015, 21, 8, 1.0, 0.0),
    "strict": (2.5, 0.050, 22, 8, 1.0, 0.0),
    "partial": (2.0, 0.004, 22, 10, 0.65, 0.0),
    "all": (2.0, 0.002, 28, 11, 1.0, 0.0),
    "total": (1.45, 0.020, 22, 8, 1.0, 1.0),
    "merge": (1.75, 0.018, 22, 8, 1.0, 0.35),
    "careful": (1.5, 0.035, 15, 5, 0.75, 0.5),
    "weak": (0.95, 0.055, 16, 7, 1.0, 0.25),
}
JOB = {}


def proposal(pred, policy):
    ratio, cost, plus, minus, scale, mix = POLICIES[policy]
    hit, extra, all_targets, _ = np.moveaxis(pred, 1, 0)
    marginal = hit - 1.0 + ratio * ((1.0 - mix) * extra + mix * all_targets)
    u = np.arange(a.LEFT, a.RIGHT + 1, dtype=np.float32)
    merit = np.column_stack([np.zeros(len(pred), np.float32), marginal.cumsum(1)])
    merit -= cost * abs(u) + 0.0008 * u**2
    merit[:, (u > plus) | (u < -minus)] = -1.0e6
    return scale * u[merit.argmax(1)]


@njit(cache=True)
def adjust(points, lim, ix, sign, amount):
    # Preserve vertex order and all part endpoints. A retreat clips
    # both arms of the turn over a short and contiguous depth range.
    result = points.copy()
    part = 0
    for k, i in enumerate(ix):
        while lim[part + 1] <= i:
            part += 1
        if i == lim[part] or i == lim[part + 1] - 1:
            raise ValueError("A selected tip was an endpoint")
        move = amount[k]
        if move == 0:
            continue
        x, y = points[i]
        side = sign[k]
        if move > 0:
            result[i, 0] = np.round(x + side * move, 2)
            continue
        for d in (1, -1):
            j = i
            while lim[part] < j < lim[part + 1] - 1 and abs(points[j, 1] - y) <= 4.0:
                delta = (points[j, 0] - x) * side
                if delta <= move or delta > 0.001:
                    break
                result[j, 0] = np.round(x + move * side, 2)
                j += d
    return result


def input_data(key, curves):
    args = JOB["args"]
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, np.cumsum(n)]
    meta = np.load(args.folder / key / "meta.npy")
    y = np.load(args.probs / (key + ".npy")).astype(np.float32)
    ix, sign, active = meta.T
    if y.shape != (len(ix), 4, a.N) or not np.isfinite(y).all():
        raise ValueError(f"Bad predictions in {key}")
    if not np.isin(sign, [-1, 1]).all() or not np.isin(active, [0, 1]).all():
        raise ValueError("Invalid orientation")
    expected, direction = a.selected(p, lim)
    if not (np.array_equal(expected, ix) and np.array_equal(direction, sign)):
        raise ValueError(f"Wrong input in {key}")
    viable = active.astype(bool)
    return p, lim, s, ix[viable], sign[viable], y[viable]


def variants(key, cell):
    curves = w.parse(cell)
    p, lim, s, ix, sign, pred = input_data(key, curves)
    for method in JOB["args"].policies:
        amount = proposal(pred, method)
        out = adjust(p, lim, ix, sign, amount)
        yield method, bundle.split(out, lim, s, len(curves)), amount


def score(key):
    sol = JOB["gt"]
    gt = w.metric._parse_curves(sol.at[key, "curves"], ValueError, key)
    zone = np.asarray(json.loads(sol.at[key, "zone"]), float)
    cell = JOB["pred"][key]
    row = {"id": key, "base": w.measure(gt, w.parse(cell), zone)}
    for method, out, amount in variants(key, cell):
        row[method] = w.measure(gt, out, zone)
        row["grow_" + method] = int(np.sum(amount > 0))
        row["trim_" + method] = int(np.sum(amount < 0))
    return row


def write(row):
    key, cell = row
    ((_, curves, moves),) = variants(key, cell)
    return key, w.pack(curves) if moves.any() else cell


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("folder", type=Path)
    parser.add_argument("probs", type=Path)
    parser.add_argument(
        "--policies", nargs="+", default=list(POLICIES), choices=list(POLICIES)
    )
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=18)
    args = parser.parse_args()
    start = time.monotonic()
    example = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 2.0]])
    adjust(
        example,
        np.array([0, 3]),
        np.array([1], np.int32),
        np.array([1], np.int32),
        np.array([0.0], np.float32),
    )
    JOB.update(args=args)
    if args.write:
        if len(args.policies) != 1:
            parser.error("Select one policy")
        with w.fork().Pool(args.jobs) as pool:
            w.dump_zip(
                pool.imap(write, w.read_zip(args.name, args.test), chunksize=1),
                args.save,
            )
    else:
        if args.test:
            parser.error("Use --write on test wells")
        sol = w.truth()
        frame = w.roster(sol.index)
        dev = frame[~frame.reserved]
        pred = {k: v for k, v in w.read_zip(args.name) if k in dev.index}
        JOB.update(gt=sol.loc[dev.index], pred=pred)
        with w.fork().Pool(args.jobs) as pool:
            records = pool.map(
                score, sorted(pred, key=lambda k: -len(pred[k])), chunksize=1
            )
        study = dev.join(pd.DataFrame(records).set_index("id"))
        study.to_csv(args.save)
        w.report(study, args.policies)
    print(f"Finished in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
