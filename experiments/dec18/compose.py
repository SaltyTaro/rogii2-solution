"""Compare and apply color models relative to their original input traces.

Keep the models in their own coordinate systems. The ink estimates refer to
d18-ribbon. The later coverage fields refer to d18-pens. This script combines
the two updates at each existing vertex before writing the next archive.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

import bundle
import pen_apply as pa
import polish
import prism
import ribbon_apply as ra
import wells as w

JOB = {}


def recognizable(hist, minimum):
    table = prism.codebook(hist)
    den = hist.sum() - hist[31::31].sum()
    reliable = table < 8
    return reliable.sum() >= 7 and hist[reliable].sum() >= max(1.0, minimum * den)


def filters(a, tag):
    folder = a.cache / ("pen" + tag)
    main = pa.select(folder, a.test, 0.91)
    other = set()
    if a.prism:
        for key in pa.select(folder, a.test, 0.91, other=True):
            with np.load(folder / (key + ".npz")) as z:
                if recognizable(z["hist"], a.minimum):
                    other.add(key)
    return main, other


def ink_view(key, curves, paths):
    a = JOB["args"]
    slots, ya, center, purity = pa.get_meta(a.cache / ("pen" + JOB["tag"]), key)
    if key not in JOB["other"] and purity < a.fallback:
        return None
    pts, lim, sid, grid = bundle.info(curves)
    x, q, _ = pa.summaries(paths, key)
    meta, prior, target, trust, *_ = pa.aligned(grid, slots, ya, center, x, q)
    ix, rows, *_ = polish.index_rows(pts, lim, sid, meta, True)
    return pts, ix, rows, prior, target, trust


def new_positions(view, recipe):
    pts, ix, rows, prior, target, trust = view
    base = pa.DIRECT[recipe][0] if recipe in pa.DIRECT else recipe
    field = pa.correction(target - prior, trust, pa.RECIPES[base])
    if recipe in pa.DIRECT:
        dx = pa.direct(pts, ix, rows, field, prior, target, trust, pa.DIRECT[recipe])
    else:
        dx = ra.transfer(pts, ix, rows, field)
    return ix, (pts[ix, 0] + dx).round(2)


def merge(original, proposal, shift, method):
    """Attenuate the local displacement when the new proposal moved away."""
    d = proposal - original
    if method == "raw":
        return proposal
    if method == "half":
        return proposal + 0.50 * shift
    if method == "all":
        return proposal + shift
    if method == "near":
        return proposal + shift * np.clip(1.0 - np.abs(d) / 3.0, 0.0, 1.0)
    if method == "agree":
        return proposal + shift * np.clip(1.0 - np.abs(d) * 0.60, 0.0, 1.0)
    if method == "vote":
        return original + 0.75 * d + 0.75 * shift
    if method == "mix":
        return original + 0.50 * (d + shift)
    if method == "anchor":
        return original + shift
    if method == "light":
        return original + 0.50 * d + shift * np.clip(1.0 - np.abs(d) / 4.0, 0.0, 1.0)
    if method == "support":
        # Give the second image model more weight if the local network
        # independently predicts a move to the same side of the curve.
        weight = np.clip(0.70 + 0.40 * shift * np.sign(d), 0.20, 1.0)
        return original + weight * d + shift * np.clip(1.0 - np.abs(d) / 3.0, 0.0, 1.0)
    raise ValueError(method)


def edits(key, cell):
    a = JOB["args"]
    curves = w.parse(cell)
    current, n, s = w.metric._flat(curves)
    lim = np.r_[0, np.cumsum(n)]
    tag = JOB["tag"]
    other = key in JOB["other"]
    if other:
        view = ink_view(key, curves, [a.cache / "prism" / tag])
    else:
        anchor = w.parse(JOB["anchors"][key])
        p, m, k = w.metric._flat(anchor)
        if (
            not np.array_equal(m, n)
            or not np.array_equal(k, s)
            or not np.array_equal(p[:, 1], current[:, 1])
        ):
            raise ValueError(f"Unaligned parents in {key}")
        view = ink_view(key, anchor, [a.cache / root / tag for root in a.models])
    shift = np.zeros(len(current))
    if not other and a.probs and (a.folder / key / "meta.npy").exists():
        meta, data, pred = ra.load_score(key, a)
        ix, rows, *_ = polish.index_rows(current, lim, s, meta, True)
        field = ra.shift(data, pred, a.field)
        shift[ix] = ra.transfer(current, ix, rows, field)
    seen = {}
    for plan in a.plans:
        ink, method = plan.split("+")
        if other:
            ink, method = a.prism, "raw"
        if ink not in seen:
            x = current[:, 0].copy()
            if ink != "keep" and view is not None:
                loc, u = new_positions(view, ink)
                x[loc] = u
            seen[ink] = x
        result = current.copy()
        original = current[:, 0]
        updated = merge(original, seen[ink], shift, method)
        result[:, 0] = np.where(updated == original, original, updated.round(2))
        yield plan, bundle.split(result, lim, s, len(curves))


def score(key):
    gt = JOB["gt"]
    sol = w.metric._parse_curves(gt.at[key, "curves"], ValueError, key)
    zone = np.asarray(json.loads(gt.at[key, "zone"]), float)
    cell = JOB["pred"][key]
    out = {"id": key, "base": w.measure(sol, w.parse(cell), zone)}
    if key in JOB["active"]:
        for plan, c in edits(key, cell):
            out[plan] = w.measure(sol, c, zone)
    return out


def write(row):
    key, cell = row
    if key not in JOB["active"]:
        return row
    ((_, curves),) = edits(key, cell)
    return key, w.pack(curves)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("cache", type=Path)
    p.add_argument("--ribbon", default="d18-ribbon")
    p.add_argument("--models", nargs="+", default=["style1"])
    p.add_argument(
        "--plans", nargs="+", required=True, help="One or more ink+combination names"
    )
    p.add_argument("--field", choices=list(ra.RECIPES), default="fine")
    p.add_argument("--folder", type=Path)
    p.add_argument("--probs", nargs="+", type=Path)
    p.add_argument("--prism")
    p.add_argument("--minimum", type=float, default=0.91)
    p.add_argument(
        "--fallback",
        type=float,
        default=0.91,
        help="Keep the original ink estimate below this fraction of standard inks",
    )
    p.add_argument("--jobs", type=int, default=18)
    p.add_argument("--write", action="store_true")
    p.add_argument("--test", action="store_true")
    p.add_argument("--save", type=Path, required=True)
    a = p.parse_args()
    start = time.monotonic()
    if not (0.91 <= a.fallback <= 1.0 and 0 <= a.minimum <= 1.0):
        p.error("Invalid palette fraction")
    if a.probs and not a.folder:
        p.error("Specify the corresponding input profiles with --folder")
    if any(name.split("+")[-1] != "raw" for name in a.plans) and not a.probs:
        p.error("Provide coverage fields with --probs")
    tag = "test" if a.test else "validation"
    main_ids, other = filters(a, tag)
    active = main_ids | other
    print(f"Using {len(main_ids)} main and {len(other)} additional wells")
    if not main_ids:
        raise ValueError("No active wells")
    parents = {k: v for k, v in w.read_zip(a.ribbon, a.test) if k in main_ids}
    if set(parents) != main_ids:
        raise ValueError("Missing wells")
    JOB.update(active=active, other=other, tag=tag, anchors=parents, args=a)
    if a.write:
        if len(a.plans) != 1:
            p.error("--write requires a single plan")
        with w.fork().Pool(a.jobs) as pool:
            w.dump_zip(
                pool.imap(write, w.read_zip(a.name, a.test), chunksize=1), a.save
            )
        return
    if a.test:
        p.error("--test requires --write")
    gt = w.truth()
    roster = w.roster(gt.index)
    dev = roster[~roster.reserved]
    pred = {k: v for k, v in w.read_zip(a.name) if k in dev.index}
    JOB.update(gt=gt.loc[dev.index], pred=pred)
    with w.fork().Pool(a.jobs) as pool:
        records = pool.map(
            score,
            sorted(dev.index, key=lambda k: (k not in active, -len(pred[k]))),
            chunksize=1,
        )
    results = dev.join(pd.DataFrame(records).set_index("id"))
    for plan in a.plans:
        results.loc[~results.index.isin(active), plan] = results.base
    results.to_csv(a.save)
    w.report(results, a.plans)
    print(f"Done in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
