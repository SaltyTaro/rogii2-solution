"""Test image-only traces, local corrections, and estimates from paired pens."""

import argparse
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

import bundle
import joint
import pen_apply
import polish
import ribbon_apply
import screen
import sector
import wells as w


def load(folder, key):
    with np.load(folder / (key + ".npz")) as f:
        r = f["trace"].astype(np.float32)
    if not np.isfinite(r).all():
        raise ValueError(key)
    if r.shape[1] == 8:
        missing = np.zeros_like(r[:, :1])
        r = np.concatenate([r, missing], axis=1)
    return r


def infer(a, key, curves):
    slots, ya, center, purity = pen_apply.get_meta(a.folder, key)
    pts, lim, sid, grid = bundle.info(curves)
    prev = pen_apply.raster_rows(grid, slots, ya)
    mask = ((slots >= 0).sum(1) >= 6)[:, None] & (slots >= 0)
    labs = np.column_stack(
        (np.broadcast_to((ya // w.W)[:, None], slots.shape)[mask], slots[mask])
    )
    prior = prev[mask]
    stats = []
    for directory in a.models:
        trace = load(directory, key)
        coords = trace[..., 0] + center[:, None, :]
        i, h, fit = joint.align(prev, coords, trace[..., 1])
        paths = trace[i, h][mask]
        paths[:, :, 0] += np.broadcast_to(center[:, None, :], coords.shape)[mask]
        stats.append(paths)
    if len(labs) != len(np.unique(labs, axis=0)):
        raise ValueError("Repeated curve index")
    return pts, lim, sid, labs, prior, np.stack(stats), purity


def read(a, key, curves):
    if key not in a.active:
        return
    return infer(a, key, curves)


def combine(stats, k="all"):
    if k.isdigit():
        stats = stats[int(k) : int(k) + 1]
    x, q = stats[..., 0], stats[..., 1]
    if len(stats) == 1:
        return x[0], q[0]
    central = np.median(x, axis=0)
    weights = q / (1.0 + ((x - central) / 3.3) ** 2)
    if k == "favor":
        weights[0] *= 2.5
    result = np.average(x, weights=weights + 0.001, axis=0)
    trust = np.mean(q / (1.0 + ((x - result) / 3.4) ** 2), 0)
    return result, trust


def replace(curves, labs, prior, target, trust, condition):
    remove = [set() for _ in curves]
    extra = [[] for _ in curves]
    offset = 0
    for j, (k, slot) in enumerate(labs):
        good = np.isfinite(prior[j])
        if (
            good.mean() < 0.84
            or trust[j].mean() < 0.49
            or (trust[j] < 0.18).mean() > 0.12
        ):
            continue
        mismatch = (abs(prior[j] - target[j]) > 5) & good
        if condition == "rare" and mismatch.mean() < 0.115:
            continue
        if condition == "trust" and (trust[j].mean() < 0.72 or mismatch.mean() < 0.040):
            continue
        t = k * w.W + np.arange(target.shape[1]) * 2
        x = target[j] if condition != "smooth" else gaussian_filter1d(target[j], 0.8)
        select = np.flatnonzero(good)
        lo, hi = select[0], select[-1] + 1
        if (np.diff(select) > 18).any():
            continue
        remove[slot].add(k)
        extra[slot].append(
            np.column_stack([x[lo:hi].round(2).astype(float).round(2), t[lo:hi]])
        )
        offset += 1
    if offset == 0:
        return curves, 0
    return sector.rebuild(curves, remove, extra, []), offset


def apply(curves, inputs, variant):
    if inputs is None:
        return curves, 0
    pts, lim, sid, labs, prior, stats, purity = inputs
    which, mode = variant.split("_")
    target, q = combine(stats, which)
    if mode in {"full", "smooth", "trust", "rare"}:
        return replace(curves, labs, prior, target, q, mode)
    ix, rows, *_ = polish.index_rows(pts, lim, sid, labs, True)
    primary = pen_apply.DIRECT[mode][0] if mode in pen_apply.DIRECT else mode
    field = pen_apply.correction(target - prior, q, pen_apply.RECIPES[primary])
    if mode in pen_apply.DIRECT:
        dx = pen_apply.direct(
            pts, ix, rows, field, prior, target, q, pen_apply.DIRECT[mode]
        )
    else:
        dx = ribbon_apply.transfer(pts, ix, rows, field)
    out = pts.copy()
    out[ix, 0] = np.round(pts[ix, 0] + dx, 2)
    return bundle.split(out, lim, sid, len(curves)), np.count_nonzero(dx)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("folder", type=Path)
    p.add_argument("--test", action="store_true")
    p.add_argument("--purity", type=float, default=0.91)
    p.add_argument("--models", type=Path, nargs="+", required=True)
    a = p.parse_args()
    a.variants = a.variants or [
        f"all_{m}"
        for m in [
            "toward",
            "pickup",
            "curved",
            "sparse",
            "part",
            "tight",
            "full",
            "rare",
            "smooth",
            "trust",
        ]
    ]
    a.active = pen_apply.select(a.folder, a.test, a.purity)
    print("Eligible sector wells", len(a.active))
    screen.execute(a, read, apply)


if __name__ == "__main__":
    main()
