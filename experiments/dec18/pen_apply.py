"""Use consistent ink channels to resolve disagreements with previously traced paths."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

import bundle
import joint
import pens
import polish
import project
import reconcile
import ribbon_apply as ra
import vertical
import wells as w

JOB = {}
RECIPES = {
    # depth sigma, minimum disagreement, trust multiplier, fraction, cap, minimum trust
    "steady": (3.5, 1.8, 1.75, 0.80, 22.0, 0.15),
    "soft": (2.5, 0.70, 1.60, 0.52, 18.0, 0.12),
    "near": (1.5, 0.0, 1.8, 0.70, 12.0, 0.0),
    "close": (1.0, 0.0, 1.65, 0.98, 18.0, 0.0),
    "aligned": (2.2, 1.35, 2.0, 1.0, 24.0, 0.0),
    "strong": (2.5, 2.0, 2.3, 1.0, 28.0, 0.10),
    "certain": (3.0, 1.65, 2.2, 1.0, 30.0, 0.33),
    "sparse": (5.0, 3.4, 1.75, 1.0, 24.0, 0.25),
    "part": (2.0, 1.1, 1.8, 0.4, 20.0, 0.08),
    "tight": (2.5, 0.5, 2.4, 0.80, 16.0, 0.18),
    "follow": (2.4, 1.2, 2.65, 1.0, 30.0, 0.29),
    "trust": (2.0, 1.2, 3.0, 1.0, 30.0, 0.35),
    "support": (2.75, 1.4, 2.8, 1.0, 32.0, 0.30),
    "unroll": (3.5, 1.6, 2.4, 1.0, 34.0, 0.25),
    "guided": (2.3, 0.85, 2.5, 1.0, 31.0, 0.19),
    "swift": (1.45, 1.25, 2.6, 1.0, 32.0, 0.26),
    "bend": (2.8, 1.2, 2.7, 1.12, 32.0, 0.29),
    "hi": (2.5, 1.4, 3.7, 1.0, 32.0, 0.41),
    "all": (2.2, 0.0, 2.8, 1.0, 28.0, 0.30),
    "only": (2.7, 1.6, 4.0, 1.0, 31.0, 0.50),
}
PROJECT = {"project": (0.8, 2.5), "blend": (0.45, 1.2), "perp": (0.95, 0.75)}
DIRECT = {
    # Choose how strongly to use the short-range residual, including
    # on steep strokes that do not have a unique raster sample.
    "toward": ("support", 0.55, 1.6, 0.22, 1.2),
    "curved": ("support", 0.45, 1.1, 0.36, 0.0),
    "chosen": ("support", 0.85, 1.35, 0.2, 2.4),
    "pickup": ("guided", 0.75, 1.1, 0.18, 2.3),
    "rough": ("guided", 0.9, 0.8, 0.20, 0.0),
    "fresh": ("support", 0.8, 1.1, 0.38, 1.8),
    "wide": ("support", 0.6, 1.9, 0.22, 4.0),
}


def purity(hist):
    keep = hist.sum() - hist[np.arange(1, 5) * 31].sum()
    return hist[list(pens.INK)].sum() / max(1, keep)


def summaries(paths, key):
    x, q, c = [], [], []
    for path in paths:
        for view in reconcile.VIEWS:
            with np.load(path / ("offset0-" + view) / (key + ".npz")) as z:
                p = z["trace"].astype(np.float32)
                x.append(p[..., 0])
                q.append(p[..., 1])
                c.append(z["count"])
    x, q = np.stack(x), np.stack(q)
    if not np.isfinite(x).all() or not np.isfinite(q).all():
        raise ValueError("Invalid positions")
    center = np.median(x, axis=0)
    trust = q / (1.0 + ((x - center) / 3.25) ** 2)
    coords = np.average(x, axis=0, weights=trust + 0.004)
    return coords, trust.mean(0), np.mean(c, 0)


def get_meta(folder, key):
    with np.load(folder / (key + ".npz")) as z:
        return z["slots"], z["ya"], z["center"], purity(z["hist"])


def raster_rows(grid, slots, ya):
    yy = ya[:, None, None] + 2 * np.arange(w.W // 2)
    old = grid[slots[:, :, None], yy.clip(0, grid.shape[1] - 1)]
    return np.where(
        (slots[:, :, None] >= 0) & (yy < grid.shape[1]) & np.isfinite(old), old, np.nan
    )


def aligned(grid, slots, ya, center, x, q):
    old = raster_rows(grid, slots, ya)
    actual = x + center[:, None, :]
    g, h, fit = joint.align(old, actual, q)
    valid = ((slots >= 0).sum(1) >= 6)[:, None] & (slots >= 0)
    meta = np.column_stack(
        (np.broadcast_to(ya[:, None] // w.W, slots.shape)[valid], slots[valid])
    )
    return meta, old[valid], actual[g, h][valid], q[g, h][valid], fit[valid], h[valid]


def correction(delta, trust, config):
    sigma, minimum, boost, fraction, limit, start = config
    use = np.isfinite(delta) & (np.abs(delta) < 47.0)
    q = np.where(use, trust, 0.0)
    smooth = gaussian_filter1d(q, sigma, axis=1)
    direction = gaussian_filter1d(
        q * np.where(use, delta, 0.0), sigma, axis=1
    ) / np.maximum(0.01, smooth)
    weight = np.clip((smooth - start) * boost, 0.0, 1.0)
    if minimum:
        weight *= np.clip((np.abs(direction) - minimum) / 2.0, 0.0, 1.0)
    return np.clip(direction, -limit, limit) * weight * fraction


def direct(pts, ix, rows, field, prior, target, trust, config):
    _, amp, blur, minimum, gap = config
    # Blend the displacement at the current vertex with the displacement
    # predicted for its nearest depth. Avoid flattening large near-horizontal
    # strokes in the input. Greater depth gaps need more of the direct term.
    delta = target - prior
    ok = np.isfinite(delta) & (np.abs(delta) < 47.0)
    q = gaussian_filter1d(np.where(ok, trust, 0.0), blur, axis=1)
    avg = gaussian_filter1d(
        trust * np.where(ok, delta, 0.0), blur, axis=1
    ) / np.maximum(0.02, q)
    q = np.maximum(q, 0.80 * trust)
    dx = ra.transfer(pts, ix, rows, field)
    x = ra.transfer(pts, ix, rows, target)
    goal = x - pts[ix, 0]
    probability = ra.transfer(pts, ix, rows, q)
    tilt = abs(goal - dx)
    confidence = np.clip((probability - minimum) * 2.65, 0.0, 1.0)
    offset = abs(ra.transfer(pts, ix, rows, avg))
    if gap > 0:
        confidence *= np.clip((offset - gap + 1.0) / 2.0, 0.0, 1.0)
    confidence *= np.clip((20.0 - tilt) / 12.0, 0.0, 1.0)
    return (dx + amp * confidence * (goal - dx)).clip(-34.0, 34.0)


def variants(key, curves):
    a = JOB["args"]
    pts, lim, sid, grid = bundle.info(curves)
    slots, ya, center, _ = get_meta(a.folder, key)
    x, q, _ = summaries(a.views, key)
    meta, prior, target, trust, fit, choice = aligned(grid, slots, ya, center, x, q)
    ix, rows, *_ = polish.index_rows(pts, lim, sid, meta, True)
    if len(meta) != len(set(map(tuple, meta))):
        raise ValueError("Duplicate identity")
    for recipe in a.recipes:
        out = pts.copy()
        if recipe in PROJECT:
            amp, cost = PROJECT[recipe]
            val = project.differences(
                pts, ix, np.arange(len(meta)), rows, target, trust, cost
            )
            use = (
                (val[:, 2] > 0.025)
                & ((pts[ix, 1] % w.W) > 6)
                & ((pts[ix, 1] % w.W) < w.W - 6)
            )
            v = amp * val[use, 2:3] * val[use, :2].clip(-10.0, 10.0)
            out[ix[use], 0] = np.round(out[ix[use], 0] + v[:, 0], 2)
            if use.any():
                out[:, 1] = vertical.constrain(
                    pts[:, 1],
                    ix[use].astype(np.int32),
                    v[:, 1].astype(float).clip(-2, 2),
                )
        else:
            primary = DIRECT[recipe][0] if recipe in DIRECT else recipe
            field = correction(target - prior, trust, RECIPES[primary])
            if recipe in DIRECT:
                dx = direct(pts, ix, rows, field, prior, target, trust, DIRECT[recipe])
            else:
                dx = ra.transfer(pts, ix, rows, field)
            out[ix, 0] = np.round(out[ix, 0] + dx, 2)
        yield recipe, bundle.split(out, lim, sid, len(curves))


def run_one(key):
    gt = JOB["gt"]
    truth = w.metric._parse_curves(gt.at[key, "curves"], ValueError, key)
    zone = np.asarray(json.loads(gt.at[key, "zone"]), float)
    c = w.parse(JOB["pred"][key])
    y = {"id": key, "base": w.measure(truth, c, zone)}
    if key in JOB["active"]:
        for name, value in variants(key, c):
            y[name] = w.measure(truth, value, zone)
    return y


def write(pair):
    key, cell = pair
    if key not in JOB["active"]:
        return pair
    ((_, out),) = variants(key, w.parse(cell))
    return key, w.pack(out)


def select(folder, test, purity_min, other=False):
    f = pd.read_csv(w.DATA / "dec17/family.csv", dtype={"id": str})
    tag = "test" if test else "validation"
    keys = f[(f.tag == tag) & (f.windows >= 4) & (f.p7 + f.p8 > 0.5)].id
    out = set()
    for key in keys:
        if (folder / (key + ".npz")).exists():
            slots, _, _, value = get_meta(folder, key)
            if ((value >= purity_min) != other) and ((slots >= 0).sum(1) >= 6).any():
                out.add(key)
    if other:
        out.intersection_update(ra.r.eligible(w.DATA / "dec17/family.csv", tag))
    return out


def main():
    choices = list(RECIPES) + list(PROJECT) + list(DIRECT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("folder", type=Path)
    p.add_argument("views", type=Path, nargs="+")
    p.add_argument("--purity", type=float, default=0.91)
    p.add_argument(
        "--other", action="store_true", help="Use less common RGB palettes only"
    )
    p.add_argument("--recipes", choices=choices, nargs="+", default=choices)
    p.add_argument("--save", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--test", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    start = time.monotonic()
    active = select(a.folder, a.test, a.purity, a.other)
    print(f"Selected {len(active)} wells")
    if not active:
        raise ValueError("No matched palette")
    JOB.update(active=active, args=a)
    if a.write:
        if len(a.recipes) != 1:
            p.error("--write requires one recipe")
        with w.fork().Pool(a.jobs) as pool:
            w.dump_zip(
                pool.imap(write, w.read_zip(a.name, a.test), chunksize=1), a.save
            )
        return
    if a.test:
        p.error("--test requires --write")
    gt = w.truth()
    frame = w.roster(gt.index)
    dev = frame[~frame.reserved]
    pred = {k: v for k, v in w.read_zip(a.name) if k in dev.index}
    JOB.update(gt=gt, pred=pred)
    with w.fork().Pool(a.jobs) as pool:
        stats = pool.map(
            run_one,
            sorted(dev.index, key=lambda k: (k not in active, -len(pred[k]))),
            chunksize=1,
        )
    data = dev.join(pd.DataFrame(stats).set_index("id"))
    for name in a.recipes:
        data.loc[~data.index.isin(active), name] = data.base
    w.report(data, a.recipes)
    data.to_csv(a.save)
    print(f"Finished in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
