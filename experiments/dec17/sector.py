"""Compare path estimates for the dense set of colour-coded sector logs."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

import joint as j
import polish
import wells as w


JOB = {}
MODES = {
    "half": (0.5, 8.0, False),
    "near": (0.85, 6.0, False),
    "trust": (0.95, 16.0, True),
    "source": (1.0, 30.0, False),
    "average": (0.5, 20.0, False),
    "cautious": (0.35, 6.0, True),
    "aligned": (0.66, 10.0, True),
    "voted": (0.83, 14.0, True),
    "weighted": (0.54, 10.0, True),
    "robust": (0.92, 12.0, False),
    "broad": (0.65, 15.0, False),
}


def fields(key, args, method="follow"):
    folder = args.folder / key
    meta = np.load(folder / "meta.npy")
    feat = np.load(folder / "input.npy", mmap_mode="r")
    score = np.zeros((len(meta), j.H, polish.st.NT * 2), np.float32)
    for path in args.probs:
        score += np.load(path / (key + ".npy"))
    if not np.isfinite(score).all():
        raise ValueError(f"Non-finite prediction in {key}")
    base = polish.estimate(feat, score / len(args.probs), method)
    return meta, base


def match(key, group, models):
    # At test time each augmented view is aligned to the same original trace.
    coords, weights, confidence, p7p8 = [], [], [], []
    presence, votes, unused, spare = [], [], [], []
    high = []
    for model in models:
        prior, s, center, info, seen, prob, count = j.load(key, group, model)
        coord, quality = j.decode(prob)
        r, c, agreement = j.align(prior, coord, seen)
        with np.load(model / (key + ".npz")) as file:
            if "trace" in file:
                high.append(file["trace"][r, c].astype(np.float32))
        coords.append(coord[r, c])
        weights.append(seen[r, c] * quality[r, c])
        confidence.append(agreement)
        p7p8.append(count[:, 7:9].sum(1))
        active = seen[r, c]
        presence.append(active.mean(-1))
        votes.append(count)
        # The best unassigned channel is a separate, image-derived proposal.
        best = np.where(s < 0, active.mean(-1), -1.0).argmax(1)
        channel = c[np.arange(len(c)), best]
        unused.append(coord[np.arange(len(c)), channel])
        spare.append(seen[np.arange(len(c)), channel])
    path = np.average(coords, 0, weights=np.maximum(weights, 0.05))
    shift = np.nan_to_num(path - prior)
    valid = np.isfinite(prior)
    trust = np.mean(weights, axis=0)
    trust *= np.clip(np.mean(confidence, axis=0)[..., None] * 2.5, 0, 1)
    trusted = (np.mean(p7p8, axis=0) > 0.40) & ((s >= 0).sum(1) >= 6)
    aux = {
        "count": np.mean(votes, 0),
        "support": np.mean(presence, 0),
        "agreement": np.mean(confidence, 0),
        "uncertainty": np.std(coords, axis=0),
        "extra": np.average(unused, 0, weights=np.maximum(spare, 0.03)),
        "visible": np.mean(spare, 0),
        "spread": np.std(unused, 0),
        "prior": prior,
    }
    if high:
        x, quality = np.moveaxis(np.stack(high), -1, 0)
        mid = np.median(x, axis=0)
        support = quality / (1.0 + ((x - mid) / 4.0) ** 2)
        path = np.average(x, axis=0, weights=support + 0.005)
        path[:, :, 1::2] += center[:, None, :]
        path[:, :, 2::2] += ((center[:, 1:] + center[:, :-1] + 1) // 2)[:, None, :]
        path[:, :, 0] += center[:, 0:1]
        strength = support.mean(0) * np.minimum(1.0, aux["agreement"][:, :, None] * 2.2)
        aux["dense"] = path, strength
    return s, info[:, 0].astype(int), shift, valid, trust, trusted, (coord, seen, count, center, c), aux


def mapped(meta, index, ya):
    idx = {(k * w.W, s): i for i, (k, s) in enumerate(meta)}
    mapped = np.array([[idx.get((y, s), -1) for s in row] for y, row in zip(ya, index)])
    if np.any((mapped < 0) != (index < 0)):
        raise ValueError("Mismatched group metadata")
    return mapped


def adjust(base, model, ids, option):
    slots, _, shift, valid, trust, allowed, _, _ = model
    scale, limit, reweight = MODES[option]
    active = (slots >= 0) & allowed[:, None]
    p = ids[active]
    u = shift[active].clip(-limit, limit)
    coeff = trust[active]
    conf = np.clip(coeff * (1.3 if reweight else 3.0), 0, 1)
    if option in ("voted", "weighted", "robust"):
        sigma = model[-1]["uncertainty"][active]
        conf *= 1.0 / (1.0 + (sigma / 3.5) ** 2)
    change = (u - base[p]) * conf * scale * valid[active]
    out = base.copy()
    out[p] += gaussian_filter1d(change, 0.75, axis=-1)
    return out


def with_points(pts, index, field):
    out = pts.copy()
    if index is not None:
        ix, s, jx, u, damp = index
        d = damp * ((1.0 - u) * field[s, jx] + u * field[s, jx + 1])
        out[ix, 0] = np.round(out[ix, 0] + d, 2)
    return out


def redraw(curves, model, mode, p8=0.8):
    # Evaluate a complete independent trace and count estimates on clean, full windows.
    slots, ya, _, valid, _, allowed, (coord, seen, count, center, c), _ = model
    remove = [set() for _ in curves]
    extra = [[] for _ in curves]
    new = []
    for i in np.flatnonzero(allowed):
        old = slots[i, slots[i] >= 0]
        n = len(old)
        visibility = seen[i].mean(1)
        ranking = np.argsort(-visibility)
        if mode == "direct":
            requested = n
        elif mode == "eight":
            requested = 8
        elif mode == "style":
            requested = 8 if p8 > 0.5 else 7
        else:
            requested = n
        y0 = ya[i]
        step = j.STEP
        if visibility[ranking[min(requested - 1, 6)]] < 0.65:
            continue
        if mode == "count":
            if n == 8 and p8 < 0.35:
                worst = int(np.argmin(visibility[c[i, :n]]))
                remove[old[worst]].add(y0 // w.W)
            if n > 8:
                for k in np.argsort(visibility[c[i, :n]])[: n - 8]:
                    remove[old[k]].add(y0 // w.W)
            if n != 7 or p8 < 0.65:
                continue
            channels = [z for z in ranking if z not in c[i, :n]][:1]
            targets = [-1]
        else:
            channels = ranking[:requested]
            targets = list(old) + [-1] * max(requested - n, 0)
            for s in old:
                remove[s].add(y0 // w.W)
        for z, s in zip(channels, targets):
            if mode == "count" and visibility[z] < 0.55:
                continue
            path = center[i] + coord[i, z]
            y = np.arange(j.H) * step + step // 2 + y0
            line = np.column_stack((path.round(2), y))
            if s >= 0:
                extra[s].append(line)
            else:
                new.append([line])
    return rebuild(curves, remove, extra, new)


def rebuild(curves, remove, extra, new):
    result = []
    for s, parts in enumerate(curves):
        if not remove[s] and not extra[s]:
            result.append(parts)
            continue
        updated = list(extra[s])
        for part in parts:
            k = np.floor(part[:, 1] / w.W).astype(int)
            keep = ~np.isin(k, list(remove[s]))
            if keep.all():
                updated.append(part)
                continue
            edges = np.flatnonzero(np.diff(np.r_[False, keep, False]))
            for a, b in edges.reshape(-1, 2):
                if b > a + 1:
                    updated.append(part[a:b])
        if updated:
            result.append(sorted(updated, key=lambda p: p[0, 1]))
    return result + new[: w.metric.MAX_CURVES - len(result)]


def evaluate(key):
    a = JOB["args"]
    gt = JOB["gt"]
    gt_curves = w.metric._parse_curves(gt.at[key, "curves"], ValueError, key)
    zone = np.asarray(json.loads(gt.at[key, "zone"]))
    c = w.parse(JOB["pred"][key])
    pts, sizes, sid = w.metric._flat(c)
    lim = np.r_[0, np.cumsum(sizes)]
    meta, base = fields(key, a)
    index = polish.index_rows(pts, lim, sid, meta, True)
    model = match(key, a.group, a.models)
    ids = mapped(meta, model[0], model[1])
    profile = {"id": key}
    baseline = polish.apply(pts, lim, sid, len(c), index, base)
    for opt in a.options:
        if opt in MODES:
            f = adjust(base, model, ids, opt)
            curves = polish.apply(pts, lim, sid, len(c), index, f)
        else:
            curves = redraw(baseline, model, opt, JOB["style"][key])
        profile[opt] = w.measure(gt_curves, curves, zone)
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("folder", type=Path)
    parser.add_argument("group", type=Path)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--probs", type=Path, nargs="+", required=True)
    parser.add_argument("--sector", type=Path, required=True)
    parser.add_argument("--ref", type=Path, required=True)
    parser.add_argument(
        "--options",
        nargs="+",
        choices=list(MODES) + ["direct", "style", "eight", "count"],
        default=list(MODES) + ["direct", "style", "eight", "count"],
    )
    parser.add_argument("--jobs", type=int, default=22)
    parser.add_argument("--save", type=Path, required=True)
    a = parser.parse_args()
    start = time.time()
    ref = pd.read_csv(a.ref, index_col="id")
    style = pd.read_csv(a.sector, index_col="id")
    style = style[(style.tag == "validation") & (style.windows >= 4)]
    keys = sorted(set(ref[~ref.reserved].index) & set(style.index))
    gt = w.truth()
    pred = {k: v for k, v in w.read_zip(a.name) if k in keys}
    if w.roster(pd.Index(keys)).reserved.any():
        raise ValueError("Reserved well in search")
    JOB.update(gt=gt, pred=pred, args=a, style=style.p8.to_dict())
    print(f"Measuring {len(keys)} wells in {time.time() - start:.1f}s", flush=True)
    with w.fork().Pool(a.jobs) as pool:
        rows = pool.map(evaluate, sorted(keys, key=lambda k: -len(pred[k])), chunksize=1)
    stats = ref.join(pd.DataFrame(rows).set_index("id"))
    for f in a.options:
        stats[f] = stats[f].fillna(ref.follow)
    w.report(stats, a.options, "follow")
    stats.to_csv(a.save)
    print(f"Finished in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
