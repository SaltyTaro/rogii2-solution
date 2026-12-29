"""Cut boundary fragments and locally unprofitable geometry in final well-log curves.

python port.py --train EXTRACT --out DIR
python port.py --train EXTRACT --apply TARGET_FREE_EXTRACT --out DIR

OOF uses five folds grouped by well. Application fits on all labelled training wells and
streams one target well through the model at a time. All temporary files are
under the output directory. The final parquet contains id, ya, c, s.
"""

import os
import sys

sys.dont_write_bytecode = True
for name in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[name] = "1"
THREADS = 6
os.environ["OMP_NUM_THREADS"] = str(THREADS)

import argparse
import csv
import gc
import io
import json
import pickle
import tempfile
import zipfile
import zlib
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import GroupKFold

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
KEY = ["id", "ya", "c", "s"]
EMB = [f"e{i}" for i in range(8)]
SUP = [f"sup{i}" for i in range(8)]
RAW = (
    (
        "n x_first x_last y_first y_last x_mean y_mean x_std rows horiz e_hit e_spread "
        "p_mean p_min p_low r g b ink extra c_k c_n c_len c_win n_sup"
    ).split()
    + EMB
    + SUP
)
TARGETS = ["t_gain", "t_own", "t_in"]
WIDTH = 1600


def physically_affected(c, ya, part, n, seam, run, before, after):
    """Count the points this cut can remove under the 50-point rule before zone clipping.

    A segment owns its start-boundary row. That row is also present in the
    preceding metric window, including when this curve has no segment there.
    """
    head = run.start
    code = (c[head].astype(np.int64) << 40) + (part[head].astype(np.int64) << 20) + ya[head] // 1600 + 1
    labels, inverse = np.unique(np.r_[code, code - 1], return_inverse=True)
    here, previous = np.split(inverse, 2)
    mass = np.add.reduceat(n, head).astype(np.float64)
    shared = np.add.reduceat(seam, head).astype(np.float64)
    owned = np.bincount(here, weights=mass, minlength=len(labels))
    incoming = np.bincount(previous, weights=shared, minlength=len(labels))
    size = owned + incoming
    here, previous = here[run.group], previous[run.group]
    prefix = np.r_[0.0, np.cumsum(seam, dtype=np.float64)]
    earlier_shared = prefix[:-1] - prefix[run.left]

    def removed(points, left, right, total):
        gone = points + np.where(left < 50, left, 0.0) + np.where(right < 50, right, 0.0)
        return np.where((points > 0) & (total >= 50), gone, 0.0)

    own_loss = removed(n, before, after + incoming[here], size[here])
    prev_loss = removed(
        seam, owned[previous] + earlier_shared, shared[run.group] - earlier_shared - seam, size[previous]
    )
    return own_loss + prev_loss


def say(*args):
    print(*args, flush=True)


class Groups:
    def __init__(self, new):
        self.start = np.flatnonzero(new)
        self.end = np.r_[self.start[1:], len(new)]
        self.group = np.repeat(np.arange(len(self.start)), self.end - self.start)
        self.left = self.start[self.group]
        self.right = self.end[self.group] - 1

    def mean(self, x, weight=None):
        if weight is None:
            weight = np.ones(len(x), np.float32)
        return region_mean(x, weight, self.left, self.right + 1)


def region_mean(x, weight, left, stop):
    valid = np.isfinite(x)
    w = weight * valid
    sums = np.r_[0.0, np.cumsum(np.where(valid, x, 0.0) * w, dtype=np.float64)]
    counts = np.r_[0.0, np.cumsum(w, dtype=np.float64)]
    den = counts[stop] - counts[left]
    return np.divide(sums[stop] - sums[left], den, out=np.full(len(left), np.nan), where=den > 1e-6).astype(
        "f4"
    )


def shard_parquet(root, cache, name, cols):
    """Spool Arrow batches by well. Handles arbitrary row-group and well ordering."""
    ids = set()
    f = pq.ParquetFile(root / (name + ".parquet"))
    for b in f.iter_batches(columns=cols, batch_size=65536, use_threads=False):
        frame = b.to_pandas(use_threads=False)
        for wid, part in frame.groupby("id", sort=False):
            ids.add(wid)
            with (cache / f"{wid}.{name}").open("ab") as fp:
                pickle.dump(part.drop(columns="id").reset_index(drop=True), fp, protocol=5)
    return ids


def pop_shard(path):
    if not path.exists():
        return None
    chunks = []
    with path.open("rb") as fp:
        while True:
            try:
                chunks.append(pickle.load(fp))
            except EOFError:
                break
    path.unlink()
    return pd.concat(chunks, ignore_index=True)


def sample_curve(curve):
    """Metric arclength grid including the last point of each polyline part."""
    parts, start = [], 0
    for i, pt in enumerate(curve):
        if pt is None:
            if i - start >= 2:
                parts.append(curve[start:i])
            start = i + 1
    if len(curve) - start >= 2:
        parts.append(curve[start:])
    sizes = np.array([len(p) for p in parts], dtype=np.int64)
    xy = np.concatenate([np.asarray(p, np.float64) for p in parts])
    end = np.cumsum(sizes) - 1
    begin = end + 1 - sizes
    ds = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    ds[end[:-1]] = 2.0
    dist = np.r_[0.0, np.cumsum(ds)]
    count = np.ceil(dist[end] - dist[begin]).astype(np.int64) + 1
    part = np.repeat(np.arange(len(count)), count)
    step = np.arange(len(part)) - np.repeat(count.cumsum() - count, count)
    at = np.where(step == count[part] - 1, dist[end][part], dist[begin][part] + step)
    return np.interp(at, dist, xy[:, 0]), np.interp(at, dist, xy[:, 1]), part


def shape_features(d, curves, cg):
    """Use exact point counts supplied by the extract to map its geometry back to segments."""
    size = len(d)
    spec = ("flat_seam", "xmin", "xmax", "total_dx", "repeat_row", "near_ends", "part")
    out = {k: np.empty(size, np.float32) for k in spec}
    n = d.n.to_numpy(np.int32)
    ya = d.ya.to_numpy()
    for a, stop in zip(cg.start, cg.end):
        sl = slice(a, stop)
        x, y, part = sample_curve(curves[int(d.c.iat[a])])
        wy = np.floor_divide(y, WIDTH).astype(np.int64) * WIDTH
        if (wy[1:] < wy[:-1]).any():
            order = np.argsort(wy, kind="stable")
            x, y, part, wy = x[order], y[order], part[order], wy[order]
        counts = n[sl]
        ends = counts.cumsum()
        first = ends - counts
        if (
            ends[-1] != len(x)
            or not np.array_equal(wy[first], ya[sl])
            or not np.array_equal(wy[ends - 1], ya[sl])
        ):
            raise ValueError("segment geometry differs from the supplied extract")
        last = ends - 1
        dx = np.abs(np.diff(x, prepend=x[0]))
        same_y = np.diff(y, prepend=y[0]) == 0
        dx[first] = 0
        same_y[first] = False
        out["total_dx"][sl] = np.add.reduceat(dx, first)
        out["flat_seam"][sl] = np.add.reduceat((y == wy).astype(np.int32), first)
        out["repeat_row"][sl] = np.add.reduceat(same_y.astype(np.int32), first) / counts
        out["xmin"][sl] = np.minimum.reduceat(x, first)
        out["xmax"][sl] = np.maximum.reduceat(x, first)
        out["part"][sl] = part[first]
        edge = np.minimum(y - np.repeat(y[first], counts), np.repeat(y[last], counts) - y)
        out["near_ends"][sl] = np.add.reduceat((edge <= 4).astype(np.int32), first) / counts
    return out


def best_neighbour(d, nb):
    """Keep coverage and multiplicity, and find the strongest other trajectory at this depth."""
    size = len(d)
    peer = np.full(size, -1, np.int32)
    cover = np.zeros(size, np.float32)
    second = cover.copy()
    mass = cover.copy()
    if nb is None or len(nb) == 0:
        return peer, cover, second, mass

    def key(obj):
        return (
            (obj.c.to_numpy(np.int64) << 40)
            + ((obj.ya.to_numpy(np.int64) // WIDTH) << 20)
            + obj.s.to_numpy(np.int64)
        )

    keys = key(d)
    nk = key(nb)
    ix = np.searchsorted(keys, nk)
    if np.any(ix >= size) or not np.array_equal(keys[ix], nk):
        raise ValueError("overlap references an unknown segment")
    js, sh = nb.j.to_numpy(np.int32), nb.share.to_numpy(np.float32)
    ids = np.lexsort((js, -sh, ix))
    i, j, s = ix[ids], js[ids], sh[ids]
    first = np.r_[0, np.flatnonzero(i[1:] != i[:-1]) + 1]
    other = first[np.diff(np.r_[first, len(i)]) > 1] + 1
    peer[i[first]] = j[first]
    cover[i[first]] = s[first]
    second[i[other]] = s[other]
    mass[i[first]] = np.add.reduceat(s, first)
    return peer, cover, second, mass


def closest_row(d, peer):
    y = d.y_mean.to_numpy(np.float64)
    base = float(np.ceil(y.max() - y.min()) + 10000)
    key = d.c.to_numpy() * base + (y - y.min())
    order = np.argsort(key, kind="stable")
    query = peer * base + (y - y.min())
    right = np.searchsorted(key[order], query).clip(0, len(key) - 1)
    left = np.maximum(0, right - 1)
    match = order[np.where(np.abs(key[order[left]] - query) < np.abs(key[order[right]] - query), left, right)]
    ok = (d.c.to_numpy()[match] == peer) & (np.abs(y[match] - y) <= 80)
    return match, ok


def make_features(d, nb, curves):
    a = {k: d[k].to_numpy(np.float32) for k in RAW}
    c = d.c.to_numpy(np.int32)
    ya = d.ya.to_numpy(np.int32)
    row = np.arange(len(d))
    cg = Groups(np.r_[True, c[1:] != c[:-1]])
    piece = Groups(np.r_[True, (c[1:] != c[:-1]) | (ya[1:] != ya[:-1])])
    geom = shape_features(d, curves, cg)
    pg = Groups(np.r_[True, (c[1:] != c[:-1]) | (geom["part"][1:] != geom["part"][:-1])])
    continuous = Groups((row == pg.left) | (row == piece.left))
    f = {}
    for k in (
        "n rows horiz x_mean x_std e_hit e_spread p_mean p_min p_low r g b ink extra c_n c_k c_len c_win n_sup".split()
        + EMB
        + SUP
    ):
        f[k] = a[k]
    n, x, y = a["n"], a["x_mean"], a["y_mean"]
    yf, yl = a["y_first"], a["y_last"]
    left, right = np.maximum(pg.left, row - 1), np.minimum(pg.right, row + 1)
    f["sat"] = np.maximum.reduce([a[k] for k in "rgb"]) - np.minimum.reduce([a[k] for k in "rgb"])
    f["absolute_dx"] = np.abs(a["x_last"] - a["x_first"])
    f["straight"] = np.hypot(f["absolute_dx"], a["rows"]) / n
    f["total_dx"] = geom["total_dx"] / n
    f["xspan"] = geom["xmax"] - geom["xmin"]
    f["retrace_x"] = geom["total_dx"] / np.maximum(1, f["xspan"])
    f["repeat_row"] = geom["repeat_row"]
    f["near_ends"] = geom["near_ends"]
    f["flat_seam"] = seam = geom["flat_seam"]
    f["from_top"] = yf - ya
    f["to_bottom"] = WIDTH - (yl - ya)
    f["depth_fraction"] = (y - y.min()) / max(1, y.max() - y.min())
    f["well_x"] = (x - x.min()) / max(1, x.max() - x.min())
    f["piece_before"] = row - piece.left
    f["piece_after"] = piece.right - row
    f["part_before"] = yf - yf[pg.left]
    f["part_after"] = yl[pg.right] - yl
    f["run_before"] = yf - yf[continuous.left]
    f["run_after"] = yl[continuous.right] - yl
    f["run_points"] = np.add.reduceat(n, continuous.start)[continuous.group]
    sums = np.r_[0.0, np.cumsum(n, dtype=np.float64)]
    before = sums[row] - sums[continuous.left]
    after = sums[continuous.right + 1] - sums[row + 1]
    f["points_before"] = before
    f["points_after"] = after
    f["cut_mass"] = n + np.where(before < 50, before, 0) + np.where(after < 50, after, 0)
    f["mass_fraction"] = f["cut_mass"] / a["c_n"]
    f["seam_coverage"] = np.add.reduceat(seam, piece.start)[piece.group]
    prev = np.maximum(piece.left - 1, 0)
    f["previous_window"] = np.where((c[prev] == c) & (ya[prev] == ya - WIDTH), a["c_n"][prev], 0.0)
    f["boundary_cut"] = (
        (seam > 0)
        & (f["seam_coverage"] >= 50)
        & ((f["previous_window"] < 50) | (a["c_n"] - f["seam_coverage"] < 50))
    )
    win = ya // WIDTH
    counts = np.bincount(win[piece.start], weights=(a["c_n"][piece.start] >= 50))
    f["n_active"] = counts[win]
    f["n_typical"] = np.full(len(d), np.median(counts[counts > 0]) if np.any(counts > 0) else 0)
    f["window_density"] = np.bincount(win, weights=n)[win] / WIDTH
    peer, cover, second, mass = best_neighbour(d, nb)
    closest, valid = closest_row(d, peer)
    f["overlap"], f["second"], f["overlap_sum"] = cover, second, mass
    for k in ("extra", "c_n", "c_len", "c_win"):
        f["peer_" + k] = np.where(valid, a[k][closest], np.nan)
    f["peer_overlap"] = np.where(valid, cover[closest], np.nan)
    f["mutual_peer"] = valid & (peer[closest] == c)
    # A stretch has the same neighbouring prediction and substantial shared coverage.
    owner = np.where(cover >= 0.38, peer, -1)
    stretch = Groups((row == pg.left) | np.r_[True, owner[1:] != owner[:-1]])
    f["stretch_count"] = stretch.right - stretch.left + 1
    f["stretch_before"] = y - yf[stretch.left]
    f["stretch_after"] = yl[stretch.right] - y
    f["stretch_share"] = stretch.mean(cover)
    f["own_piece_overlap"] = piece.mean(cover)
    f["own_curve_overlap"] = cg.mean(cover)
    for k, v in [
        ("n", n),
        ("ink", a["ink"]),
        ("confidence", a["p_mean"]),
        ("horiz", a["horiz"]),
        ("support", a["n_sup"]),
        ("x", x),
        ("sat", f["sat"]),
        ("overlap", cover),
    ]:
        typical = cg.mean(v)
        local = piece.mean(v)
        f["piece_" + k] = local
        if k != "overlap":
            f["curve_" + k] = typical
        if k in ("x", "ink", "horiz", "sat", "confidence"):
            f["from_curve_" + k] = np.abs(v - typical)
            f["from_peer_" + k] = np.where(valid, np.abs(v - typical[closest]), np.nan)
        f["local_" + k] = region_mean(
            v, np.ones_like(n), np.maximum(pg.left, row - 3), np.minimum(pg.right, row + 3) + 1
        )
    f["x_curve_deviation"] = cg.mean(np.abs(x - f["curve_x"]))
    f["x_piece_deviation"] = piece.mean(np.abs(x - f["piece_x"]))
    f["dx_prev"] = np.abs(x - x[left])
    f["dx_next"] = np.abs(x - x[right])
    f["x_bend"] = np.abs(x[left] + x[right] - 2 * x)
    for offset in (3, 12):
        il = np.maximum(pg.left, row - offset)
        ir = np.minimum(pg.right, row + offset)
        frac = np.clip((y - y[il]) / np.maximum(1, y[ir] - y[il]), 0, 1)
        f[f"bridge{offset}"] = np.abs(x - (x[il] + frac * (x[ir] - x[il])))
    weights = np.maximum(0.04, 1.0 - cover) ** 2
    flank_l = np.maximum(pg.left, stretch.left - 6)
    flank_r = np.minimum(pg.right + 1, stretch.right + 7)
    for grp, keys in [("emb", EMB), ("colour", list("rgb")), ("support", SUP)]:
        distances = {
            k: np.zeros(len(d), np.float32)
            for k in ("own", "peer", "piece", "peer_piece", "left", "right", "jump", "local")
        }
        for k in keys:
            v = a[k]
            curve_ref = cg.mean(v, weights)
            piece_ref = piece.mean(v, weights)
            refs = {
                "own": curve_ref,
                "peer": curve_ref[closest],
                "piece": piece_ref,
                "peer_piece": piece_ref[closest],
                "left": region_mean(v, weights, flank_l, stretch.left),
                "right": region_mean(v, weights, stretch.right + 1, flank_r),
                "jump": (v[left] + v[right]) * 0.5,
                "local": region_mean(
                    v, weights, np.maximum(pg.left, row - 12), np.minimum(pg.right, row + 12) + 1
                ),
            }
            for dest, ref in refs.items():
                distances[dest] += (v - ref) ** 2
        for k, dist in distances.items():
            f[grp + "_" + k] = np.where(valid, dist, np.nan) if k.startswith("peer") else dist
        f[grp + "_advantage"] = np.where(valid, distances["own"] - distances["peer"], np.nan)
    affected = physically_affected(c, ya, geom["part"], n, seam, continuous, before, after)
    return np.column_stack(list(f.values())).astype(np.float32), list(f), affected >= 6


def fold_assignment(ids, seed):
    ids = np.array(sorted(ids))
    return [
        (ids[tr].tolist(), ids[va].tolist())
        for tr, va in GroupKFold(5, shuffle=True, random_state=seed).split(ids, groups=ids)
    ]


def extract_wells(root, scratch, labelled):
    ids = shard_parquet(root, scratch, "segs", KEY + RAW + (TARGETS if labelled else []))
    shard_parquet(root, scratch, "nb", KEY + ["j", "share"])
    csv.field_size_limit(2**31 - 1)
    with zipfile.ZipFile(root / "final_curves.csv.zip") as z, z.open(z.namelist()[0]) as fp:
        for record in csv.DictReader(io.TextIOWrapper(fp, encoding="utf-8-sig", newline="")):
            wid = record["id"]
            if wid not in ids:
                continue
            ids.remove(wid)
            d = pop_shard(scratch / f"{wid}.segs").sort_values(["c", "ya", "s"], ignore_index=True)
            other = pop_shard(scratch / f"{wid}.nb")
            x, names, eligible = make_features(d, other, json.loads(record["curves"]))
            keys = d[["ya", "c", "s"]].to_numpy(np.int32)
            keys = np.column_stack((keys, eligible))
            labels = d[TARGETS].to_numpy(np.float32) if labelled else None
            yield wid, keys, x, labels, names
    if ids:
        raise ValueError("missing final geometry for segment wells")


def fitting_arrays(cache, ids, col, seed, target):
    """Draw rows from training wells and compute the regression or classifier target."""
    rows, labels, weights = [], [], []
    for wid in ids:
        x = np.load(cache / f"{wid}.x.npy", mmap_mode="r")
        keys = np.load(cache / f"{wid}.keys.npy", mmap_mode="r")
        gain, own, inside = np.load(cache / f"{wid}.y.npy").T
        impact = x[:, col["mass_fraction"]] / np.maximum(1.0, x[:, col["n_active"]])
        visible = (inside > 0.05) & np.isfinite(gain)
        nwin = len(np.unique(keys[:, 0]))
        if target == "margin":
            # Normalize the signed window-score change by the estimated size of the edit.
            value = np.clip(gain / np.maximum(impact, 1e-7), -1.65, 1.45)
            weight = np.sqrt(np.clip(impact * 650, 0.12, 12) / max(nwin / 30.0, 0.20))
        else:
            # The positive and negative classes are weighted by their score consequences.
            visible &= np.abs(gain) > 1e-9
            value = (gain > 0).astype(np.float32)
            weight = 500 * np.minimum(np.abs(gain), np.maximum(0.012, 6 * impact)) / max(nwin / 30.0, 0.2)
        # Inverse sampling weights restore the prevalence of deliberately enriched rows.
        rare = (gain > 0) | (own < 0.80) | (x[:, col["c_k"]] < 5)
        prob = np.where(rare, 0.74, 0.12)
        rng = np.random.default_rng((seed + zlib.crc32(wid.encode("utf-8"))) % 2**32)
        take = visible & (rng.random(len(x)) < prob)
        rows.append(x[take])
        labels.append(value[take])
        weights.append((weight[take] / prob[take]).astype(np.float32))
    return np.concatenate(rows), np.concatenate(labels), np.concatenate(weights)


def fit(cache, ids, col, seed, target):
    x, y, weight = fitting_arrays(cache, ids, col, seed, target)
    dataset = lgb.Dataset(x, label=y, weight=weight / weight.mean(), params={"max_bin": 63})
    params = dict(
        objective="binary" if target == "utility" else "regression",
        learning_rate=0.06,
        num_leaves=39,
        min_data_in_leaf=95,
        lambda_l2=5.0,
        feature_fraction=0.80,
        max_bin=63,
        deterministic=True,
        force_col_wise=True,
        histogram_pool_size=72,
        num_threads=THREADS,
        verbosity=-1,
        seed=seed,
    )
    dataset.construct()
    del x, y, weight
    gc.collect()
    return lgb.train(params, dataset, num_boost_round=235)


def cut_table(wid, keys, x, col, models):
    """Combine shared-row and short-run cuts with the learned segment decision."""
    height = x[:, col["run_before"]] + x[:, col["run_after"]] + x[:, col["rows"]]
    fixed = (x[:, col["boundary_cut"]] > 0) | (
        (height < 5) & (x[:, col["run_points"]] >= 50) & (x[:, col["c_k"]] <= 4)
    )
    margin = models["margin"].predict(x, num_threads=THREADS).astype(np.float32)
    utility = models["utility"].predict(x, num_threads=THREADS).astype(np.float32)
    learned = 0.5 * margin + 0.5 * (utility - 0.5) > 0.055
    learned &= keys[:, 3].astype(bool)
    df = pd.DataFrame(keys[fixed | learned, :3], columns=KEY[1:])
    df["id"] = wid
    return df[KEY]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--apply", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=73, help="group partition, sampling and model seed")
    opt = ap.parse_args()
    opt.out.mkdir(parents=True, exist_ok=True)
    output = []
    with tempfile.TemporaryDirectory(prefix="geometry-", dir=opt.out) as tmp:
        cache = Path(tmp)
        ids = []
        for wid, keys, x, labels, names in extract_wells(opt.train, cache, True):
            ids.append(wid)
            np.save(cache / f"{wid}.keys.npy", keys)
            np.save(cache / f"{wid}.x.npy", x)
            np.save(cache / f"{wid}.y.npy", labels)
        if not ids:
            raise ValueError("training extract contains no segments")
        col = {name: i for i, name in enumerate(names)}
        ids.sort()
        folds = fold_assignment(ids, opt.seed) if opt.apply is None else [(ids, None)]
        for k, (train, valid) in enumerate(folds):
            models = {
                target: fit(cache, train, col, opt.seed + k, target) for target in ("margin", "utility")
            }
            if valid is None:
                shard = cache / "apply"
                shard.mkdir()
                for wid, keys, x, _, test_names in extract_wells(opt.apply, shard, False):
                    if test_names != names:
                        raise ValueError("application features differ from training features")
                    output.append(cut_table(wid, keys, x, col, models))
            else:
                for wid in valid:
                    keys = np.load(cache / f"{wid}.keys.npy", mmap_mode="r")
                    x = np.load(cache / f"{wid}.x.npy", mmap_mode="r")
                    output.append(cut_table(wid, keys, x, col, models))
                # Close the final view before Windows removes the temporary directory.
                del keys, x
            del models
            gc.collect()
            say("completed fit", k + 1, "of", len(folds))
    table = (
        pd.concat(output, ignore_index=True)
        if output
        else pd.DataFrame({k: pd.Series(dtype="string" if k == "id" else "int32") for k in KEY})
    )
    table = table.sort_values(KEY, ignore_index=True)
    if table.duplicated().any():
        raise ValueError("duplicate cut")
    with tempfile.TemporaryDirectory(prefix="write-", dir=opt.out) as tmp:
        pending = Path(tmp) / "cut.parquet"
        table.to_parquet(pending, index=False)
        os.replace(pending, opt.out / "cut.parquet")
    say("cuts", len(table))


if __name__ == "__main__":
    main()
