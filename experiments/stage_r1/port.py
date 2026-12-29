"""Iterative selection of ROGII curve pieces.

python port.py --train EXTRACT --out DIR
python port.py --train EXTRACT --apply TARGET_FREE_EXTRACT --out DIR

Training uses window F matrices only to construct targets and fitting weights.
Application reads the pieces and pairs parquet files. Temporary feature arrays
and models are removed before the two edit tables are written.
"""

import os
import sys

sys.dont_write_bytecode = True
for variable in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "1"
os.environ["OMP_NUM_THREADS"] = "6"
import argparse
import gc
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

pa.set_cpu_count(1)
pa.set_io_thread_count(1)


KEY = ["id", "ya", "curve"]


WIN = ["id", "ya"]


RAW = """n rows curve_len curve_windows n_parts pieces_in_window len_rank len_share
p_mean p_min p_q10 p_zero x_std x_rel straight slope horiz ov_any ov_long ov_other
ov_other_long w_mean w_q90 k_mean k2 c_r c_g c_b c_sat c_dark c_col c_hue_disp
c_std src e_cov e_std e_jump qh kept nkept track_survival near_count max_cover
max_back max_mutual max_dup sum_cover n_cover n_suppress back p ref_q ref_src""".split()


def log(*args):
    print(*args, flush=True)


class Pool:
    def __init__(self, root, wells=None, pair_groups=None):
        self.root = Path(root)
        self.well_filter = wells
        self.pair_groups = pair_groups
        df = pq.read_table(
            self.root / "pieces.parquet",
            columns=KEY + RAW,
            filters=None if wells is None else [("id", "in", list(wells))],
            use_threads=False,
        ).to_pandas()
        df = df.sort_values(KEY).reset_index(drop=True)
        self.keys = df[KEY].copy()
        self.keys["id"] = self.keys.id.astype("category")
        if self.keys.duplicated().any():
            raise ValueError("duplicate piece keys")
        self.groups = self.keys.id.cat.codes.to_numpy(dtype=np.int32)
        self.curves = df.curve.to_numpy(np.int32)
        self.y = df.ya.to_numpy(np.int32)
        self.starts = np.r_[
            0,
            np.flatnonzero(
                (self.groups[1:] != self.groups[:-1]) | (self.y[1:] != self.y[:-1])
            )
            + 1,
            len(df),
        ]
        self.windows = self.keys.iloc[self.starts[:-1]][WIN].reset_index(drop=True)
        self.wi = np.repeat(
            np.arange(len(self.windows), dtype=np.int32), np.diff(self.starts)
        )
        self.values = {c: np.ascontiguousarray(df[c], dtype=np.float32) for c in RAW}
        self.kept = self.values["kept"].astype(bool)
        self.ids = self.keys.id.cat.categories
        self.gaps = np.diff(self.starts)
        self.regional = None
        del df
        self.read_pairs()

    def read_pairs(self):
        """Encode endpoints as local row offsets, reading one Arrow batch at a time."""
        pf = pq.ParquetFile(self.root / "pairs.parquet")
        # For a test shard, accumulate only its filtered edges. On a full training extract
        # one preallocation avoids copying every batch twice.
        total = pf.metadata.num_rows if self.well_filter is None else 0
        cs = int(self.curves.max()) + 1
        ys = int(self.y.max()) + 1
        keys = (self.groups.astype(np.int64) * ys + self.y) * cs + self.curves
        wid = np.empty(total, np.int32)
        ij = np.empty((total, 2), np.int32)
        features = np.empty((total, 4), np.float32)
        chunks = []
        pos = 0
        for batch in pf.iter_batches(
            batch_size=131072, row_groups=self.pair_groups, use_threads=False
        ):
            df = batch.to_pandas()
            codes = self.ids.get_indexer(df.id).astype(np.int64, copy=False)
            if self.well_filter is not None:
                keep = codes >= 0
                if not keep.any():
                    continue
                df = df.loc[keep]
                codes = codes[keep]
            prefix = (codes * ys + df.ya.to_numpy()) * cs
            ikey, jkey = prefix + df.i.to_numpy(), prefix + df.j.to_numpy()
            i, j = (
                np.minimum(np.searchsorted(keys, v), len(keys) - 1)
                for v in (ikey, jkey)
            )
            valid = (
                (keys[i] == ikey)
                & (keys[j] == jkey)
                & (codes >= 0)
                & (df.i.to_numpy() < cs)
                & (df.j.to_numpy() < cs)
                & (df.ya.to_numpy() < ys)
            )
            i, j = i[valid], j[valid]
            w = self.wi[i]
            if not np.array_equal(w, self.wi[j]):
                raise ValueError("cross-window edge")
            end = pos + len(i)
            vv = df.loc[valid, ["s", "p_dup", "emb_d", "emb_dz"]].to_numpy(np.float32)
            if self.well_filter is None:
                wid[pos:end] = w
                ij[pos:end, 0] = i - self.starts[w]
                ij[pos:end, 1] = j - self.starts[w]
                features[pos:end] = vv
            elif len(w):
                jj = np.column_stack((i - self.starts[w], j - self.starts[w])).astype(
                    np.int32
                )
                chunks.append((w, jj, vv))
            pos = end
        if chunks:
            wid, ij, features = (
                np.concatenate([c[j] for c in chunks]) for j in range(3)
            )
            chunks.clear()
        ix = np.argsort(wid[:pos], kind="stable")
        counts = np.bincount(wid[:pos], minlength=len(self.windows))
        self.edge_starts = np.r_[0, counts.cumsum()]
        self.ij = ij[ix]
        self.edges = features[ix]
        log(
            "pool",
            len(self.keys),
            "pieces",
            len(self.windows),
            "windows",
            pos,
            "directed edges",
        )

    def matrices(self, w):
        lo, hi = self.starts[w : w + 2]
        a, b = self.edge_starts[w : w + 2]
        ij = self.ij[a:b]
        n = hi - lo
        s = np.zeros((n, n), np.float32)
        p = np.zeros_like(s)
        e = np.full_like(s, np.nan)
        z = e.copy()
        (
            s[ij[:, 0], ij[:, 1]],
            p[ij[:, 0], ij[:, 1]],
            e[ij[:, 0], ij[:, 1]],
            z[ij[:, 0], ij[:, 1]],
        ) = self.edges[a:b].T
        # The duplicate classifier is ordered. Use both directions when available.
        both = (s > 0) & (s.T > 0)
        dup = np.where(both, 0.5 * (p + p.T), np.fmax(p, p.T))
        mutual = np.sqrt(s * s.T)
        return s, dup, mutual, np.fmin(e, e.T), np.fmin(z, z.T)

    def static_features(self):
        v = self.values
        extras = {}

        def put(name, value):
            extras[name] = np.asarray(value, dtype=np.float32)

        # Support elsewhere on the same trajectory and in the same horizontal track.
        df = self.keys.copy()
        for c in [
            "qh",
            "k_mean",
            "e_jump",
            "p_zero",
            "rows",
            "horiz",
            "x_rel",
            "w_mean",
            "c_sat",
            "max_mutual",
        ]:
            df[c] = v[c]
        track = df.groupby(["id", "curve"], observed=True, sort=False)
        for c in [
            "k_mean",
            "e_jump",
            "p_zero",
            "rows",
            "horiz",
            "x_rel",
            "w_mean",
            "c_sat",
            "max_mutual",
        ]:
            put("trajectory_" + c, track[c].transform("mean"))
        put("trajectory_x_spread", track.x_rel.transform("std"))
        # Whole-well horizontal occupancy profiles, in overlapping 1/16-width bands.
        row_weight = np.clip(v["rows"] / 1600, 0, 1)
        ns = len(self.windows)
        wgroup = self.groups[self.starts[:-1]]
        nwin = np.bincount(wgroup)
        band = np.clip((v["x_rel"] * 16).astype(int), 0, 15)
        for name, weights in [
            ("kept", self.kept),
            ("layer", (np.isin(v["src"], [1, 3])) * row_weight * 0.5),
            ("identity", (v["src"] >= 4) * row_weight * 0.25),
            ("plain", np.isin(v["src"], [0, 2]) * row_weight * 0.5),
        ]:
            hist = np.bincount(
                self.wi * 16 + band, weights=weights, minlength=ns * 16
            ).reshape(ns, 16)
            smooth = hist.copy()
            smooth[:, 1:] += 0.5 * hist[:, :-1]
            smooth[:, :-1] += 0.5 * hist[:, 1:]
            across = np.zeros((len(nwin), 16))
            np.add.at(across, wgroup, smooth)
            across /= nwin[:, None]
            put("band_" + name, smooth[self.wi, band])
            put("well_band_" + name, across[self.groups, band])
        # Other windows on this well give a local reference for missing and excess tracks.
        frame = self.windows.copy()
        foldsrc = [v["src"] == j for j in range(8)]
        for name, weight in [
            ("selected", self.kept),
            ("rows_selected", row_weight * self.kept),
            ("ink_count", v["k2"] * self.kept),
            ("dark", v["c_dark"] * self.kept),
        ] + [("source" + str(j), row_weight * s) for j, s in enumerate(foldsrc)]:
            frame[name] = np.bincount(self.wi, weights=weight, minlength=ns)
            put("window_" + name, frame[name].to_numpy()[self.wi])
            median = frame.groupby("id", observed=True)[name].transform("median")
            put("well_" + name, median.to_numpy()[self.wi])
        self.regional = frame
        cols = list(RAW) + list(extras)
        return np.column_stack([v[c] for c in RAW] + list(extras.values())).astype(
            np.float32, copy=False
        ), cols

    def graph_features(self, selected, outer=None):
        """For each piece compare it with the set excluding itself, and assign independent witnesses."""
        result = None
        names = None
        v = self.values
        for w in range(len(self.windows)):
            lo, hi = self.starts[w : w + 2]
            sl = slice(lo, hi)
            if outer is not None and not outer[w]:
                continue
            s, dup, mutual, emb, dz = self.matrices(w)
            active = np.flatnonzero(selected[sl])
            n = hi - lo
            row = np.arange(n)
            src = v["src"][sl].astype(int)
            q = np.clip(v["qh"][sl], 0, 1)
            f = {}

            def put(name, value):
                f[name] = np.broadcast_to(value, (n,))

            put("current_size", len(active))
            put("is_active", selected[sl])
            xdiff = np.abs(v["x_rel"][sl, None] - v["x_rel"][None, sl])
            for width in [0.035, 0.12]:
                near = xdiff[:, active] < width
                put("local_count" + str(width), near.sum(1) - selected[sl])
                put(
                    "local_k2" + str(width),
                    near @ v["k2"][sl][active] - selected[sl] * v["k2"][sl],
                )
            # Rank the best and second competing active pieces; diagonal has no edge.
            relation = dup * (0.3 + 0.7 * mutual)
            if len(active):
                rel = relation[:, active]
                order = np.argsort(-rel, axis=1, kind="stable")
                idx = active[order[:, 0]]
                high = rel[row, order[:, 0]]
                low = (
                    rel[row, order[:, 1]]
                    if len(active) > 1
                    else np.zeros(n, np.float32)
                )
            else:
                idx = np.zeros(n, int)
                order = np.empty((n, 0), int)
                high = low = np.zeros(n, np.float32)
            put("competitor_strength", high)
            put("second_strength", low)
            for k in (0, 1):
                j = active[order[:, k]] if len(active) > k else idx
                valid = (relation[row, j] > 0) if len(active) > k else np.zeros(n, bool)
                for c, values in [
                    ("over", s[row, j]),
                    ("back", s[j, row]),
                    ("dup", dup[row, j]),
                    ("id_dist", emb[row, j]),
                    ("id_z", dz[row, j]),
                    ("qh", q[j]),
                    ("survival", v["track_survival"][sl][j]),
                    ("source", src[j]),
                    ("rows", v["rows"][sl][j]),
                    ("spread", v["e_std"][sl][j]),
                ]:
                    put(
                        "competitor" + str(k) + "_" + c, np.where(valid, values, np.nan)
                    )
            for name, mat, t in [
                ("dup", dup, 0.6),
                ("mutual", mutual, 0.5),
                ("s", s, 0.5),
            ]:
                put("active_" + name + "_mass", mat[:, active].sum(1))
                put("active_" + name + "_count", (mat[:, active] >= t).sum(1))
            # Is another source a witness for i, after accounting for that witness's strongest
            # alternative already in the set? An active i must not explain its own witnesses.
            alternative = np.where(
                idx[None, :] == row[:, None], low[None, :], high[None, :]
            )
            strength = mutual * (0.35 + 0.65 * dup)
            exclusive = (strength - alternative) * q[None, :]
            vote_vals = []
            alt_vals = []
            for j in range(8):
                cols = np.flatnonzero(src == j)
                support = (
                    (strength[:, cols] * q[None, cols]).max(1)
                    if len(cols)
                    else np.zeros(n)
                )
                exc = exclusive[:, cols].max(1) if len(cols) else np.zeros(n)
                put("source_support_" + str(j), support)
                put("source_exclusive_" + str(j), exc)
                vote_vals.append(support)
                alt_vals.append(exc)
            a, b = np.stack(vote_vals), np.stack(alt_vals)
            put("source_votes", (a > 0.60).sum(0))
            put("distinct_source_votes", (b > 0.30).sum(0))
            put("distinct_identity", b[4:].sum(0))
            put("distinct_linker", b[:4].sum(0))
            put(
                "free_mass",
                (np.maximum(exclusive, 0) * (src[:, None] != src[None, :])).sum(1),
            )
            if result is None:
                names = list(f)
                result = np.full((len(self.keys), len(names)), np.nan, np.float32)
            result[sl] = np.column_stack(list(f.values()))
        return result, names

    def labels(self, selected, windows):
        """Predict gain in assignment weight minus half the current score, for either row status."""
        target = np.full(len(self.keys), np.nan, np.float32)
        weights = np.zeros(len(self.keys), np.float32)
        count = pd.Series([k[0] for k in windows]).value_counts()
        wtarget = np.full((len(self.windows), 2), np.nan, np.float32)
        for w, (wid, ya) in enumerate(self.windows.itertuples(index=False, name=None)):
            data = windows.get((wid, ya))
            if data is None:
                continue
            lo, hi = self.starts[w : w + 2]
            cids = self.curves[lo:hi]
            orig = self.kept[lo:hi]
            now = selected[lo:hi]
            ng = data["ng"]
            fids, rids = np.asarray(data["fixed_ids"]), np.asarray(data["raw_ids"])
            fi, ri = np.searchsorted(cids, fids), np.searchsorted(cids, rids)
            fv = (fi < len(cids)) & (cids[np.minimum(fi, len(cids) - 1)] == fids)
            rv = (ri < len(cids)) & (cids[np.minimum(ri, len(cids) - 1)] == rids)
            # Scorer starts with every fixed row, including a boundary carry-over with no piece row.
            fixed, raw = data["fixed"], data["raw"]
            active_fixed = np.ones(len(fi), bool)
            active_fixed[fv] = ~(orig[fi[fv]] & ~now[fi[fv]])
            active_raw = np.zeros(len(ri), bool)
            active_raw[rv] = ~orig[ri[rv]] & now[ri[rv]]
            F = np.vstack((fixed[active_fixed], raw[active_raw]))
            active_keys = np.r_[np.where(fv, fi, -1)[active_fixed], ri[active_raw]]
            den = ng + len(F)
            total = match(F)
            halfscore = total / den
            wtarget[w] = (ng, 2 * halfscore)
            prices = np.array(
                [total - match(np.delete(F, j, axis=1)) for j in range(ng)]
            )
            weight = 1 / count[wid]
            for ids, vis, rows, applicable in [
                (fi, fv, fixed, orig),
                (ri, rv, raw, ~orig),
            ]:
                ix = np.flatnonzero(vis)
                ix = ix[applicable[ids[ix]] & ~now[ids[ix]]]
                rr = lo + ids[ix]
                if len(rr):
                    target[rr] = np.maximum(0, (rows[ix] - prices).max(1)) - halfscore
                    weights[rr] = weight / (den + 1)
            for j, ix in enumerate(active_keys):
                if ix >= 0 and now[ix]:
                    target[lo + ix] = total - match(np.delete(F, j, axis=0)) - halfscore
                    weights[lo + ix] = weight / max(den - 1, 1)
        return target, weights, wtarget


def match(f):
    i, j = linear_sum_assignment(f, maximize=True)
    return float(f[i, j].sum())


def well_folds(pool, seed):
    fold = np.full(len(pool.keys), -1, np.int8)
    for k, (tr, va) in enumerate(
        GroupKFold(5, shuffle=True, random_state=seed).split(
            pool.groups, groups=pool.groups
        )
    ):
        if np.intersect1d(np.unique(pool.groups[tr]), np.unique(pool.groups[va])).size:
            raise AssertionError("well appears on both sides of fold")
        fold[va] = k
    return fold


def base_cache(pool, windows, cache):
    cache.mkdir(parents=True, exist_ok=True)
    log("static features")
    static, sc = pool.static_features()
    np.save(cache / "static.npy", static)
    (cache / "static_cols.txt").write_text("\n".join(sc), encoding="utf-8")
    del static
    log("graph features")
    graph, gc_ = pool.graph_features(pool.kept)
    np.save(cache / "graph.npy", graph)
    (cache / "graph_cols.txt").write_text("\n".join(gc_), encoding="utf-8")
    del graph
    log("training labels")
    y, wt, wy = pool.labels(pool.kept, windows)
    np.savez(cache / "labels.npz", y=y, wt=wt, wy=wy)
    log("features and targets ready")


def read_windows(root):
    with (Path(root) / "windows.pkl").open("rb") as f:
        return pickle.load(f)


def source_prices(pool, selected, outer=None):
    """Marginal assignment weight against each decoder's set of candidate curves."""
    result = np.full((len(pool.keys), 32), np.nan, np.float32)
    for w in range(len(pool.windows)):
        if outer is not None and not outer[w]:
            continue
        lo, hi = pool.starts[w : w + 2]
        sl = slice(lo, hi)
        s, dup, _, _, _ = pool.matrices(w)
        overlap = 2 * s * s.T / np.maximum(s + s.T, 1e-9)
        geom = np.where(overlap > 0.20, 0.82 * overlap + 0.18 * dup, 0.0)
        np.fill_diagonal(geom, 1.0)
        q = np.clip(pool.values["qh"][sl], 0, 1)
        active = np.flatnonzero(selected[sl])
        src = pool.values["src"][sl]
        for source in range(8):
            anchors = np.flatnonzero((src == source) & (pool.values["n"][sl] >= 50))
            target = result[sl, source * 4 : source * 4 + 4]
            if not len(anchors):
                target[:] = np.nan
                continue
            F = geom[:, anchors] * q[None, anchors]
            A = F[active]
            base = match(A)
            fixed_prices = np.array(
                [base - match(np.delete(A, j, axis=1)) for j in range(len(anchors))]
            )
            gain = np.maximum(0, (F - fixed_prices).max(1))
            for k, row in enumerate(active):
                gain[row] = base - match(np.delete(A, k, axis=0))
            target[:, 0] = gain
            target[:, 1] = F.max(1)
            target[:, 2] = len(anchors) - len(active)
            target[:, 3] = q[anchors].sum() - base
    return result


def history_features(pool):
    """Do these particular trajectories stay together, or do they diverge at other depths?"""
    result = None
    groups = pool.groups[pool.starts[:-1]]
    well_bounds = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1, len(groups)]
    for begin, end in zip(well_bounds[:-1], well_bounds[1:]):
        lo, hi = pool.starts[[begin, end]]
        _, curve = np.unique(pool.curves[lo:hi], return_inverse=True)
        ncur = int(curve.max()) + 1
        shared = np.zeros((ncur, ncur), np.float32)
        aligned = np.zeros_like(shared)
        separate = np.zeros_like(shared)
        coexist = np.zeros_like(shared)
        windows = []
        for w in range(begin, end):
            l, h = pool.starts[w : w + 2]
            c = curve[l - lo : h - lo]
            at = np.ix_(c, c)
            s, dup, mut, _, _ = pool.matrices(w)
            x = pool.values["x_rel"][l:h]
            length = np.clip(pool.values["rows"][l:h] / 1600, 0, 1)
            weight = np.minimum(length[:, None], length[None, :])
            near = mut * (0.40 + 0.60 * dup)
            apart = (np.abs(x[:, None] - x[None, :]) > 0.025) & (mut < 0.25)
            shared[at] += weight
            aligned[at] += near * weight
            separate[at] += apart * weight
            coexist[at] += 1
            windows.append((c, near, mut, weight, apart))
        for w, (c, near, mut, weight, apart) in enumerate(windows, begin):
            l, h = pool.starts[w : w + 2]
            sl = slice(l, h)
            at = np.ix_(c, c)
            count = np.maximum(0, shared[at] - weight)
            history = (aligned[at] - near * weight + 0.8 * near) / (count + 0.8)
            separation = np.maximum(0, separate[at] - apart * weight) / (count + 0.8)
            confidence = count / (count + 2)
            present = coexist[at] - 1
            yr = pool.values["curve_windows"][sl]
            src = pool.values["src"][sl]
            q = np.clip(pool.values["qh"][sl], 0, 1)
            a = np.flatnonzero(pool.kept[sl])
            row = np.arange(len(c))
            f = []

            def attr(order, mats):
                for k in range(2):
                    j = a[order[:, k]] if len(a) > k else row
                    valid = (near[row, j] > 0) if len(a) > k else np.zeros(len(c), bool)
                    f.extend([np.where(valid, m[row, j], np.nan) for m in mats])

            order = np.argsort(-near[:, a], axis=1, kind="stable")
            attr(order, [history, separation, count, present])
            f.append((near[:, a] * separation[:, a]).sum(1))
            f.append((near[:, a] * history[:, a]).sum(1))
            f.append((mut[:, a] * (1 - separation[:, a]) * confidence[:, a]).sum(1))
            trace = (
                history
                * confidence
                * np.minimum(1.0, (1 + present) / np.maximum(yr[:, None], 1))
            )
            np.fill_diagonal(trace, 0)
            for source in range(8):
                choices = np.flatnonzero(src == source)
                if not len(choices):
                    f.extend([np.full(len(c), np.nan)] * 3)
                    continue
                # Look up the strongest persistent witness, including a temporarily separated witness.
                choice = choices[np.argmax(trace[:, choices], axis=1)]
                f.extend(
                    [
                        trace[row, choice],
                        near[row, choice],
                        (
                            (near[:, choices] * (1 - separation[:, choices]))
                            * q[None, choices]
                        ).max(1),
                    ]
                )
            if result is None:
                result = np.empty((len(pool.keys), len(f)), np.float32)
            result[sl] = np.column_stack(f)
    return result


def augment(pool, seed, direction):
    """Random plausible set changes drawn using only piece and pair observations."""
    rng = np.random.default_rng(seed)
    selected = pool.kept.copy()
    for w in range(len(pool.windows)):
        lo, hi = pool.starts[w : w + 2]
        sl = slice(lo, hi)
        on = np.flatnonzero(pool.kept[sl])
        off = np.flatnonzero(~pool.kept[sl] & (pool.values["n"][sl] >= 50))
        _, dup, mutual, _, _ = pool.matrices(w)
        q = np.clip(pool.values["qh"][sl], 0, 1)
        if len(on):
            importance = (
                1.12
                - q[on]
                + (dup[np.ix_(on, on)] * mutual[np.ix_(on, on)]).sum(1) * 0.45
            )
            ndrop = min(
                len(on),
                int(
                    rng.choice(
                        [0, 1, 2],
                        p=(
                            [0.10, 0.65, 0.25] if direction == 0 else [0.68, 0.28, 0.04]
                        ),
                    )
                ),
            )
            drop = rng.choice(on, ndrop, replace=False, p=importance / importance.sum())
            selected[lo + drop] = False
        on = np.flatnonzero(selected[sl])
        nadd = min(
            len(off),
            int(
                rng.choice(
                    [0, 1, 2, 3],
                    p=(
                        [0.43, 0.46, 0.10, 0.01]
                        if direction == 0
                        else [0.06, 0.48, 0.34, 0.12]
                    ),
                )
            ),
        )
        for _ in range(nadd):
            competition = (
                (dup[np.ix_(off, on)] * mutual[np.ix_(off, on)]).max(1)
                if len(on)
                else 0.0
            )
            value = (0.03 + q[off] * (1 - 0.83 * competition)) ** 3
            j = rng.choice(len(off), p=value / value.sum())
            chosen = off[j]
            selected[lo + chosen] = True
            on = np.r_[on, chosen]
            off = np.delete(off, j)
    return selected


def aug_cache(pool, cache, windows, kind):
    log("perturbation", kind)
    chosen = augment(pool, 8791 + kind, kind)
    tag = "alt" + str(kind)
    np.save(cache / (tag + "_state.npy"), chosen)
    graph, _ = pool.graph_features(chosen)
    np.save(cache / (tag + "_graph.npy"), graph)
    del graph
    np.save(cache / (tag + "_price.npy"), source_prices(pool, chosen))
    y, wt, _ = pool.labels(chosen, windows)
    np.savez(cache / (tag + "_labels.npz"), y=y, wt=wt)


def train_model(x, y, weight, seed, rounds=240):
    train = lgb.Dataset(
        x,
        label=y,
        weight=weight / weight.mean(),
        params={"max_bin": 95, "feature_pre_filter": False},
    )
    params = dict(
        objective="regression",
        learning_rate=0.05,
        num_leaves=31,
        min_data_in_leaf=65,
        lambda_l2=3.0,
        max_bin=95,
        verbosity=-1,
        num_threads=6,
        seed=seed,
        deterministic=True,
        force_col_wise=True,
        feature_fraction=0.86,
        histogram_pool_size=85,
    )
    return lgb.train(params, train, num_boost_round=rounds)


class FeatureBlocks:
    def __init__(self, cache, states):
        self.static = [
            np.load(cache / (name + ".npy"), mmap_mode="r")
            for name in ("static", "history")
        ]
        self.graphs = []
        for name in states:
            self.graphs.append(
                [
                    np.load(cache / (name + s + ".npy"), mmap_mode="r")
                    for s in ("graph", "price")
                ]
            )
        self.width = sum(m.shape[1] for m in self.static + self.graphs[0])

    def rows(self, groups):
        """Build one contiguous training matrix without duplicating all augmented states in RAM."""
        result = np.empty((sum(len(idx) for _, idx in groups), self.width), np.float32)
        row = 0
        for state, idx in groups:
            col = 0
            for m in self.static + self.graphs[state]:
                nc = m.shape[1]
                result[row : row + len(idx), col : col + nc] = m[idx]
                col += nc
            row += len(idx)
        return result


def train_aug(pool, cache, seed, modeldir, full=False, only_kept=False):
    tags = ["", "alt0_", "alt1_"]
    feature = FeatureBlocks(cache, tags)
    fold = np.full(len(pool.kept), -1, np.int8) if full else well_folds(pool, seed)
    ys = []
    weights = []
    states = [pool.kept] + [np.load(cache / (t + "state.npy")) for t in tags[1:]]
    for tag in tags:
        obj = np.load(cache / (tag + "labels.npz"))
        ys.append(obj["y"])
        weights.append(obj["wt"])
    rng = np.random.default_rng(seed + 154)
    # Random augmentation examples only need to teach how a change in context changes value.
    # The original states retain the largest weight.
    sample = [np.ones(len(fold), bool)] + [
        (rng.random(len(fold)) < 0.43) | pool.kept for _ in tags[1:]
    ]
    for k in range(1 if full else 5):
        for on in [True] if only_kept else [False, True]:
            ix = [
                np.flatnonzero(
                    (fold != k)
                    & (state == on)
                    & (pool.kept == on)
                    & np.isfinite(y)
                    & keep
                )
                for state, y, keep in zip(states, ys, sample)
            ]
            X = feature.rows(list(enumerate(ix)))
            y = np.concatenate([v[i] for v, i in zip(ys, ix)])
            # One base loss plus half its mass spread over each alternate context.
            weight = np.concatenate(
                [
                    wt[i] * (1.0 if j == 0 else (0.44 if on else 0.70))
                    for j, (wt, i) in enumerate(zip(weights, ix))
                ]
            )
            model = train_model(X, y, weight, seed, rounds=260)
            model.save_model(str(modeldir / f"aug_{k}_{int(on)}.txt"))
            del X, model
            gc.collect()
        log("augmented fold", k)


def parent_scores(pool, cache, seed, full=False):
    cols = [c for c in RAW if c != "kept"]
    features = np.column_stack([pool.values[c] for c in cols])
    labels = np.load(cache / "labels.npz")
    wtarget = labels["wy"]
    y = labels["y"] + 0.5 * wtarget[pool.wi, 1]
    visible = np.isfinite(wtarget[:, 0])
    win_groups = pool.groups[pool.starts[:-1]]
    counts = np.bincount(win_groups[visible], minlength=len(pool.ids))
    weight = 1 / np.maximum(counts[pool.groups], 1)
    fold = np.full(len(y), -1, np.int8) if full else well_folds(pool, seed)
    pred = np.full(len(y), np.nan, np.float32)
    for k in range(1 if full else 5):
        for on in (False, True):
            tr = np.flatnonzero((fold != k) & np.isfinite(y) & (pool.kept == on))
            va = np.flatnonzero((fold == k) & (pool.kept == on))
            model = HistGradientBoostingRegressor(
                max_iter=400,
                max_leaf_nodes=31,
                learning_rate=0.05,
                min_samples_leaf=40,
                random_state=13 if on else 11,
                early_stopping=False,
            )
            model.fit(features[tr], y[tr], sample_weight=weight[tr] / weight[tr].mean())
            if full:
                with (cache / ("parent_full_" + str(int(on)) + ".pkl")).open(
                    "wb"
                ) as fp:
                    pickle.dump(model, fp, protocol=5)
            else:
                pred[va] = model.predict(features[va])
        log("parent fold", k)
    if not full:
        np.save(cache / ("parent_" + str(seed) + ".npy"), pred)
        return pred


def parent_apply(pool, cache):
    scores = np.empty(len(pool.kept), np.float32)
    cols = [c for c in RAW if c != "kept"]
    for on in (False, True):
        mask = pool.kept == on
        if mask.any():
            with (cache / ("parent_full_" + str(int(on)) + ".pkl")).open("rb") as fp:
                model = pickle.load(fp)
            X = np.column_stack([pool.values[c][mask] for c in cols])
            scores[mask] = model.predict(X)
    return scores


def inference_features(pool, dest):
    static, _ = pool.static_features()
    np.save(dest / "static.npy", static)
    del static
    np.save(dest / "history.npy", history_features(pool))
    graph, _ = pool.graph_features(pool.kept)
    np.save(dest / "graph.npy", graph)
    del graph
    prices = source_prices(pool, pool.kept)
    np.save(dest / "price.npy", prices)


def test_batches(root):
    """Keep long wells intact and read only the pair row groups for the current batch."""
    ids = (
        pq.read_table(root / "pieces.parquet", columns=["id"], use_threads=False)
        .column(0)
        .to_pandas()
    )
    piece_count = ids.value_counts().to_dict()
    pf = pq.ParquetFile(root / "pairs.parquet")
    groups = {}
    edge_count = {}
    for k in range(pf.num_row_groups):
        for b in pf.iter_batches(
            row_groups=[k], columns=["id"], batch_size=131072, use_threads=False
        ):
            counts = b.column(0).to_pandas().value_counts(sort=False)
            for wid, count in counts.items():
                groups.setdefault(wid, set()).add(k)
                edge_count[wid] = edge_count.get(wid, 0) + int(count)
    order = list(dict.fromkeys([*groups, *piece_count]))
    wells = []
    edges = pieces = 0
    for wid in order:
        if wid not in piece_count:
            continue
        p, e = piece_count[wid], edge_count.get(wid, 0)
        if wells and (pieces + p > 75000 or edges + e > 1500000):
            yield wells, sorted(set().union(*(groups.get(x, set()) for x in wells)))
            wells = []
            edges = pieces = 0
        wells.append(wid)
        pieces += p
        edges += e
    if wells:
        yield wells, sorted(set().union(*(groups.get(x, set()) for x in wells)))


def fit_extract(root, cache, seeds, full):
    pool = Pool(root)
    labels = read_windows(root)
    base_cache(pool, labels, cache)
    np.save(cache / "price.npy", source_prices(pool, pool.kept))
    np.save(cache / "history.npy", history_features(pool))
    for kind in (0, 1):
        aug_cache(pool, cache, labels, kind)
    del labels
    parent_scores(pool, cache, seeds[0], full=full)
    # Edges are unnecessary while fitting, and consume RAM on larger extracts.
    del pool.ij, pool.edges, pool.values, pool.regional
    gc.collect()
    for seed in seeds:
        d = cache / ("models_" + str(seed))
        d.mkdir()
        train_aug(pool, cache, seed, d, full=full)


def model_bank(pool, cache, seeds, full):
    bank = []
    folds = []
    for seed in seeds:
        d = cache / ("models_" + str(seed))
        valid_folds = range(1 if full else 5)
        bank.append(
            {
                (k, on): lgb.Booster(model_file=str(d / f"aug_{k}_{int(on)}.txt"))
                for k in valid_folds
                for on in (False, True)
            }
        )
        folds.append(
            np.zeros(len(pool.kept), np.int8) if full else well_folds(pool, seed)
        )
    return bank, folds


def iterative_selection(pool, features, bank, folds, parent):
    """Recompute observable set features after the single best remaining edit in each window."""
    selected = pool.kept.copy()
    available = np.ones(len(selected), bool)
    live = np.ones(len(pool.windows), bool)
    offset = None
    for step in range(7):
        if not live.any():
            break
        if step:
            graph, _ = pool.graph_features(selected, outer=live)
            prices = source_prices(pool, selected, outer=live)
            features.graphs[0] = [graph, prices]
        eligible = live[pool.wi] & available
        predicted = np.zeros(len(selected), np.float32)
        squared = np.zeros_like(predicted)
        for models, fold in zip(bank, folds):
            for (k, on), model in models.items():
                rows = np.flatnonzero((fold == k) & eligible & (pool.kept == on))
                if len(rows):
                    values = model.predict(
                        features.rows([(0, rows)]), num_threads=6
                    ).astype(np.float32)
                    predicted[rows] += values
                    squared[rows] += values * values
        predicted /= len(bank)
        uncertainty = np.sqrt(
            np.maximum(0, squared / len(bank) - predicted * predicted)
        )
        if offset is None:
            # At the initial set each of the two augmented fits and the original-set fit
            # receives one third of the weight. Only the augmented fits predict subsequent changes.
            offset = (parent - 0.4 - predicted) / 3.0
        predicted += offset
        future = np.zeros_like(live)
        for w in np.flatnonzero(live):
            lo, hi = pool.starts[w : w + 2]
            sl = slice(lo, hi)
            sign = np.where(pool.kept[sl], -1.0, 1.0)
            utility = predicted[sl] * sign
            utility -= 0.75 * uncertainty[sl]
            utility[~available[sl]] = -np.inf
            j = int(np.argmax(utility))
            if utility[j] > 0.008:
                selected[lo + j] = ~selected[lo + j]
                available[lo + j] = False
                future[w] = True
        live = future
        log("iteration", step + 1, "windows edited", int(live.sum()))
    return selected


def selected_edits(pool, cache, features, full, seeds):
    bank, folds = model_bank(pool, cache, seeds, full)
    parent = (
        parent_apply(pool, cache)
        if full
        else np.load(cache / ("parent_" + str(seeds[0]) + ".npy"))
    )
    choice = iterative_selection(
        pool, FeatureBlocks(features, [""]), bank, folds, parent
    )
    frames = []
    for mask in (choice & ~pool.kept, ~choice & pool.kept):
        df = pool.keys.loc[mask, KEY].copy()
        df["id"] = df.id.astype(str)
        frames.append(df)
    return frames


def port_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--apply", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs=2,
        default=[73, 271],
        metavar=("FIRST", "SECOND"),
        help="two grouped-fold and model seeds; the independent repeat used 191 389",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = [[], []]
    with TemporaryDirectory(prefix="fit-", dir=args.out) as scratch:
        cache = Path(scratch)
        fit_extract(args.train, cache, args.seeds, args.apply is not None)
        if args.apply is None:
            pool = Pool(args.train)
            result = selected_edits(pool, cache, cache, False, args.seeds)
            del pool
            for container, df in zip(results, result):
                container.append(df)
        else:
            for wells, groups in test_batches(args.apply):
                with TemporaryDirectory(prefix="apply-", dir=cache) as shard:
                    dest = Path(shard)
                    pool = Pool(args.apply, wells, groups)
                    inference_features(pool, dest)
                    result = selected_edits(pool, cache, dest, True, args.seeds)
                    for container, df in zip(results, result):
                        container.append(df)
                    del pool
                    gc.collect()
        gc.collect()
    for name, items in zip(["add", "withdraw"], results):
        table = (
            pd.concat(items, ignore_index=True)
            if items
            else pd.DataFrame(
                {
                    "id": pd.Series(dtype="str"),
                    "ya": pd.Series(dtype="int64"),
                    "curve": pd.Series(dtype="int64"),
                }
            )
        )
        table = table.sort_values(KEY).reset_index(drop=True)
        if table.duplicated(KEY).any():
            raise ValueError("duplicate output edit")
        table.to_parquet(args.out / (name + ".parquet"), index=False)
        log(name, len(table))


if __name__ == "__main__":
    port_main()
