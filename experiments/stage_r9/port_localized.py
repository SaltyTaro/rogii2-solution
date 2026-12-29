"""Round 9 curve edits. Train OOF with --train EXTRACT --out DIR.
Use --seed 191 for the repeat, or --apply EXTRACT for full-fit inference.
"""
import os
import sys

sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "ARROW_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["OMP_NUM_THREADS"] = "4"

import argparse
import csv
from collections import defaultdict
from contextlib import ExitStack
import gc
import hashlib
import io
import itertools
import json
from pathlib import Path
import pickle
import re
import shutil
import tempfile
import zipfile

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import GroupKFold

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

WIDTH = 1600
STEP = 8
NB = WIDTH // STEP
GRID = (np.arange(NB, dtype=np.float32) + .5) * STEP
KEY = ["id", "ya", "src", "c"]
EDIT = KEY + ["add_src", "add_c", "base_c", "priority"]
MODES = ["1", "P", "RGB", "RGBA"]
ARC, TRAVEL, VERTICES, PARTS, TOP, BOTTOM, FIRST, LAST, LONG, SEAM = range(10)
CURVE_BREAK = re.compile(r"(?<=\])\s*,\s*(?=\[\s*(?:\[|null|\]))")
GAP = re.compile(r"(?:\s*,?\s*null\s*,?\s*)+")
TRANSLATE = str.maketrans({"[": " ", "]": " ", ",": " "})


def sources(root):
    table = pd.read_csv(root / "sources.csv").sort_values("src")
    indices = table.src.to_numpy(dtype=int)
    base = int(indices[-1])
    if not np.array_equal(indices, np.arange(len(indices))):
        raise ValueError("source indices must be consecutive")
    candidates = table.loc[table.src < base]
    # the candidate pool source is named by R9_POOL (default v4-pool11, as in the search)
    pool, = candidates.loc[candidates.name == os.environ.get("R9_POOL", "v4-pool11"), "src"].tolist()
    return base, int(pool)


def token(wid):
    return hashlib.sha256(str(wid).encode()).hexdigest()


def aligned_records(root, needed, scratch, count):
    """Read one record per archive. Spool unmatched records if archive orders differ."""
    csv.field_size_limit(2**31 - 1)
    seen = [set() for _ in range(count)]
    pending = defaultdict(dict)
    with ExitStack() as stack:
        readers = []
        for source in range(count):
            z = stack.enter_context(zipfile.ZipFile(root / f"src{source}.csv.zip"))
            name, = [s for s in z.namelist() if s.lower().endswith(".csv")]
            f = stack.enter_context(io.TextIOWrapper(z.open(name), encoding="utf-8-sig", newline=""))
            readers.append(csv.DictReader(f))
        for group in itertools.zip_longest(*readers):
            for j, rec in enumerate(group):
                if rec is not None:
                    wid = rec["id"]
                    if wid in seen[j]:
                        raise ValueError(f"duplicate well {wid} in source {j}")
                    seen[j].add(wid)
            if all(r is not None for r in group) and len({r["id"] for r in group}) == 1:
                wid = group[0]["id"]
                if wid in needed:
                    yield wid, [r["curves"] for r in group]
                continue
            for j, rec in enumerate(group):
                if rec is None or rec["id"] not in needed:
                    continue
                wid = rec["id"]
                matches = pending[wid]
                if len(matches) == count - 1:
                    raw = [rec["curves"] if i == j else matches[i].read_text(encoding="utf-8")
                           for i in range(count)]
                    for path in matches.values():
                        path.unlink()
                    del pending[wid]
                    yield wid, raw
                else:
                    path = scratch / f"archive-{token(wid)}-{j}.txt"
                    path.write_text(rec["curves"], encoding="utf-8")
                    matches[j] = path
    if pending or any(needed - ids for ids in seen):
        raise ValueError("missing requested well in a source archive")


def curve_runs(raw):
    """The CSV field is a JSON array of curves, each an array of [x,y] or null.
    Parse coordinate runs directly to NumPy. Avoid a Python object per vertex.
    """
    body = raw.strip()[1:-1].strip()
    if not body:
        return
    for curve in CURVE_BREAK.split(body):
        parts = []
        for run in GAP.split(curve):
            plain = run.translate(TRANSLATE).strip()
            if plain:
                xy = np.fromstring(plain, sep=" ", dtype=np.float64).reshape(-1, 2)
                if len(xy) > 1:
                    parts.append(xy)
        yield parts


def clip_run(blocks, xy):
    x, y = xy.T
    dy = np.diff(y)
    if (dy < 0).any():
        turns = np.r_[0, np.flatnonzero(np.diff(np.sign(dy)) != 0) + 1, len(y) - 1]
        for a, b in zip(turns[:-1], turns[1:]):
            part = xy[a:b + 1]
            clip_run(blocks, part[::-1] if y[b] < y[a] else part)
        return
    dx = np.diff(x)
    length = np.r_[0., np.cumsum(np.hypot(dx, dy))]
    lateral = np.r_[0., np.cumsum(np.abs(dx))]
    start = max(0, int(np.ceil(y[0] / WIDTH)) - 1)
    stop = int(np.floor(y[-1] / WIDTH))
    for block in range(start, stop + 1):
        ya = block * WIDTH
        top, bottom = max(y[0], ya), min(y[-1], ya + WIDTH)
        if bottom < top:
            continue
        left, right = y.searchsorted(top, "left"), y.searchsorted(bottom, "right")
        # Include the fraction of each segment crossing a band edge.
        def edge(row, position, first):
            ix = position if first else position - 1
            if 0 <= ix < len(y) and y[ix] == row:
                return x[ix], length[ix], lateral[ix]
            a, b = position - 1, position
            t = (row - y[a]) / (y[b] - y[a])
            return (x[a] + t * dx[a], length[a] + t * (length[b] - length[a]),
                    lateral[a] + t * abs(dx[a]))
        x0, l0, h0 = edge(top, left, True)
        x1, l1, h1 = edge(bottom, right, False)
        if l1 <= l0:
            continue
        if block not in blocks:
            attr = np.zeros(10, np.float32)
            attr[TOP], attr[BOTTOM] = WIDTH + 1, -1
            blocks[block] = (np.full(NB, np.nan, np.float32), attr)
        trace, attr = blocks[block]
        a, b = GRID.searchsorted(top - ya), GRID.searchsorted(bottom - ya, "right")
        if a < b:
            trace[a:b] = np.interp(GRID[a:b] + ya, y, x)
        attr[ARC] += l1 - l0
        attr[TRAVEL] += h1 - h0
        attr[VERTICES] += right - left
        attr[PARTS] += 1
        if top - ya < attr[TOP]:
            attr[TOP], attr[FIRST] = top - ya, x0
        if bottom - ya >= attr[BOTTOM]:
            attr[BOTTOM], attr[LAST] = bottom - ya, x1
        attr[LONG] = max(attr[LONG], y[-1] - y[0])
        if right - left > 1:
            flat = (dy[left:right-1] == 0) & ((y[left:right-1] == ya) | (y[left:right-1] == ya + WIDTH))
            attr[SEAM] += np.abs(dx[left:right-1][flat]).sum()


def geometry(raw):
    records, traces, props, counts = [], [], [], []
    for src, field in enumerate(raw):
        count = 0
        for c, parts in enumerate(curve_runs(field)):
            count += 1
            blocks = {}
            for run in parts:
                clip_run(blocks, run)
            for block, (trace, attr) in blocks.items():
                if attr[ARC] >= 1:
                    records.append((block * WIDTH, src, c))
                    traces.append(trace)
                    props.append(attr)
        counts.append(count)
    return dict(key=np.asarray(records, np.int32).reshape(-1, 3),
                trace=np.asarray(traces, np.float32).reshape(-1, NB),
                prop=np.asarray(props, np.float32).reshape(-1, 10),
                counts=np.asarray(counts, np.int32))




PIECE = ["n", "rows", "horiz", "x_mean", "x_std", "x_first", "x_last", "y_first",
         "y_last", "y_mean", "e_hit", "e_spread", *[f"e{i}" for i in range(8)],
         "p_mean", "q_mean", "p_min", "q_min", "p_low", "q_low", "ink", "r", "g", "b",
         "dup_c", "dup_share", "n_sup"]


def partition(root, folder, base):
    """Global row numbers align the parquet, image profiles and training labels."""
    folder.mkdir(parents=True, exist_ok=True)
    shards = defaultdict(list)
    offset = 0
    cols = KEY + PIECE + [f"sup_{j}" for j in range(base + 1)]
    file = pq.ParquetFile(root / "pieces.parquet")
    for i, batch in enumerate(file.iter_batches(batch_size=16000, columns=cols, use_threads=False)):
        frame = batch.to_pandas()
        frame["row"] = np.arange(offset, offset + len(frame), dtype=np.int64)
        offset += len(frame)
        for wid, part in frame.groupby("id", sort=False):
            path = folder / f"{token(wid)}-{i}.parquet"
            part.to_parquet(path, index=False, compression="zstd")
            shards[wid].append(path)
    profiles = {}
    with zipfile.ZipFile(root / "profiles.npz") as archive:
        for name in ("p4", "p14", "ink", "n"):
            path = folder / (name + ".npy")
            with archive.open(name + ".npy") as src, open(path, "wb") as dest:
                shutil.copyfileobj(src, dest, length=1024 * 1024)
            profiles[name] = np.load(path, mmap_mode="r")
            if profiles[name].shape != (offset, 51):
                raise ValueError("profiles and pieces have different dimensions")
    return shards, profiles


def averages(x, w, axis=1):
    return np.sum(x * w, axis=axis) / np.maximum(1e-6, np.sum(w, axis=axis))


def slope_scale(trace):
    forward = np.diff(trace, axis=1, append=trace[:, -1:])
    backward = np.diff(trace, axis=1, prepend=trace[:, :1])
    rise = np.fmax(np.abs(forward), np.abs(backward)) / STEP
    return np.sqrt(1 + np.minimum(49, np.nan_to_num(rise)**2))


def match_band(trace, prop, src, base):
    """Symmetric curve agreement and the best distinct instance in each source."""
    n = len(src)
    # Grid cells inside the band suffice for typical traces. Horizontal seam
    # remnants get one localized cell and retain their actual length as a feature.
    xy = trace.copy()
    blank = np.flatnonzero(~np.isfinite(xy).any(axis=1))
    cell = np.clip((prop[blank, TOP] / STEP).astype(int), 0, NB-1)
    xy[blank, cell] = .5 * (prop[blank, FIRST] + prop[blank, LAST])
    valid = np.isfinite(xy)
    lower = np.min(np.where(valid, xy, np.inf), axis=1)
    upper = np.max(np.where(valid, xy, -np.inf), axis=1)
    # Repeated curves from the selector and decoders share their comparisons.
    filled = np.where(valid, np.rint(xy * 8), -2147483648.).astype(np.int32)
    _, unique, inv = np.unique(filled, return_index=True, return_inverse=True, axis=0)
    ux = xy[unique]
    scale = slope_scale(ux)
    umask = np.isfinite(ux)
    sizes = umask.sum(axis=1)
    nr = len(ux)
    lo, hi = lower[unique], upper[unique]
    # Loose x bounds are a cheap rejection for curves in different log tracks.
    ii, jj = np.nonzero(np.triu((lo[:, None] < hi + 24) & (hi[:, None] > lo - 24), 1))
    sim = np.eye(nr, dtype=np.float32)
    tight = sim.copy()
    for offset in range(0, len(ii), 160):
        a, b = ii[offset:offset + 160], jj[offset:offset + 160]
        d = np.abs(ux[a] - ux[b]) / (.5 * (scale[a] + scale[b]))
        d = np.nan_to_num(d, nan=1e4)
        den = np.maximum(1, sizes[a] + sizes[b])
        f = 2 * np.sum(1 / (1 + (d / 4)**2), axis=1) / den
        t = 2 * np.sum(1 / (1 + (d / 1.5)**2), axis=1) / den
        sim[a, b] = sim[b, a] = f
        tight[a, b] = tight[b, a] = t
    sm = sim[inv[:, None], inv]
    tm = tight[inv[:, None], inv]
    peers = np.full((n, base + 1), -1, np.int32)
    best = np.zeros_like(peers, dtype=np.float32)
    close = best.copy()
    second = np.full(n, -1, np.int32)
    secondf = np.zeros(n, np.float32)
    pos = np.arange(n)
    for j in range(base + 1):
        use = np.flatnonzero(src == j)
        if not len(use):
            continue
        sub = sm[:, use].copy()
        sub[use, np.arange(len(use))] = -1
        arg = np.argmax(sub, axis=1)
        peer = use[arg]
        peak = sub[pos, arg]
        ok = peak > .012
        peers[ok, j], best[ok, j], close[ok, j] = peer[ok], peak[ok], tm[pos[ok], peer[ok]]
        if j == base and len(use) > 1:
            sub[pos, arg] = -1
            arg = np.argmax(sub, axis=1)
            ok = sub[pos, arg] > .012
            second[ok], secondf[ok] = use[arg[ok]], sub[pos[ok], arg[ok]]
    return peers, best, close, second, secondf


class PhysicalWell:
    def __init__(self, data, base, pool, prepared=None):
        self.base, self.pool = base, pool
        self.counts = data["counts"]
        eligible = data["prop"][:, ARC] >= 46
        self.key = data["key"][eligible]
        self.trace = data["trace"][eligible]
        prop = data["prop"][eligible]
        self.ya, self.src, self.c = self.key.T
        self.size = n = len(prop)
        index = pd.MultiIndex.from_arrays(self.key.T, names=["ya", "src", "c"])
        self.index = index
        self.groups = pd.Series(self.ya).groupby(self.ya, sort=True).indices
        if prepared is not None:
            for name in ("peers", "best", "close", "second", "secondf"):
                setattr(self, name, prepared[name])
            self.props = {k[5:]: prepared[k] for k in prepared.files if k.startswith("prop_")}
            self.quota = dict(prepared["quota"])
            return
        self.peers = np.full((n, base + 1), -1, np.int32)
        self.best = np.zeros((n, base + 1), np.float32)
        self.close = self.best.copy()
        self.second = np.full(n, -1, np.int32)
        self.secondf = np.zeros(n, np.float32)
        for ids in self.groups.values():
            pe, be, cl, se, sf = match_band(self.trace[ids], prop[ids], self.src[ids], base)
            self.peers[ids] = np.where(pe >= 0, ids[np.maximum(0, pe)], -1)
            self.second[ids] = np.where(se >= 0, ids[np.maximum(0, se)], -1)
            self.best[ids], self.close[ids], self.secondf[ids] = be, cl, sf
        self.props = self.physical_props(prop)
        self.quota = self.allocate()

    def physical_props(self, prop):
        ya, src, curve = self.ya, self.src, self.c
        base, pool = self.base, self.pool
        n = len(ya)
        height = (prop[:, BOTTOM] - prop[:, TOP]) / WIDTH
        length = np.maximum(1., prop[:, ARC])
        valid = np.isfinite(self.trace)
        center = averages(np.nan_to_num(self.trace), valid)
        center = np.where(valid.any(axis=1), center, .5 * (prop[:, FIRST] + prop[:, LAST]))
        feat = dict(arc=np.log1p(length / WIDTH), height=height,
                    travel=prop[:, TRAVEL] / length, vertices=prop[:, VERTICES] / length,
                    parts=np.log1p(prop[:, PARTS]), long=np.log1p(prop[:, LONG] / WIDTH),
                    seam=prop[:, SEAM] / length,
                    ordinal=curve / np.maximum(1, self.counts[src]-1))
        for lag in (1, 4):
            step = np.abs(self.trace[:, lag:] - self.trace[:, :-lag])
            bend = np.abs(self.trace[:, 2*lag:] - 2*self.trace[:, lag:-lag] + self.trace[:, :-2*lag])
            feat["motion"+str(lag)] = averages(np.nan_to_num(np.minimum(180, step)), np.isfinite(step))
            feat["bend"+str(lag)] = averages(np.nan_to_num(np.minimum(180, bend)), np.isfinite(bend))
        # Track continuity uses every physical band in the archives.
        if not n:
            return feat
        track = pd.MultiIndex.from_arrays([src, curve]).factorize()[0]
        mass = np.maximum(.02, height)
        total = np.bincount(track, mass)[track]
        feat["track"] = np.log1p(total)
        f = self.best[:, base]
        coverage = np.where(src == base, 1, f)
        for name, vec in (("base", coverage), ("pipeline", self.best[:, 0]), ("decoder", self.best[:, 4])):
            num = np.bincount(track, mass * vec)[track] - mass * vec
            feat["outside_"+name] = np.where(total-mass > .01, num / np.maximum(.01, total-mass), np.nan)
        # Strength of a temporary omission in a trace that returns to the base.
        for sign, word in ((-1, "up"), (1, "down")):
            den, num = np.zeros(n), np.zeros(n)
            for step, weight in ((1, 1.), (2, .6), (3, .35)):
                ix = self.index.get_indexer(pd.MultiIndex.from_arrays([ya + sign*step*WIDTH, src, curve]))
                q = np.maximum(0, ix)
                w = weight * (ix >= 0) * mass[q]
                den += w
                num += w * coverage[q]
            feat[word+"_base"] = np.where(den > 0, num / np.maximum(.01, den), np.nan)
            near = np.full(n, np.nan, np.float32)
            for y, ids in self.groups.items():
                around = self.groups.get(y + sign*WIDTH)
                if around is None:
                    continue
                b = around[src[around] == base]
                if not len(b):
                    continue
                end, start = (FIRST, LAST) if sign == -1 else (LAST, FIRST)
                left = prop[ids, TOP] if sign == -1 else WIDTH-prop[ids, BOTTOM]
                right = WIDTH-prop[b, BOTTOM] if sign == -1 else prop[b, TOP]
                near[ids] = np.min(np.abs(prop[ids, end, None] - prop[b, start]) +
                                   .14*(left[:, None] + right), axis=1)
            feat[word+"_seam"] = near
        residual, lane = np.zeros(n), np.zeros(n)
        counts = {}
        for y, ids in self.groups.items():
            b = ids[src[ids] == base]
            counts[y] = np.minimum(1., height[b] / .85).sum()
        for y, ids in self.groups.items():
            b = ids[src[ids] == base]
            def in_lane(which):
                return np.exp(-np.minimum(20, np.abs(center[ids, None]-center[which])/45)) @ height[which]
            near, mass_near, lane_near = 0., 0., np.zeros(len(ids))
            for d in (-2, -1, 1, 2):
                other = self.groups.get(y+d*WIDTH)
                if other is not None:
                    weight = 1 / abs(d)
                    mass_near += weight
                    near += weight * counts[y+d*WIDTH]
                    lane_near += weight * in_lane(other[src[other] == base])
            residual[ids] = ((counts[y] - near/mass_near)/max(1, near/mass_near)
                             if mass_near else np.nan)
            lane[ids] = in_lane(b)-lane_near/mass_near if mass_near else np.nan
        feat["count_residual"], feat["lane_residual"] = residual, lane
        return {k: np.asarray(v, dtype=np.float32) for k, v in feat.items()}

    def allocate(self, limit=3):
        """Allocate slots using full-well geometry before intersecting with extract keys."""
        room = max(0, 300-int(self.counts[self.base]))
        if os.environ.get("ROGII_NOROOM") == "1":   # the 300-curve cap is a per-WINDOW cap (slotpack.py)
            room = len(self.groups)*limit
        if not room:
            return {}
        if room >= len(self.groups)*limit:
            return {y: limit for y in self.groups}
        slots = []
        chain = np.array([j for j in range(self.base) if j != self.pool])
        for y, ix in self.groups.items():
            can = ix[self.src[ix] < self.base]
            if not len(can):
                continue
            b = self.peers[can, self.base]
            qb = np.maximum(0, b)
            agree = self.close[can[:, None], chain]
            ref = self.close[qb[:, None], chain]
            usable = chain != self.src[can, None]
            advantage = averages(np.clip(agree-ref, -.25, 1), usable)
            f = self.best[can, self.base]
            swap = np.where(b >= 0, np.maximum(0, advantage) +
                            .026*np.sqrt(np.maximum(0, 1-self.close[can, self.base]))*np.sqrt(f), 0)
            bridge = np.fmax(self.props["up_base"][can], self.props["down_base"][can])
            add = np.maximum(0, averages(agree, usable)-.34) * (1-f) * (.18+.82*np.nan_to_num(bridge))
            strength = np.maximum(swap, add)
            anchor = np.where(f > .33, b, -2 - self.c[can])
            group = pd.Series(strength, index=anchor).groupby(level=0).max().nlargest(limit)
            active = np.sum(self.src[ix] == self.base)
            for rank, value in enumerate(group):
                slots.append(((value+.003) / (np.sqrt(max(1, active))*(1+.6*rank)), int(y), rank))
        out = defaultdict(int)
        for _, y, _ in sorted(slots, key=lambda p: (-p[0], p[1], p[2]))[:room]:
            out[y] += 1
        return dict(out)


def gather(array, rows, fill=np.nan):
    shape = (len(rows),) + array.shape[1:]
    out = np.full(shape, fill, dtype=np.result_type(array.dtype, type(fill)) if fill == -1 else np.float32)
    ok = rows >= 0
    out[ok] = array[rows[ok]]
    return out


def proximity(x, y):
    """Closeness to the two incident witness segments at an eight-row sample."""
    dx = x-y
    dist = dx*dx
    step = np.diff(y, axis=1)
    norm = STEP**2 + step*step
    for sl, delta in ((slice(None, -1), step), (slice(1, None), -step)):
        offset = dx[:, sl]
        alpha = np.clip(offset*delta/norm, 0, 1)
        dist[:, sl] = np.fmin(dist[:, sl], (offset-alpha*delta)**2 + (alpha*STEP)**2)
    return np.nan_to_num(1/(1+dist/9), nan=0.)


def node_features(p, mode, geo, profiles):
    base, pool = geo.base, geo.pool
    n = len(p)
    src = p.src.to_numpy(dtype=int)
    row = np.arange(n)
    g = geo.index.get_indexer(pd.MultiIndex.from_frame(p[["ya", "src", "c"]]))
    trace = gather(geo.trace, g)
    peers = gather(geo.peers, g, -1)
    best = gather(geo.best, g, 0.)
    tight = gather(geo.close, g, 0.)
    best[row, src], tight[row, src] = 1., 1.
    peers[row, src] = g
    f = {k: p[k].to_numpy(dtype=np.float32) for k in ("x_mean", "x_std", "horiz", "e_spread", "e_hit",
         "p_mean", "p_low", "q_mean", "q_low", "ink", "r", "g", "b")}
    f["logn"] = np.log1p(p.n.to_numpy())
    f["span"] = p.rows.to_numpy() / WIDTH
    f["density"] = np.log((p.n.to_numpy()+10)/(p.rows.to_numpy()+10))
    for k in ("y_first", "y_mean", "y_last"):
        f[k] = (p[k].to_numpy()-p.ya.to_numpy()) / WIDTH
    f["x_first"], f["x_last"] = p.x_first.to_numpy(), p.x_last.to_numpy()
    f["rg"] = p.r.to_numpy() - p.g.to_numpy()
    f["bg"] = p.b.to_numpy() - p.g.to_numpy()
    f["own_overlap"] = p[[f"sup_{j}" for j in range(base+1)]].to_numpy()[row, src]
    for key, vec in geo.props.items():
        f[key] = gather(vec, g)
    ready = p.duplicated(["ya", "src", "c"])
    if ready.any():
        raise ValueError("duplicate observed piece")
    group = pd.MultiIndex.from_frame(p[["ya", "n", "x_mean", "x_std", "y_mean", "horiz", "p_mean", "q_mean"]]).factorize()[0]
    copies = np.zeros((group.max()+1, base+1), np.float32)
    copies[group, src] = 1
    copies = copies[group]
    for j in range(base+1):
        f[f"copy{j}"] = copies[:, j]
        f[f"tight{j}"] = tight[:, j]
        if j < base:
            f[f"cover{j}"] = best[:, j]
    for j in range(8):
        f[f"e{j}"] = p[f"e{j}"].to_numpy()
    # Standard deviation, sustained low evidence, and local contrast to the
    # interior of the same curve. Profile row counts may legitimately saturate at 255.
    rows = p.row.to_numpy()
    count = profiles["n"][rows].astype(np.float32)
    prof = {}
    for k in ("p4", "p14", "ink"):
        raw = profiles[k][rows]
        valid = raw != 255
        val = np.where(valid, raw, 0).astype(np.float32)/254
        if k == "ink":
            val = np.where(valid, 1-val, 0)
        w = valid * np.minimum(count, 96)
        mean = averages(val, w)
        f["prof_sd_"+k] = np.sqrt(averages((val-mean[:, None])**2, w))
        f["prof_weak_"+k] = averages(val < (.72 if k == "ink" else .88), w)
        # Mean evidence over the weakest contiguous 4-bin region with observations.
        padded = np.pad(np.cumsum(w, axis=1), ((0,0),(1,0)))
        denom = padded[:, 4:] - padded[:, :-4]
        cumul = np.pad(np.cumsum(w*val, axis=1), ((0,0),(1,0)))
        rolling = (cumul[:, 4:]-cumul[:, :-4])/np.maximum(1, denom)
        f["prof_trough_"+k] = np.min(np.where(denom>30, rolling, 1), axis=1)
        prof[k] = val
        if k == "p4":
            point_mask = valid
    prof["mass"] = np.sqrt(np.minimum(192., count)) * point_mask
    f["distributed"] = p[f"sup_{base}"].to_numpy()-p.dup_share.to_numpy()
    # Return the nearest individual physical witnesses, including across gaps in
    # the observed parquet. Their trajectories are present in the raw archives.
    return {k:np.asarray(v, np.float32) for k,v in f.items()}, group, copies, g, trace, peers, best, tight, prof


def window_targets(window, original, original_src, a, b, base):
    if window is None:
        return {k:np.full(len(a), np.nan, np.float32) for k in ("y_exact", "y_soft", "native")}
    rows, present, F, ng = (window[k] for k in ("rows", "present", "F", "ng"))
    order = np.argsort(rows)
    loc = order[np.searchsorted(rows[order], original)]
    if not np.array_equal(rows[loc], original):
        raise ValueError("piece/label row misalignment")
    allsrc = np.full(len(rows), -1, np.int16)
    allsrc[loc] = original_src
    indices = np.flatnonzero((allsrc == base) & present)
    def value(sel):
        if not len(sel):
            return 0.
        sub = F[sel]
        i, j = linear_sum_assignment(-sub)
        hits = sub[i, j]
        return float(hits[hits >= .5].sum())
    current = value(indices) / (.5 * (ng + len(indices)))
    q = F.max(axis=1, initial=0)*present
    soft = q * (.22 + .78*np.clip((q-.35)/.28, 0, 1))
    truth = np.zeros((len(a), 3), np.float32)
    la = loc[a]
    lb = np.where(b >= 0, loc[np.maximum(0, b)], -1)
    # Every candidate with the same removed piece uses the same remainder.
    for r in np.unique(lb):
        ix = np.flatnonzero(lb == r)
        remain = indices[indices != r]
        picked = np.append(remain, 0)
        score_without = value(remain)
        cache = {}
        for i in ix:
            t = la[i]
            if t not in cache:
                if present[t]:
                    picked[-1] = t
                    den = .5 * (ng + len(picked))
                    delta = value(picked)/den - current
                else:
                    den = .5 * (ng + len(remain))
                    delta = score_without/den - current
                cache[t] = delta*den, delta
            exact, native = cache[t]
            truth[i] = exact, soft[t] - (soft[r] if r >= 0 else 0.), native
    return dict(zip(("y_exact", "y_soft", "native"), truth.T))


class Band:
    def __init__(self, well, p, indices, nodes):
        self.well = well
        self.base, self.pool = well.base, well.pool
        self.f = {k:v[indices] for k,v in nodes[0].items()}
        self.group, self.copy, self.g, self.x, self.peers, self.best, self.tight = (v[indices] for v in nodes[1:8])
        self.prof = {k:v[indices] for k,v in nodes[8].items()}
        self.p = p.iloc[indices].reset_index(drop=True)
        self.src, self.curve = self.p.src.to_numpy(), self.p.c.to_numpy()
        self.n = self.p.n.to_numpy()
        self.y = self.p.ya.iat[0]
        self.wid = self.p.id.iat[0]
        self.active = self.n >= 50
        self.base_rows = np.flatnonzero((self.src == self.base) & self.active)
        self.wcount = len(self.base_rows)
        self.dup_share = self.p.dup_share.to_numpy()
        self.lookup = {int(self.curve[i]):int(i) for i in self.base_rows}
        self.anchor = np.array([self.lookup.get(int(c), -1) for c in self.p.dup_c], np.int32)
        self.raw_to_local = {int(j):i for i,j in enumerate(self.g) if j>=0 and self.active[i]}
        self.first = self.as_local(self.peers[:, self.base])
        self.second = self.as_local(gather(well.second, self.g, -1))
        self.f["duplicate_depth"] = gather(well.secondf, self.g)
        for j in (0, 4, 5, self.pool):
            # On the same disputed rows, measure what each family's closest
            # trace actually supports. Self-reproduction is explicit in copy flags.
            witness = gather(well.trace, self.peers[:, j])
            self.prof["witness"+str(j)] = proximity(self.x, witness).reshape(len(self.x), 50, 4).mean(axis=2)
        if self.wcount:
            base_embed = self.p.iloc[self.base_rows][[f"e{j}" for j in range(8)]].to_numpy()
            embed = self.p[[f"e{j}" for j in range(8)]].to_numpy()
            self.f["nearest_embedding"] = np.min(np.linalg.norm(embed[:,None]-base_embed, axis=2), axis=1)
            color = self.p[["r","g","b"]].to_numpy()
            self.f["nearest_color"] = np.min(np.linalg.norm(color[:,None]-color[self.base_rows],axis=2),axis=1)
        else:
            self.f["nearest_embedding"] = self.f["nearest_color"] = np.full(len(self.n), np.nan)

    def as_local(self, raw):
        return np.array([self.raw_to_local.get(int(j), -1) for j in raw], np.int32)

    def candidates(self):
        distinct = ~pd.Series(self.group).duplicated().to_numpy()
        chain = np.flatnonzero((self.src < self.base) & self.active & distinct)
        first, dup = self.first, self.anchor
        swaps = set()
        for i in chain:
            for b, strength in ((first[i], self.best[i, self.base]), (dup[i], self.dup_share[i]),
                                (self.second[i], self.f["duplicate_depth"][i])):
                if b >= 0 and self.group[i] != self.group[b] and strength > (.32 if b == self.second[i] else .055):
                    swaps.add((int(i), int(b)))
        sw = np.array(sorted(swaps), dtype=np.int32).reshape(-1, 2)
        rep = np.where(first >= 0, first, dup)
        ratio = self.n/np.maximum(1, self.n[np.maximum(rep, 0)])
        can_add = ((rep < 0) | (self.dup_share < .965) | (self.best[:, self.base] < .86) |
                   (ratio < .72) | (ratio > 1.45) | (self.f["distributed"] > .045))
        adds = chain[can_add[chain] & (self.copy[chain, self.base] == 0)]
        return sw[:,0], sw[:,1], adds, rep[adds]

    def meta(self, a, b):
        meta = self.p.iloc[a][KEY+["row"]].reset_index(drop=True).rename(columns={"row":"a_row"})
        meta["b_row"] = np.where(b >= 0, self.p.row.to_numpy()[np.maximum(b, 0)], -1)
        meta["base_c"] = np.where(b >= 0, self.curve[np.maximum(b, 0)], -1)
        meta["wcount"] = self.wcount
        meta["quota"] = self.well.quota.get(self.y, 0)
        meta["original_count"] = self.well.counts[self.base]
        for j in (0, 4, 5, self.base):
            meta[f"anchor{j}"] = np.where(self.best[a, j] > .57, self.peers[a, j], -1)
        meta["xcenter"] = self.f["x_mean"][a]
        meta["xspread"] = self.f["x_std"][a]
        meta["band_span"] = self.f["span"][a]
        return meta

    def strips(self, a, b):
        xa, xb = self.x[a], self.x[b]
        va, vb = np.isfinite(xa), np.isfinite(xb)
        pa, pb = proximity(xa, xb), proximity(xb, xa)
        wa, wb = va*(1-pa), vb*(1-pb)
        share_a = wa.sum(axis=1)/np.maximum(1, va.sum(axis=1))
        share_b = wb.sum(axis=1)/np.maximum(1, vb.sum(axis=1))
        out = {}
        def pair(key, l, r):
            out["d_strip_"+key], out["m_strip_"+key] = l-r, .5*(l+r)
        pair("share", share_a, share_b)
        pair("missing", averages(~vb, wa), averages(~va, wb))
        common = .5*(pa+pb)
        out["strip_overlap"] = common.sum(axis=1)/np.maximum(1, (va|vb).sum(axis=1))
        wa, wb = wa.reshape(-1, 50, 4).mean(axis=2), wb.reshape(-1, 50, 4).mean(axis=2)
        common = common.reshape(-1,50,4).mean(axis=2)
        for j in (0, 4, 5, self.pool):
            witness = self.prof["witness"+str(j)]
            pair("witness"+str(j), averages(witness[a], wa), averages(witness[b], wb))
        total = wa + wb
        out["strip_peak"] = np.max(total.reshape(-1,10,5).sum(axis=2),axis=1) / np.maximum(.001,total.sum(axis=1))
        out["strip_edge"] = (total[:,:5].sum(axis=1)+total[:,-5:].sum(axis=1)) / np.maximum(.001,total.sum(axis=1))
        # 50 interior bins align with four 8-row samples each. The 51st bin
        # contains only the lower seam and contributes through whole-piece features.
        ma, mb = self.prof["mass"][a, :50], self.prof["mass"][b, :50]
        aw, bw = wa*ma, wb*mb
        both = np.maximum(wa, wb)*np.minimum(ma, mb)
        for name in ("p4", "p14", "ink"):
            v = self.prof[name][:, :50]
            l, r = v[a], v[b]
            pair("image_"+name, averages(l, aw), averages(r, bw))
            pair("image_log_"+name, averages(np.log1p(100*(1-l)), aw), averages(np.log1p(100*(1-r)), bw))
            pair("image_shared_"+name, averages(l, common*ma), averages(r, common*mb))
            out["d_strip_image_paired_"+name] = averages(l-r, both)
            out["d_strip_image_wins_"+name] = averages((l>r+.018).astype(np.float32)-(r>l+.018), both)
            out["m_strip_image_gap_"+name] = averages(np.abs(l-r),both)
        dx = np.nan_to_num(xa-xb, nan=0)
        out["d_strip_offset"] = averages(np.clip(dx,-95,95), (1-pa*pb)*va*vb)
        out["pair_scale"] = np.clip(np.maximum.reduce([.5*(share_a+share_b),
            np.abs(self.f["span"][a]-self.f["span"][b]), np.minimum(1, np.abs(self.f["x_mean"][a]-self.f["x_mean"][b])/28)]),.008,1)
        return out

    def swap_features(self, a, b, mode):
        out = self.strips(a,b)
        excluded = {"nearest_color","nearest_embedding","r","b","g","duplicate_depth","distributed"}
        for name, vals in self.f.items():
            if name in excluded:
                continue
            out["d_"+name] = vals[a]-vals[b]
            if not (name.startswith(("e0","e1","e2","e3","e4","e5","e6","e7","copy")) or name in ("x_first","x_last")):
                out["m_"+name] = .5*(vals[a]+vals[b])
        for name in ("p_mean","q_mean","ink","horiz","logn","e_spread"):
            out["d_local_"+name] = out["d_"+name] / np.maximum(.028, out["pair_scale"])
        out["mode"] = np.full(len(a), MODES.index(mode))
        out["inventory"] = np.full(len(a), self.wcount)
        out["embedding_distance"] = np.sqrt(sum(out["d_e"+str(j)]**2 for j in range(8)))
        return pd.DataFrame(out, dtype=np.float32)

    def add_features(self, a, b, mode):
        q = np.maximum(0, b)
        out = {k:v[a] for k,v in self.f.items()}
        for name in ("logn","span","x_mean","x_std","e_spread","p_mean","q_mean","ink","horiz",
                     "track","up_base","down_base","prof_weak_p4","prof_weak_p14","prof_weak_ink"):
            out["peer_"+name] = np.where(b>=0,self.f[name][q],np.nan)
            out["delta_"+name] = out[name]-out["peer_"+name]
        out["recipe"] = self.src[a]
        out["dup"] = self.dup_share[a]
        out["geom_base"] = self.best[a,self.base]
        for j in range(self.base+1):
            out["sup"+str(j)] = self.p[f"sup_{j}"].to_numpy()[a]
        for j in (0,4,5):
            pc = self.peers[a,j]
            for name in ("up_base","down_base","outside_base","track"):
                out["via"+str(j)+"_"+name] = np.where(self.best[a,j]>.43,gather(self.well.props[name],pc),np.nan)
        missing = (1-proximity(self.x[a], self.x[q])).reshape(-1,50,4).mean(axis=2)
        w = self.prof["mass"][a,:50]*np.where(b[:,None]>=0,missing,1.)
        for name in ("p4","p14","ink"):
            out["uncovered_"+name] = averages(self.prof[name][a,:50],w)
        out["mode"] = np.full(len(a), MODES.index(mode))
        out["inventory"] = np.full(len(a), self.wcount)
        return pd.DataFrame(out,dtype=np.float32)


def rival_pairs(a, b, source, group, y):
    """Alternative tracings competing for the same base curve teach relative quality.
    Each distinct pair is used once; selection is entirely geometric.
    """
    rng = np.random.default_rng(113 + int(y)//WIDTH)
    pairs = []
    seen = set()
    for removed in np.unique(b):
        ix = np.flatnonzero(b == removed)
        if len(ix) < 2:
            continue
        perm = ix[rng.permutation(len(ix))]
        for left, right in zip(perm, np.roll(perm, 1)):
            if group[a[left]] == group[a[right]]:
                continue
            key = tuple(sorted((group[a[left]],group[a[right]])))
            if key not in seen:
                seen.add(key)
                pairs.append((left, right))
    return np.asarray(pairs, np.int32).reshape(-1,2).T


def well_tables(p, geo, mode, profiles, windows=None):
    tables = defaultdict(list)
    if not len(p):
        return {}
    p = p.sort_values(["ya","src","c"], ignore_index=True)
    nodes = node_features(p, mode, geo, profiles)
    for y, ix in p.groupby("ya", sort=True).indices.items():
        band = Band(geo, p, ix, nodes)
        a, b, add, add_peer = band.candidates()
        if windows is None and (not geo.quota.get(y,0)):
            continue
        if windows is not None:
            window = windows.get((band.wid, y))
            truth = window_targets(window, band.p.row.to_numpy(), band.src,
                np.r_[a, add], np.r_[b, np.full(len(add),-1)], band.base)
        if len(a):
            x = band.swap_features(a,b,mode)
            meta = band.meta(a,b)
            if windows is not None:
                meta = meta.assign(**{k:v[:len(a)] for k,v in truth.items()})
            tables["swap"].append(pd.concat([meta,x],axis=1))
            if windows is not None:
                ai, bi = rival_pairs(a,b,band.src,band.group,y)
                if len(ai):
                    xx = band.swap_features(a[ai],a[bi],mode)
                    rival = meta.iloc[ai][["id","ya"]].reset_index(drop=True)
                    for name in ("y_soft","y_exact"):
                        rival[name] = truth[name][ai]-truth[name][bi]
                    tables["rival"].append(pd.concat([rival,xx],axis=1))
        if len(add):
            x = band.add_features(add,add_peer,mode)
            meta = band.meta(add,np.full(len(add),-1))
            if windows is not None:
                meta = meta.assign(**{k:v[len(a):] for k,v in truth.items()})
            tables["add"].append(pd.concat([meta,x],axis=1))
    return {k:pd.concat(parts, ignore_index=True) for k,parts in tables.items()}




RECORD = ["id","ya","src","c","a_row","b_row","base_c","wcount","quota","original_count",
          "xcenter","xspread","band_span"]
LABELS = ["y_exact","y_soft","native"]


def table_paths(folder, kind):
    return sorted((folder/"tables").glob(f"*-{kind}.parquet"))


def feature_columns(schema, base, strips=True):
    ignore = set(RECORD + LABELS + [f"anchor{j}" for j in (0,4,5,base)])
    result = [name for name in schema if name not in ignore]
    if not strips:
        result = [name for name in result if not ("strip_image" in name or "prof_" in name or "uncovered_" in name)]
    return result


class Features:
    """Read wide features in bounded batches. Use disk-backed matrices between folds."""
    def __init__(self, folder, scratch, kind, base, strips=True, extra=False):
        self.paths = paths = table_paths(folder,kind)
        self.kind = kind
        if not paths:
            self.meta = pd.DataFrame()
            self.cols = []
            self.x = None
            return
        first = pq.ParquetFile(paths[0])
        self.cols = feature_columns(first.schema_arrow.names,base,strips)
        meta_cols = [k for k in first.schema_arrow.names if k not in feature_columns(first.schema_arrow.names,base)]
        if extra:
            meta_cols = [k for k in ["id","ya","y_exact","y_soft"] if k in meta_cols]
        meta, total = [], 0
        for path in paths:
            part = pq.read_table(path, columns=meta_cols, use_threads=False).to_pandas()
            total += len(part)
            meta.append(part)
        self.meta = pd.concat(meta,ignore_index=True)
        self.x = np.memmap(scratch/(kind+".float32"),mode="w+",dtype=np.float32,shape=(total,len(self.cols)))
        offset = 0
        for path in paths:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=4096,columns=self.cols,use_threads=False):
                values = batch.to_pandas().to_numpy(dtype=np.float32)
                self.x[offset:offset+len(values)] = values
                offset += len(values)
        self.x.flush()

    def close(self):
        if self.x is not None:
            filename = Path(self.x.filename)
            self.x._mmap.close()
            self.x = None
            filename.unlink()


def training_weights(meta, ids, physical, mode):
    counts = meta.id.value_counts()
    # Dampen large wells and repeated near-identical pool alternatives.
    weight = np.clip((900/np.maximum(20,meta.id.map(counts).to_numpy()))**.30,.42,2.3)
    weight *= np.clip((32/np.maximum(1,meta.id.map(physical).to_numpy()))**.23,.58,1.9)
    return (weight*np.where(meta.id.map(mode).isin(["1","P"]),1.28,1.)).astype(np.float32)


def fit_booster(xx, label, weight, leaves, rounds, seed):
    ds = lgb.Dataset(xx,label=label,weight=weight/weight.mean(),params={"max_bin":63})
    params = dict(objective="regression",max_bin=63,learning_rate=.045,num_leaves=leaves,
                  min_data_in_leaf=105,lambda_l2=9.,feature_fraction=.76,bagging_fraction=.86,
                  bagging_freq=3,seed=seed,num_threads=4,verbosity=-1,deterministic=True,
                  force_col_wise=True,histogram_pool_size=72)
    return lgb.train(params,ds,num_boost_round=rounds)


def choose_rows(meta,tr,maximum,seed):
    ix = np.flatnonzero(meta.id.isin(tr).to_numpy() & np.isfinite(meta.y_exact.to_numpy()))
    if len(ix) <= maximum:
        return ix
    rng = np.random.default_rng(seed)
    # Preserve every training well that supplied a finite target.
    _, first = np.unique(meta.id.to_numpy()[ix], return_index=True)
    fixed = ix[first]
    remaining = np.delete(ix, first)
    sampled = rng.choice(remaining,size=maximum-len(fixed),replace=False)
    return np.sort(np.r_[fixed,sampled])


def model_prediction(model, data, cols, style):
    if style == "add":
        return model.predict(data,num_threads=4)
    scale = data[:,cols.index("pair_scale")]
    if style == "direct":
        return model.predict(data,num_threads=4)*(.095+.905*np.sqrt(scale))
    signed = np.array([k.startswith("d_") for k in cols])
    reverse = data.copy()
    reverse[:,signed] *= -1
    return .5*(model.predict(data,num_threads=4)-model.predict(reverse,num_threads=4))*(.06+.94*np.sqrt(scale))


def predict_batches(table, ix, fitted):
    values = np.zeros((len(ix),len(fitted)),np.float32)
    for start in range(0,len(ix),6144):
        subset = ix[start:start+6144]
        data = np.ascontiguousarray(table.x[subset])
        for j,(model,style) in enumerate(fitted):
            values[start:start+len(subset),j] = model_prediction(model,data,table.cols,style)
    return values








def menu_for(pred, base, pool, kinds=("swap","add"), source_set="all", mixture=.54,
             swap_margin=.008, add_margin=.095, risk=.20, limit=3):
    if pred.empty:
        return pd.DataFrame(columns=EDIT+["kind","accept"])
    use = pred.kind.isin(kinds) & (pred.quota > 0)
    if source_set == "pool":
        use &= pred.src == pool
    if source_set == "chains":
        use &= pred.src != pool
    m = pred.loc[use].copy().reset_index(drop=True)
    if m.empty:
        return m.assign(priority=pd.Series(dtype=float),accept=pd.Series(dtype=bool))
    swap = m.kind.to_numpy() == "swap"
    v0,v1=m.pred0.to_numpy(),m.pred1.to_numpy()
    mix = np.where(swap,mixture,.5)
    delta = (1-mix)*v0 + mix*v1 - risk*np.abs(v1-v0)
    margin = np.where(swap,swap_margin*(.32+1.4*np.sqrt(m.scale.to_numpy())),add_margin)
    wc = m.wcount.to_numpy()
    m["priority"] = (delta-margin)/np.maximum(1,wc+.5*~swap)
    m = m.loc[np.isfinite(m.priority)].sort_values(
        ["id","ya","priority","src","c","base_c"], ascending=[True,True,False,True,True,True],
        kind="stable", ignore_index=True)
    anchor=m[[f"anchor{j}" for j in (0,4,5,base)]].to_numpy()
    base_c=m.base_c.to_numpy()
    src,c=m.src.to_numpy(),m.c.to_numpy()
    center,spread,height=(m[name].to_numpy() for name in ("xcenter","xspread","band_span"))
    quota=m.quota.to_numpy()
    selected=[]
    for ix in m.groupby(["id","ya"],sort=False).indices.values():
        wins=[]
        available=min(int(quota[ix[0]]),limit)
        for r in ix:
            clash=False
            for prev in wins:
                if ((base_c[r]>=0 and base_c[r]==base_c[prev]) or
                    (src[r]==src[prev] and c[r]==c[prev]) or
                    np.any((anchor[r]>=0)&(anchor[r]==anchor[prev])) or
                    (abs(center[r]-center[prev])<6 and abs(spread[r]-spread[prev])<6
                     and abs(height[r]-height[prev])<.13)):
                    clash=True
                    break
            if not clash:
                wins.append(r)
                if len(wins)>=available:
                    break
        selected.extend(wins)
    result=m.iloc[selected].reset_index(drop=True)
    result["accept"]=result.priority>0
    return result


def empty_edits():
    return pd.DataFrame({k:pd.Series(dtype="str" if k=="id" else "float64" if k=="priority" else "int64")
                         for k in EDIT})


def paired_edits(menu,base):
    if menu.empty or not menu.accept.any():
        return empty_edits()
    choose=menu.loc[menu.accept].copy()
    choose["add_src"],choose["add_c"]=choose.src,choose.c
    choose["priority"]=np.round(choose.priority.to_numpy(dtype=np.float64),9)
    withdraw=choose.loc[choose.base_c>=0,EDIT].copy()
    withdraw["src"],withdraw["c"]=base,withdraw.base_c
    edits=pd.concat([choose[EDIT],withdraw],ignore_index=True).sort_values(KEY,ignore_index=True)
    if edits.duplicated(KEY).any():
        raise ValueError("conflicting selected actions")
    return edits


def write_edits(frame,path):
    schema=pa.schema([(k,pa.string() if k=="id" else pa.float64() if k=="priority" else pa.int64()) for k in EDIT])
    table=pa.Table.from_pandas(frame[EDIT].sort_values(KEY,ignore_index=True),schema=schema,preserve_index=False)
    pending=path.with_name(".edits-"+os.urandom(8).hex()+".parquet")
    try:
        pq.write_table(table.replace_schema_metadata(None),pending,compression="zstd")
        if os.name!="nt":
            os.chmod(pending,0o644)
        os.replace(pending,path)
    finally:
        pending.unlink(missing_ok=True)


class TrackWitnesses:
    def __init__(self, p, trace, base, pool, n_pool):
        self.base,self.pool=base,pool
        self.src=p.src.to_numpy()
        self.c=p.c.to_numpy()
        # Collapse identical paths for the distance computations. Retain their
        # source memberships, including several independent sections of the pool.
        valid=np.isfinite(trace)
        rounded=np.where(valid,np.rint(trace*4),-2000000).astype(np.int32)
        _,first,self.group=np.unique(rounded,axis=0,return_index=True,return_inverse=True)
        x=trace[first]
        self.x=x
        valid=np.isfinite(x)
        self.valid=valid.reshape(-1,50,4).mean(axis=2).astype(np.float32)
        n=len(x)
        lo=np.min(np.where(valid,x,np.inf),axis=1)
        hi=np.max(np.where(valid,x,-np.inf),axis=1)
        ia,ib=np.nonzero(np.triu((lo[:,None]<hi+24)&(hi[:,None]>lo-24),1))
        aff=np.zeros((n,n,50),np.float32)
        aff[np.arange(n),np.arange(n)]=self.valid
        for k in range(0,len(ia),160):
            a,b=ia[k:k+160],ib[k:k+160]
            pa=proximity(x[a],x[b]).reshape(-1,50,4).mean(axis=2)
            pb=proximity(x[b],x[a]).reshape(-1,50,4).mean(axis=2)
            aff[a,b]=.5*(pa+pb)
            aff[b,a]=aff[a,b]
        self.aff=aff
        self.full=aff.sum(axis=2)*2/np.maximum(1,self.valid.sum(axis=1)[:,None]+self.valid.sum(axis=1))
        self.masks={}
        for name,use in (("pipe",self.src<4),("dec",(self.src>=4)&(self.src<base)&(self.src!=pool)),
                         ("pool",self.src==pool),("base",self.src==base)):
            self.masks[name]=np.bincount(self.group,weights=use.astype(int),minlength=n)>0
        section=np.minimum(3,(4*self.c/np.maximum(1,n_pool)).astype(int))
        for j in range(4):
            self.masks[f"sub{j}"]=np.bincount(self.group,weights=((self.src==pool)&(section==j)).astype(int),minlength=n)>0

    def block(self,a,b,ref):
        g=self.group
        u,v,t=g[a],g[b],g[ref]
        hit=self.aff[u,v]
        valid_a,valid_b=self.valid[u],self.valid[v]
        wa=np.maximum(0,valid_a-hit)
        wb=np.maximum(0,valid_b-hit)
        union=np.maximum(valid_a,valid_b).sum(axis=1)
        out={"match":self.full[u,v],"common":hit.sum(axis=1)/np.maximum(1,union)}
        def pair(key,l,r):
            out["d_w_"+key]=l-r
            out["m_w_"+key]=.5*(l+r)
        def avg(m,w):
            return np.einsum("ijk,ik->ij",m,w,optimize=False)/np.maximum(1e-5,w.sum(axis=1)[:,None])
        au,av=self.aff[u],self.aff[v]
        anchor=avg(.5*(au+av),hit**2)
        fu,fv=self.full[u],self.full[v]
        # A witness must trace the part on which the two proposals agree.
        # Weight by supported common rows. A crossing on just one row is weak evidence.
        w=np.maximum(0,anchor-.38)**2*np.sqrt(np.minimum(fu,fv))
        la,lb=avg(au,wa),avg(av,wb)
        ix=np.arange(len(u))
        otherbase=np.broadcast_to(self.masks["base"],fu.shape).copy()
        otherbase[ix,t]=False
        other_a=np.max(np.where(otherbase,fu,0),axis=1)
        other_b=np.max(np.where(otherbase,fv,0),axis=1)
        pair("other_base",other_a,other_b)
        pair("different_base_dispute",np.max(np.where(otherbase,la,0),axis=1),
             np.max(np.where(otherbase,lb,0),axis=1))
        pair("identity_margin",self.full[u,t]-other_a,self.full[v,t]-other_b)
        pair("owned_in_ref",self.full[u,t],self.full[v,t])
        for name,mask in self.masks.items():
            if name=="base":
                continue
            weight=w*mask
            total=weight.sum(axis=1)
            def reduce(arr,wt):
                return np.sum(arr*wt,axis=1)/np.maximum(.001,wt.sum(axis=1))
            pair(name,reduce(la,weight),reduce(lb,weight))
            if name.startswith("sub"):
                continue
            out["w_mass_"+name]=np.log1p(total)
            out["d_w_wins_"+name]=reduce(np.clip(4*(la-lb),-1,1),weight)
            best=weight.argmax(axis=1)
            pair("best_"+name,np.where(total>.001,la[ix,best],0),np.where(total>.001,lb[ix,best],0))
            independent=weight.copy()
            # Duplicate material can be copied across recipes. Report independent
            # votes separately from the number of exact reproductions.
            independent[ix,u]=independent[ix,v]=0
            pair("ind_"+name,reduce(la,independent),reduce(lb,independent))
            out["w_ind_mass_"+name]=np.log1p(independent.sum(axis=1))
            pair("copies_"+name,np.log1p(((fu>.968)&mask).sum(axis=1)),np.log1p(((fv>.968)&mask).sum(axis=1)))
        return out

    def features(self,a,b,ref):
        if not len(a):
            return None
        frames=[]
        for k in range(0,len(a),32):
            frames.append(pd.DataFrame(self.block(a[k:k+32],b[k:k+32],ref[k:k+32]),dtype=np.float32))
        return pd.concat(frames,ignore_index=True)


def identity_targets(window,original,src,a,b,base):
    if window is None:
        return np.full((2,len(a)),np.nan,np.float32)
    rows,present,F,ng=(window[k] for k in ("rows","present","F","ng"))
    order=np.argsort(rows)
    loc=order[np.searchsorted(rows[order],original)]
    old=loc[(src==base)&present[loc]]
    la,lb=loc[a],loc[b]
    soft=F.astype(np.float32)
    def total(q):
        if not len(q):
            return 0.
        sub=soft[q]
        i,j=linear_sum_assignment(-sub)
        return float(sub[i,j].sum())
    owners={}
    if len(old):
        i,j=linear_sum_assignment(-soft[old])
        owners=dict(zip(old[i],j))
    start=total(old)/(.5*(ng+len(old)))
    owned,smoothed=np.zeros(len(a),np.float32),np.zeros(len(a),np.float32)
    for r in np.unique(lb):
        group=np.flatnonzero(lb==r)
        remain=old[old!=r]
        selected=np.append(remain,0)
        lower=total(remain)
        j=owners.get(r,-1)
        for ix in group:
            t=la[ix]
            if present[t]:
                selected[-1]=t
                den=.5*(ng+len(selected))
                val=total(selected)
            else:
                den=.5*(ng+len(remain))
                val=lower
            smoothed[ix]=val-start*den
            if j>=0 and soft[r,j]>.22 and present[t]:
                owned[ix]=soft[t,j]-soft[r,j]
            else:
                owned[ix]=smoothed[ix]
    return np.stack([owned,smoothed])


def expert_columns(names):
    result=[]
    for k in names:
        if k.startswith(("d_strip_","m_strip_","strip_","d_local_","d_copy","d_tight","d_cover","d_prof_")):
            result.append(k)
        elif k in ("pair_scale","mode","inventory","embedding_distance"):
            result.append(k)
        else:
            part=k[2:] if k[:2] in ("d_","m_") else ""
            if part in ("p_mean","q_mean","ink","p_low","q_low","horiz","logn","x_std","x_mean","span",
                        "density","vertices","seam","motion1","motion4","bend1","bend4","track","long","e_spread",
                        "e_hit","ordinal","up_seam","down_seam","y_first","y_last","parts","travel","rg","bg"):
                result.append(k)
    return result


class ExpertData:
    def __init__(self,base_folder,extra_folder,scratch,kind,base,assignment_folder=None):
        paths=table_paths(base_folder,kind)
        self.kind=kind
        if not paths:
            self.meta=pd.DataFrame()
            self.x=None
            return
        extras=[extra_folder/p.name for p in paths]
        schema=pq.ParquetFile(paths[0]).schema_arrow.names
        self.original=expert_columns(schema)
        self.new=[k for k in pq.ParquetFile(extras[0]).schema_arrow.names if k not in ("a_row","b_row","y_owner","y_set")]
        sources=[(paths,self.original),(extras,self.new)]
        self.cols=self.original+self.new
        if assignment_folder is not None:
            assignment=[assignment_folder/p.name for p in paths]
            columns=[k for k in pq.ParquetFile(assignment[0]).schema_arrow.names if k not in ("a_row","b_row")]
            self.cols+=columns
            sources.append((assignment,columns))
        full_meta=set(RECORD+LABELS+[f"anchor{j}" for j in (0,4,5,base)])
        meta=[k for k in schema if k in full_meta]
        parts=[]
        for path,extra in zip(paths,extras):
            part=pd.read_parquet(path,columns=meta)
            target=pd.read_parquet(extra,columns=["a_row","b_row","y_owner","y_set"])
            if len(part)!=len(target) or ("a_row" in part and not part.a_row.equals(target.a_row)):
                raise ValueError("supplement row alignment")
            parts.append(part.assign(y_owner=target.y_owner,y_set=target.y_set))
        self.meta=pd.concat(parts,ignore_index=True)
        self.x=np.memmap(scratch/("expert-"+kind+".float32"),mode="w+",dtype=np.float32,
                         shape=(len(self.meta),len(self.cols)))
        start=0
        for files,cols in sources:
            offset=0
            for path in files:
                for batch in pq.ParquetFile(path).iter_batches(batch_size=4096,columns=cols,use_threads=False):
                    val=batch.to_pandas().to_numpy(dtype=np.float32)
                    self.x[offset:offset+len(val),start:start+len(cols)]=val
                    offset+=len(val)
            if offset!=len(self.meta):
                raise ValueError("assignment row alignment")
            start+=len(cols)
        self.x.flush()

    def close(self):
        if self.x is not None:
            name=Path(self.x.filename)
            self.x._mmap.close()
            self.x=None
            name.unlink()


def expert_rows(table,train_ids,n,seed,base):
    cols=table.cols
    x=table.x
    fit=table.meta.id.isin(train_ids).to_numpy()&np.isfinite(table.meta.y_owner)
    match=x[:,cols.index("match")]
    fit&=match>.17
    # Requiring the same annotation makes the weak-overlap wrong-curve
    # negatives rare. Keep representative ambiguous examples inside the gate.
    if table.kind=="swap":
        own=x[:,cols.index("d_copy"+str(base))] < -.5
        other=x[:,cols.index("m_w_other_base")]+.5*x[:,cols.index("d_w_other_base")]
        fit&=own & (other<match+.09)
    ix=np.flatnonzero(fit)
    if len(ix)>n:
        rng=np.random.default_rng(seed)
        _,first=np.unique(table.meta.id.to_numpy()[ix],return_index=True)
        fixed=ix[first]
        ix=np.sort(np.r_[fixed,rng.choice(np.delete(ix,first),n-len(fixed),replace=False)])
    return ix


def expert_fit(data,rival,train_ids,weight,rival_weight,base):
    cols=data.cols
    ix=expert_rows(data,train_ids,410000,4471,base)
    if not len(ix):
        return []
    xx=np.ascontiguousarray(data.x[ix])
    scale=xx[:,cols.index("pair_scale")]
    factor=.026+.974*scale**.84
    target=(.58*data.meta.y_exact.to_numpy()[ix]+.42*data.meta.y_set.to_numpy()[ix])/factor
    direct=fit_booster(xx,np.clip(target,-2.,2.),weight[ix]*np.sqrt(factor),31,320,3951)
    del xx
    main=expert_rows(data,train_ids,265000,8721,base)
    other=expert_rows(rival,train_ids,190000,5127,base) if rival is not None and len(rival.meta) else []
    xx=np.empty((len(main)+len(other),len(cols)),np.float32)
    target=np.empty(len(xx),np.float32)
    w=np.empty(len(xx),np.float32)
    offset=0
    for table,rows,weights,mult in ((data,main,weight,1.),(rival,other,rival_weight,.8)):
        if not len(rows):
            continue
        sub=slice(offset,offset+len(rows))
        for i in range(0,len(rows),8192):
            key=rows[i:i+8192]
            xx[offset+i:offset+i+len(key)]=table.x[key]
        target[sub]=(.57*table.meta.y_owner.to_numpy()[rows]+.36*table.meta.y_set.to_numpy()[rows]+
                     .07*table.meta.y_exact.to_numpy()[rows])
        w[sub]=weights[rows]*mult
        offset+=len(rows)
    sign=np.random.default_rng(4469).choice(np.array([-1.,1.],np.float32),len(xx))
    for j,k in enumerate(cols):
        if k.startswith("d_"):
            xx[:,j]*=sign
    scale=xx[:,cols.index("pair_scale")]
    factor=.018+.982*scale
    relative=sign*target/factor
    pair=fit_booster(xx,np.clip(relative,-1.7,1.7),w*factor**.24,31,330,5257)
    direction=fit_booster(xx,np.tanh(4.2*relative),w,23,285,1627)
    return [direct,pair,direction]


def expert_predict(fitted,xx,cols):
    if not fitted:
        return np.full((len(xx),3),np.nan,np.float32)
    scale=xx[:,cols.index("pair_scale")]
    direct=fitted[0].predict(xx,num_threads=4)*(.026+.974*scale**.84)
    reverse=xx.copy()
    reverse[:,[k.startswith("d_") for k in cols]]*=-1
    values=[direct]
    for j,model in enumerate(fitted[1:]):
        d=.5*(model.predict(xx,num_threads=4)-model.predict(reverse,num_threads=4))
        values.append(d*(.018+.982*scale)*(1. if j==0 else .32))
    return np.column_stack(values).astype(np.float32)


def expert_train(folder,extra_folder,root,scratch,ids,seed,full=False,assignment_folder=None):
    base,pool=sources(root)
    wells=pd.read_csv(root/"wells.csv",usecols=["id","mode"],dtype=str).set_index("id")
    physical=pd.read_csv(folder/"inventory.csv",dtype={"id":str}).set_index("id").physical_bands
    ids=np.array(sorted(ids))
    d=ExpertData(folder,extra_folder,scratch,"swap",base,assignment_folder)
    if not len(d.meta):
        return None if full else pd.DataFrame()
    r=ExpertData(folder,extra_folder,scratch,"rival",base,assignment_folder)
    wd=training_weights(d.meta,ids,physical,wells["mode"])
    wr=training_weights(r.meta,ids,physical,wells["mode"]) if len(r.meta) else None
    folds=[(ids,[])] if full else [(ids[t],ids[v]) for t,v in
        GroupKFold(5,shuffle=True,random_state=seed).split(ids,groups=ids)]
    out=np.full((len(d.meta),3),np.nan,np.float32)
    for k,(tr,va) in enumerate(folds,1):
        fitted=expert_fit(d,r,tr,wd,wr,base)
        if full:
            result=(d.cols,fitted)
            break
        ix=np.flatnonzero(d.meta.id.isin(va))
        for i in range(0,len(ix),6144):
            q=ix[i:i+6144]
            out[q]=expert_predict(fitted,np.ascontiguousarray(d.x[q]),d.cols)
        print(f"Identity fit seed {seed} fold {k}",flush=True)
    if not full:
        result=d.meta[["id","ya","src","c","base_c"]].copy()
        for j in range(3):
            result[f"expert{j}"]=out[:,j]
        for name in ("match","d_copy"+str(base),"m_w_other_base","d_w_other_base"):
            result[name]=np.array(d.x[:,d.cols.index(name)])
    d.close()
    r.close()
    return result


def expert_scores(basepred,special,base,style):
    p=basepred.copy()
    swap=(p.kind=="swap").to_numpy()
    q=special
    if not np.array_equal(p.loc[swap,"base_c"],q.base_c):
        raise ValueError("expert score alignment")
    valid=(q["d_copy"+str(base)]<-.5)&(q.match>.22)&(q.m_w_other_base+.5*q.d_w_other_base<q.match+.04)
    direct,pair,direction=(q["expert"+str(j)].to_numpy() for j in range(3))
    old=p.loc[swap,"pred0"].to_numpy().copy()
    if style=="owner":
        a,b=.67*direct+.33*old,pair
    elif style=="direction":
        a,b=.50*direct+.50*old,direction
    else:
        a,b=.7*direct+.3*old,.58*pair+.42*direction
    p.loc[swap,"pred0"]=np.where(valid,a,np.nan)
    p.loc[swap,"pred1"]=np.where(valid,b,np.nan)
    return p


class AssignmentViews:
    def __init__(self,p,geometry,base,pool,n_pool,removed):
        self.src=src=p.src.to_numpy()
        self.base,self.pool=base,pool
        active=p.n.to_numpy()>=50
        self.refs=refs=np.flatnonzero((src==base)&active)
        self.n=len(p)
        self.removed=np.asarray(sorted(set([-1,*removed])),np.int32)
        self.lookup={int(v):i for i,v in enumerate(self.removed)}
        self.quality=[]
        self.credit=[]
        self.inventory=[]
        self.names=[]
        section=np.minimum(3,(4*p.c.to_numpy()/max(1,n_pool)).astype(int))
        sets=[(str(j),(src==j)&active) for j in range(base) if j!=pool]
        sets += [(f"pool{j}",(src==pool)&(section==j)&active) for j in range(4)]
        g=geometry.group
        for name,select in sets:
            self.names.append(name)
            witness=np.unique(g[select])
            s=geometry.full[g[:,None],witness]
            s=s*np.clip((s-.19)/.36,0,1)
            self.inventory.append(len(witness))
            self.quality.append(s.max(axis=1,initial=0))
            credit=np.zeros((len(self.removed),len(p)),np.float32)
            for i,b in enumerate(self.removed):
                # The loss incurred by withholding a witness is its exact
                # assignment opportunity cost, including reassignment chains.
                rest=refs[refs!=b]
                sub=s[rest]
                loss=np.zeros(len(witness),np.float32)
                if len(rest) and len(witness):
                    l,r=linear_sum_assignment(sub,maximize=True)
                    paired=sub[l,r]
                    total=float(paired.sum())
                    for j in r[paired>.0001]:
                        remaining=np.delete(sub,j,axis=1)
                        left,right=linear_sum_assignment(remaining,maximize=True)
                        loss[j]=max(0.,total-float(remaining[left,right].sum()))
                credit[i]=np.maximum(0,s-loss).max(axis=1,initial=0)
            self.credit.append(credit)

    def features(self,a,b,removed):
        r=np.array([self.lookup[v] for v in removed],np.int32)
        q=np.maximum(0,b)
        out={}
        delta=[]
        for name,credit,quality in zip(self.names,self.credit,self.quality):
            l=credit[r,a]
            old=np.where(b>=0,credit[r,q],0.)
            d=l-old
            delta.append(d)
            out["d_assignment_"+name]=d
            out["m_assignment_"+name]=.5*(l+old)
            if name.startswith("pool"):
                continue
            out["d_occupied_"+name]=(quality[a]-l)-np.where(b>=0,quality[q]-old,0.)
        mat=np.column_stack(delta)
        for family,idx in (("pipe",np.arange(4)),("dec",np.arange(4,6)),("pool",np.arange(6,10))):
            if family=="pool":
                usable=np.ones((len(a),len(idx)),bool)
            else:
                usable=(idx!=self.src[a,None])&((idx!=self.src[q,None])|(b[:,None]<0))
            vals=mat[:,idx]
            out["d_assignment_family_"+family]=np.sum(np.where(usable,vals,0),axis=1)/np.maximum(1,usable.sum(axis=1))
            out["d_vote_family_"+family]=np.sum(np.where(usable,np.tanh(10*vals),0),axis=1)/np.maximum(1,usable.sum(axis=1))
        return pd.DataFrame(out,dtype=np.float32)


def gap_features(well):
    n=well.size
    names=("distance_up","distance_down","agree_up","agree_down","same_ends","one_return",
           "both_return","same_missing","near_hit","elsewhere","dominant","dom_present","gap_length")
    out={k:np.full(n,np.nan,np.float32) for k in names}
    if not n:
        return out
    g=well.peers[:,well.base]
    match=well.best[:,well.base]
    linked=np.where(g>=0,well.c[np.maximum(0,g)],-1)
    groups=pd.DataFrame(dict(s=well.src,c=well.c)).groupby(["s","c"],sort=False).indices
    present={(int(y),int(c)) for y,c in zip(well.ya[well.src==well.base],well.c[well.src==well.base])}
    for rows in groups.values():
        if well.src[rows[0]]==well.base:
            continue
        rows=rows[np.argsort(well.ya[rows],kind="stable")]
        pos=well.ya[rows]//WIDTH
        f=match[rows]
        ident=linked[rows]
        hits=np.flatnonzero((f>.65)&(well.props["height"][rows]>.18))
        out["elsewhere"][rows]=len(hits)/len(rows)
        if not len(hits):
            continue
        ids,weights=np.unique(ident[hits],return_counts=True)
        dom=ids[np.argmax(weights)]
        out["dominant"][rows]=weights.max()/len(rows)
        out["dom_present"][rows]=[(int(well.ya[r]),int(dom)) in present for r in rows]
        i=np.arange(len(rows))
        left=hits.searchsorted(i,side="left")-1
        right=hits.searchsorted(i,side="right")
        up,down=hits[np.maximum(0,left)],hits[np.minimum(len(hits)-1,right)]
        a,b=left>=0,right<len(hits)
        du,dd=pos-pos[up],pos[down]-pos
        out["distance_up"][rows]=np.where(a,np.log1p(np.maximum(0,du)),np.nan)
        out["distance_down"][rows]=np.where(b,np.log1p(np.maximum(0,dd)),np.nan)
        out["agree_up"][rows]=np.where(a,f[up],np.nan)
        out["agree_down"][rows]=np.where(b,f[down],np.nan)
        same=a&b&(ident[up]==ident[down])
        out["same_ends"][rows]=same
        out["one_return"][rows]=(a&(ident[up]==ident))|(b&(ident[down]==ident))
        out["both_return"][rows]=same&(ident[up]==ident)
        out["same_missing"][rows]=same&np.array([(int(well.ya[r]),int(k)) not in present for r,k in zip(rows,ident[up])])
        near=np.minimum(np.where(a,du,1e4),np.where(b,dd,1e4))
        out["near_hit"][rows]=1/(1+near)
        out["gap_length"][rows]=np.where(a&b,np.log1p(du+dd),np.nan)
    return out


def add_gap_columns(well,geom,details):
    out={name:gather(vec,geom) for name,vec in details.items()}
    for src in (0,4,5,well.pool):
        match=gather(well.best[:,src],geom,0.)
        peer=gather(well.peers[:,src],geom,-1)
        own=gather(well.src,geom,-1)==src
        peer=np.where(own,geom,peer)
        okay=own|(match>.42)
        for name in ("same_ends","same_missing","both_return","near_hit","gap_length","elsewhere","dom_present"):
            out[f"via{src}_gap_{name}"]=np.where(okay,gather(details[name],peer),np.nan)
    return pd.DataFrame(out,dtype=np.float32)


class AddData:
    def __init__(self,folder,assignment,gaps,scratch,base):
        self.kind="add"
        paths=table_paths(folder,"add")
        if not paths:
            self.meta=pd.DataFrame()
            self.x=None
            return
        schema=pq.ParquetFile(paths[0]).schema_arrow.names
        orig=feature_columns(schema,base)
        self.meta=pd.concat([pd.read_parquet(f,columns=[k for k in schema if k not in orig]) for f in paths],ignore_index=True)
        files=[(paths,orig)]
        for side in (assignment,gaps):
            sidepaths=[side/p.name for p in paths]
            cols=[k for k in pq.ParquetFile(sidepaths[0]).schema_arrow.names if k not in ("a_row","b_row")]
            files.append((sidepaths,cols))
        self.cols=[k for _,cols in files for k in cols]
        if len(self.cols)!=len(set(self.cols)):
            raise ValueError("duplicate addition features")
        self.x=np.memmap(scratch/"missing.float32",mode="w+",dtype=np.float32,shape=(len(self.meta),len(self.cols)))
        start=0
        for sources,cols in files:
            offset=0
            for path in sources:
                for batch in pq.ParquetFile(path).iter_batches(batch_size=4096,columns=cols,use_threads=False):
                    x=batch.to_pandas().to_numpy(dtype=np.float32)
                    self.x[offset:offset+len(x),start:start+len(cols)]=x
                    offset+=len(x)
            if offset!=len(self.meta):
                raise ValueError("missing-curve example alignment")
            start+=len(cols)
        self.x.flush()

    def close(self):
        if self.x is not None:
            path=Path(self.x.filename)
            self.x._mmap.close()
            self.x=None
            path.unlink()


def missing_weights(meta,physical,modes):
    anchor=np.where(meta.anchor0>=0,meta.anchor0,
                    np.where(meta.anchor4>=0,-2-meta.anchor4,-2000000-np.floor(meta.xcenter/20)))
    size=meta.groupby(["id","ya",anchor],sort=False).a_row.transform("size").to_numpy()
    well=meta.id.map(physical).to_numpy()
    mode_weight=np.where(meta.id.map(modes).isin(["P","1"]),1.38,1.)
    weight=mode_weight*np.clip((34/np.maximum(1,well))**.65,.30,3.2)*np.clip(
        (4/np.maximum(1,meta.wcount.to_numpy()))**.52,.34,2.1)/np.sqrt(size)
    return weight.astype(np.float32)


def missing_fit(data,tr,weight):
    m=data.meta
    ix=choose_rows(m,tr,390000,9329)
    if not len(ix):
        return []
    xx=np.ascontiguousarray(data.x[ix])
    y=m.y_exact.to_numpy()[ix]
    wt=weight[ix]
    reg=fit_booster(xx,np.clip(y,-1.3,1.3),wt,27,325,3821)
    active=np.abs(y)>.0001
    target=(y[active]>0).astype(int)
    w=wt[active]*np.minimum(1.3,np.abs(y[active]))
    if len(np.unique(target))<2:
        return [(reg,"reg"),(reg,"reg")]
    params=dict(objective="binary",num_leaves=21,min_data_in_leaf=90,lambda_l2=6.,learning_rate=.045,
                max_bin=63,feature_fraction=.77,bagging_fraction=.89,bagging_freq=3,seed=2197,num_threads=4,
                deterministic=True,force_col_wise=True,verbosity=-1,histogram_pool_size=64)
    classifier=lgb.train(params,lgb.Dataset(xx[active],label=target,weight=w/w.mean()),num_boost_round=300)
    return [(reg,"reg"),(classifier,"sign")]


def missing_predict(fitted,x):
    out=[]
    for model,style in fitted:
        val=model.predict(x,num_threads=4)
        out.append((.48*(2*val-1) if style=="sign" else val).astype(np.float32))
    return np.column_stack(out)


def missing_train(folder,assign,gaps,root,scratch,ids,seed,full=False):
    base,pool=sources(root)
    data=AddData(folder,assign,gaps,scratch,base)
    if not len(data.meta):
        return None if full else pd.DataFrame()
    physical=pd.read_csv(folder/"inventory.csv",dtype={"id":str}).set_index("id").physical_bands
    modes=pd.read_csv(root/"wells.csv",usecols=["id","mode"],dtype=str).set_index("id")["mode"]
    weight=missing_weights(data.meta,physical,modes)
    ids=np.array(sorted(ids))
    folds=[(ids,[])] if full else [(ids[t],ids[v]) for t,v in
        GroupKFold(5,shuffle=True,random_state=seed).split(ids,groups=ids)]
    pred=np.full((len(data.meta),2),np.nan,np.float32)
    for k,(tr,va) in enumerate(folds,1):
        fitted=missing_fit(data,tr,weight)
        if full:
            result=data.cols,fitted
            break
        iv=np.flatnonzero(data.meta.id.isin(va))
        for i in range(0,len(iv),6144):
            q=iv[i:i+6144]
            if fitted:
                pred[q]=missing_predict(fitted,np.ascontiguousarray(data.x[q]))
        print(f"Missing curve fit seed {seed} fold {k}",flush=True)
    if not full:
        result=data.meta[KEY].copy()
        result["est"],result["sign"]=pred.T
    data.close()
    return result


def update_add(pred,values,blend=.80):
    p=pred.copy()
    add=p.kind=="add"
    if not np.array_equal(p.loc[add,"c"],values.c):
        raise ValueError("missing-curve prediction alignment")
    p.loc[add,"pred0"]=(1-blend)*p.loc[add,"pred0"].to_numpy()+blend*values.est.to_numpy()
    p.loc[add,"pred1"]=(1-blend)*p.loc[add,"pred1"].to_numpy()+blend*values.sign.to_numpy()
    return p


SAMPLES = 5


class LocalEvidence:
    def __init__(self,p,traces,physical,profiles,mode,window=None):
        self.p,self.geo=p,physical
        self.mode=MODES.index(mode)
        self.src=p.src.to_numpy()
        self.row=p.row.to_numpy()
        self.maps={}
        for name in ("p4","p14","ink"):
            raw=profiles[name][self.row,:50]
            self.maps[name]=np.where(raw<255,raw/254 if name!="ink" else 1-raw/254,np.nan).astype(np.float32)
        self.mass=np.minimum(224,profiles["n"][self.row,:50]).astype(np.float32)*np.isfinite(self.maps["p4"])
        self.mass/=np.maximum(1.,self.mass.sum(axis=1)[:,None])
        self.node={k:p[k].to_numpy(dtype=np.float32) for k in ("e_spread","horiz","q_mean","p_mean","ink","rows","x_std")}
        self.node["logn"]=np.log1p(p.n.to_numpy(dtype=np.float32))
        self.copy=np.zeros((len(physical.x),physical.base+1),np.float32)
        self.copy[physical.group,self.src]=1.
        self.shape={}
        for lag in (1,4):
            left=np.roll(traces,lag,axis=1)
            right=np.roll(traces,-lag,axis=1)
            left[:,:lag]=np.nan
            right[:,-lag:]=np.nan
            for name,val in (("speed",np.abs(right-left)/(2*lag)),("bend",np.abs(2*traces-right-left)/lag)):
                m=np.nan_to_num(np.minimum(150.,val),nan=0.).reshape(-1,50,4).mean(axis=2)
                self.shape[name+str(lag)]=m
        self.owner=None
        if window is not None:
            rows=window["rows"]
            order=np.argsort(rows)
            ix=order[np.searchsorted(rows[order],self.row)]
            self.F=window["F"][ix].astype(np.float32)
            self.present=window["present"][ix]
            refs=np.flatnonzero((self.src==physical.base)&self.present)
            self.owner=np.full(len(p),-1,np.int32)
            if len(refs):
                ri,j=linear_sum_assignment(-self.F[refs])
                self.owner[refs[ri]]=j
            ng=self.F.shape[1]
            self.teacher=np.zeros((len(physical.x),ng,50),np.float32)
            self.best=np.zeros(ng,np.float32)
            for j in range(ng):
                value=np.zeros(len(physical.x),np.float32)
                np.maximum.at(value,physical.group,self.F[:,j]*self.present)
                ranks=np.argsort(-value,kind="stable")[:8]
                self.best[j]=peak=value[ranks[0]]
                ranks=ranks[value[ranks]>=peak-.06]
                weight=np.exp((value[ranks]-peak)/.019)
                self.teacher[:,j]=np.einsum("ijk,j->ik",physical.aff[:,ranks],weight/weight.sum())

    def batch(self,a,b):
        geo=self.geo
        u,v=geo.group[a],geo.group[b]
        # Compare the same physical instance. A closer second base curve
        # makes the alternative an unreliable local supervision example.
        match=geo.full[u,v]
        other=np.broadcast_to(geo.masks["base"],(len(a),len(geo.x))).copy()
        other[np.arange(len(a)),v]=False
        alt=np.where(other,geo.full[u],0).max(axis=1)
        valid=(match>.33)&(alt<match+.045)&(u!=v)&(self.copy[u,geo.base]==0)
        a,b,u,v,match,alt=a[valid],b[valid],u[valid],v[valid],match[valid],alt[valid]
        n=len(a)
        if not n:
            return None
        hit=geo.aff[u,v]
        va,vb=geo.valid[u],geo.valid[v]
        da=np.where(va>0,1-hit/np.maximum(.25,va),1)
        db=np.where(vb>0,1-hit/np.maximum(.25,vb),1)
        w=np.maximum(0.,.5*(self.mass[a]*da+self.mass[b]*db))
        cumulative=np.cumsum(w,axis=1)
        scale=cumulative[:,-1]
        levels=(np.arange(SAMPLES)+.5)/SAMPLES
        z=np.minimum(49,np.sum(cumulative[:,None,:] < (scale[:,None,None]*levels[None,:,None]),axis=2))
        zr=np.arange(n)[:,None]
        out={}
        def const(key,val):
            out[key]=np.broadcast_to(val[:,None],(n,SAMPLES)).ravel()
        def local(key,val):
            out[key]=val[zr,z].ravel()
        def pair(key,left,right):
            local("d_"+key,left-right)
            local("m_"+key,.5*(left+right))
        const("match",match)
        const("other",alt)
        const("scale",scale)
        out["mode"]=np.full(n*SAMPLES,self.mode,np.float32)
        out["depth"]=z.ravel()/49
        local("local_match",hit)
        pair("coverage",va,vb)
        pair("arcmass",self.mass[a],self.mass[b])
        for name,values in self.node.items():
            const("d_whole_"+name,values[a]-values[b])
            const("m_whole_"+name,.5*(values[a]+values[b]))
        for source in range(geo.base+1):
            const("d_copy"+str(source),self.copy[u,source]-self.copy[v,source])
        for name,mat in self.maps.items():
            x,y=mat[a],mat[b]
            pair(name,x,y)
            shared=hit**2*np.isfinite(x)*np.isfinite(y)
            xa=averages(np.nan_to_num(x),shared)
            xb=averages(np.nan_to_num(y),shared)
            pair(name+"_shift",np.abs(x-xa[:,None]),np.abs(y-xb[:,None]))
            for d in (-1,1):
                pos=np.clip(z+d,0,49)
                out["d_"+name+"_flank"+str(d)]=(x[zr,pos]-y[zr,pos]).ravel()
        for name,mat in self.shape.items():
            pair(name,mat[a],mat[b])
        ma,mb=geo.aff[u],geo.aff[v]
        anchor=np.einsum("ijk,ik->ij",.5*(ma+mb),hit**2)/np.maximum(.001,np.sum(hit**2,axis=1)[:,None])
        weight=np.maximum(0,anchor-.34)**2*np.sqrt(np.minimum(geo.full[u],geo.full[v]))
        for name,group in geo.masks.items():
            if name=="base":
                continue
            wt=weight*group
            den=np.maximum(.001,wt.sum(axis=1))[:,None]
            l=np.einsum("ijk,ij->ik",ma,wt)/den
            r=np.einsum("ijk,ij->ik",mb,wt)/den
            pair("vote_"+name,l,r)
            if not name.startswith("sub"):
                wt[np.arange(n),u]=wt[np.arange(n),v]=0
                den=np.maximum(.001,wt.sum(axis=1))[:,None]
                local("d_ind_"+name,np.einsum("ijk,ij->ik",ma-mb,wt)/den)
        frame=pd.DataFrame(out,dtype=np.float32)
        frame["id"]=self.p.id.iat[0]
        frame["a_row"]=np.repeat(self.row[a],SAMPLES)
        frame["b_row"]=np.repeat(self.row[b],SAMPLES)
        if self.owner is not None:
            j=self.owner[b]
            label=np.maximum(0,j)
            quality=self.F[a,label]-self.F[b,label]
            local_change=(self.teacher[u,label]-self.teacher[v,label])/np.maximum(.12,.5*(da+db))
            mean=np.sum(w*local_change,axis=1)
            bias=(quality-.75*mean)/(.025+scale)
            y=.75*local_change+np.clip(bias,-1.4,1.4)[:,None]
            good=(j>=0)&self.present[a]&self.present[b]&(self.F[b,label]>.32)&(self.best[label]>.68)&(scale>.002)
            frame["target"]=np.where(good[:,None],np.clip(y[zr,z],-1.65,1.65),np.nan).ravel()
        return frame


def local_frames(p,raw,swap,base,pool,profiles,mode,windows=None):
    p=p.sort_values(["ya","src","c"],ignore_index=True)
    key=pd.MultiIndex.from_arrays(raw["key"].T)
    gi=key.get_indexer(pd.MultiIndex.from_frame(p[["ya","src","c"]]))
    trace=gather(raw["trace"],gi)
    groups=p.groupby("ya",sort=False).indices
    output=[]
    for y,ix in swap.groupby("ya",sort=False).indices.items():
        rows=groups[y]
        sub=p.iloc[rows]
        s=swap.iloc[ix]
        pos=pd.Index(sub.row)
        a,b=pos.get_indexer(s.a_row),pos.get_indexer(s.b_row)
        geo=TrackWitnesses(sub,trace[rows],base,pool,raw["counts"][pool])
        target=windows.get((sub.id.iat[0],y)) if windows is not None else None
        band=LocalEvidence(sub,trace[rows],geo,profiles,mode,target)
        for offset in range(0,len(a),32):
            frame=band.batch(a[offset:offset+32],b[offset:offset+32])
            if frame is not None:
                if windows is not None and "target" not in frame:
                    frame["target"]=np.nan
                output.append(frame)
    return pd.concat(output,ignore_index=True) if output else None


def fit_net(x,coords,truth,pseudo,wt,cols,seed):
    import torch
    from torch import nn
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    rng=np.random.default_rng(seed)
    sample=x[coords[rng.choice(len(coords),min(5000,len(coords)),replace=False)]].reshape(-1,len(cols))
    mean=np.nan_to_num(np.nanmean(sample,axis=0)).astype(np.float32)
    signed=np.array([k.startswith("d_") for k in cols])
    mean[signed]=0
    sd=np.sqrt(np.nanmean((sample-mean)**2,axis=0))
    sd=np.maximum(.015,np.nan_to_num(sd,nan=1.)).astype(np.float32)
    orientation=np.where(signed,-1.,1.).astype(np.float32)
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoding=nn.Sequential(nn.Linear(len(cols),64),nn.SiLU(),nn.Linear(64,40),nn.SiLU())
            self.output=nn.Sequential(nn.Linear(80,32),nn.SiLU(),nn.Linear(32,1))

        def forward(self,z):
            h=self.encoding(z)
            summary=h.mean(dim=1,keepdim=True).expand_as(h)
            return self.output(torch.cat((h,summary),dim=-1)).squeeze(-1)
    net=Net()
    sign=torch.from_numpy(orientation)
    ix=coords
    features=np.empty((len(ix),SAMPLES,len(cols)),np.float32)
    for i in range(0,len(ix),4096):
        q=ix[i:i+4096]
        features[i:i+len(q)]=np.nan_to_num(np.clip((x[q]-mean)/sd,-6,6))
    features=torch.from_numpy(features)
    label=torch.from_numpy(truth[ix].astype(np.float32))
    local=pseudo[ix].astype(np.float32)
    valid=torch.from_numpy(np.isfinite(local))
    local=torch.from_numpy(np.nan_to_num(local))
    weight=torch.from_numpy(wt[ix].astype(np.float32))
    opt=torch.optim.AdamW(net.parameters(),lr=.0014,weight_decay=.004)
    for epoch in range(7):
        if epoch==4:
            opt.param_groups[0]["lr"]*=.45
        for ids in np.array_split(rng.permutation(len(ix)),max(1,len(ix)//448)):
            q=torch.from_numpy(ids)
            z=features[q]
            pred=.5*(net(z)-net(z*sign))
            avg=pred.mean(dim=1)
            err=avg-label[q]
            bagloss=nn.functional.smooth_l1_loss(avg,label[q],beta=.13,reduction="none")+.15*err.square()
            locloss=nn.functional.smooth_l1_loss(pred,local[q],beta=.16,reduction="none")*valid[q]
            loss=((bagloss+.10*locloss.mean(dim=1))*weight[q]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.5)
            opt.step()
    return mean,sd,orientation,net.eval()


def net_predict(fitted,xf,scale):
    import torch
    mean,sd,orientation,net=fitted
    z=torch.from_numpy(np.nan_to_num(np.clip((xf-mean)/sd,-6,6)))
    with torch.inference_mode():
        d=.5*(net(z)-net(z*torch.from_numpy(orientation))).mean(dim=1).numpy()
    return d*(.025+.975*scale)


def aggregate_train(folder,source,witness,scratch,ids,seed,full=False):
    keys=["id","a_row","b_row","target"]
    files=sorted(folder.glob("*.parquet"))
    cols=[k for k in pq.ParquetFile(files[0]).schema_arrow.names if k not in keys]
    frames,targets=[],[]
    length=0
    for f in files:
        p=pd.read_parquet(f,columns=keys)
        pairs=p.iloc[::SAMPLES][keys[:-1]].reset_index(drop=True)
        name=f.stem+"-swap.parquet"
        s=pd.read_parquet(source/"tables"/name,columns=["a_row","b_row","y_exact"])
        s=s.merge(pd.read_parquet(witness/name,columns=["a_row","b_row","y_set","y_owner"]),
                  on=["a_row","b_row"],validate="one_to_one")
        pairs=pairs.merge(s,on=["a_row","b_row"],how="left",validate="one_to_one")
        frames.append(pairs)
        targets.append(p.target.to_numpy().reshape(-1,SAMPLES))
        length+=len(pairs)
    meta=pd.concat(frames,ignore_index=True)
    pseudo=np.concatenate(targets)
    del frames,targets
    x=np.memmap(scratch/"aggregate.float32",mode="w+",dtype=np.float32,shape=(length,SAMPLES,len(cols)))
    xf=x.reshape(-1,len(cols))
    offset=0
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=4096,columns=cols,use_threads=False):
            arr=batch.to_pandas().to_numpy(dtype=np.float32)
            xf[offset:offset+len(arr)]=arr
            offset+=len(arr)
    x.flush()
    scale=np.array(x[:,0,cols.index("scale")])
    truth=(.38*meta.y_exact.to_numpy()+.42*meta.y_set.to_numpy()+.20*meta.y_owner.to_numpy())/(.025+.975*scale)
    truth=np.clip(truth,-1.5,1.5).astype(np.float32)
    wt=np.clip((1100/meta.id.map(meta.id.value_counts()).to_numpy())**.35,.4,2.4)*(.6+.4*np.sqrt(scale))
    ids=np.array(sorted(ids))
    folds=[(ids,[])] if full else [(ids[t],ids[v]) for t,v in
        GroupKFold(5,shuffle=True,random_state=seed).split(ids,groups=ids)]
    pred=np.zeros(length,np.float32)
    for k,(tr,va) in enumerate(folds,1):
        use=np.flatnonzero(meta.id.isin(tr)&np.isfinite(truth)&(scale>.002))
        rng=np.random.default_rng(8163)
        if len(use)>175000:
            _,first=np.unique(meta.id.to_numpy()[use],return_index=True)
            use=np.sort(np.r_[use[first],rng.choice(np.delete(use,first),175000-len(first),replace=False)])
        model=fit_net(x,use,truth,pseudo,wt,cols,2099)
        if full:
            result=cols,model
            break
        val=np.flatnonzero(meta.id.isin(va))
        for j in range(0,len(val),2048):
            q=val[j:j+2048]
            pred[q]=net_predict(model,x[q],scale[q])
        print("Aggregate-bin fold",k,flush=True)
    if not full:
        result=meta[["id","a_row","b_row"]].assign(local=pred)
    del xf
    x._mmap.close()
    (scratch/"aggregate.float32").unlink()
    return result


def baseline_rows(context,cols):
    xx=np.full((len(context),len(cols)+1),np.nan,np.float32)
    for j,k in enumerate(cols):
        if k.startswith("d_"):
            xx[:,j]=0.
        elif k in ("match","common","strip_overlap"):
            xx[:,j]=1.
        elif k=="pair_scale":
            xx[:,j]=.008
        elif k in ("mode","inventory"):
            xx[:,j]=context[:,j]
    xx[:,-1]=1.
    return xx


def rank_fit(data,train_ids,group,base):
    cols=data.cols
    meta=data.meta
    match=data.x[:,cols.index("match")]
    other=data.x[:,cols.index("m_w_other_base")]+.5*data.x[:,cols.index("d_w_other_base")]
    ok=meta.id.isin(train_ids).to_numpy() & np.isfinite(meta.y_set.to_numpy()) & (match>.25)
    ok&=(other<match+.06)&(data.x[:,cols.index("d_copy"+str(base))]<-.5)
    use=np.flatnonzero(ok)
    rng=np.random.default_rng(5639)
    if len(use)>460000:
        _,first=np.unique(meta.id.to_numpy()[use],return_index=True)
        use=np.sort(np.r_[use[first],rng.choice(np.delete(use,first),460000-len(first),replace=False)])
    gid,first,inv=np.unique(group[use],return_index=True,return_inverse=True)
    n=len(use)
    xx=np.empty((n+len(gid),len(cols)+1),np.float32)
    for i in range(0,n,8192):
        ix=use[i:i+8192]
        xx[i:i+len(ix),:-1]=data.x[ix]
    xx[:n,-1]=0.
    xx[n:]=baseline_rows(xx[first,:-1],cols)
    scale=xx[:n,cols.index("pair_scale")]
    t=(.58*meta.y_set.to_numpy()[use]+.30*meta.y_exact.to_numpy()[use]+.12*meta.y_owner.to_numpy()[use])/(.024+scale**.83)
    edges=[-.18,-.06,-.018,-.003,.003,.018,.06,.18,.42]
    levels=np.r_[np.searchsorted(edges,t),np.full(len(gid),np.searchsorted(edges,0.))]
    groups=np.r_[inv,np.arange(len(gid))]
    order=np.lexsort((rng.random(len(groups)),groups))
    weights=np.clip((950/meta.id.map(meta.id.value_counts()).to_numpy()[use])**.25,.5,2.0)
    w=np.r_[weights,weights[first]]
    params=dict(objective="lambdarank",metric="ndcg",lambdarank_truncation_level=4,
                label_gain=[0,.18,.40,.7,1.,1.5,2.4,4.,6.5,10.],num_leaves=27,min_data_in_leaf=125,
                feature_fraction=.8,max_bin=63,lambda_l2=9.,learning_rate=.044,seed=9623,
                deterministic=True,force_col_wise=True,num_threads=4,verbosity=-1,histogram_pool_size=72)
    return lgb.train(params,lgb.Dataset(xx[order],label=levels[order],weight=w[order],group=np.bincount(groups)),
                     num_boost_round=270)


def rank_predict(model,x,cols):
    xx=np.empty((len(x),len(cols)+1),np.float32)
    xx[:,:-1],xx[:,-1]=x,0.
    s=model.predict(xx,num_threads=4)-model.predict(baseline_rows(x,cols),num_threads=4)
    return (np.tanh(.65*s)*(.024+.29*x[:,cols.index("pair_scale")])).astype(np.float32)


def rank_train(folder,witness,assign,scratch,ids,base,seed,full=False):
    data=ExpertData(folder,witness,scratch,"swap",base,assign)
    if not len(data.meta):
        return None if full else pd.DataFrame()
    group=pd.MultiIndex.from_frame(data.meta[["id","ya","base_c"]]).factorize()[0]
    ids=np.array(sorted(ids))
    folds=[(ids,[])] if full else [(ids[t],ids[v]) for t,v in
        GroupKFold(5,shuffle=True,random_state=seed).split(ids,groups=ids)]
    scores=np.full(len(data.meta),np.nan,np.float32)
    for k,(tr,va) in enumerate(folds,1):
        model=rank_fit(data,tr,group,base)
        if full:
            result=data.cols,model
            break
        iv=np.flatnonzero(data.meta.id.isin(va))
        for start in range(0,len(iv),8192):
            ix=iv[start:start+8192]
            scores[ix]=rank_predict(model,np.ascontiguousarray(data.x[ix]),data.cols)
        print("Ranking fold",k,flush=True)
    if not full:
        result=data.meta[["a_row","b_row"]].assign(rank_score=scores)
    data.close()
    return result


def extra_tables(p,geo,raw,tables,windows,assignment,enhanced_add,need_witness=True):
    output={"witness":{},"assign":{},"gaps":{}}
    base,pool=geo.base,geo.pool
    p=p.sort_values(["ya","src","c"],ignore_index=True)
    # Include short physical witnesses in the common-path comparison. Only
    # the one-to-one assignments require a full 50-observable-point piece.
    key=pd.MultiIndex.from_arrays(raw["key"].T)
    lookup=key.get_indexer(pd.MultiIndex.from_frame(p[["ya","src","c"]]))
    trace=gather(raw["trace"],lookup)
    n_pool=geo.counts[pool]
    groups={k:t.groupby("ya",sort=False).indices for k,t in tables.items() if k in ("swap","add")}
    chunks={}
    for y,ix in p.groupby("ya",sort=False).indices.items():
        sub=p.iloc[ix]
        orig=sub.row.to_numpy()
        row=pd.Index(orig)
        local={}
        for kind,group in groups.items():
            if y in group and (kind=="swap" or enhanced_add):
                m=tables[kind].iloc[group[y]]
                a,b=row.get_indexer(m.a_row),row.get_indexer(m.b_row)
                local[kind]=(a,b,m)
        if not local:
            continue
        weights=TrackWitnesses(sub,trace[ix],base,pool,n_pool)
        removed=local["swap"][1] if "swap" in local else []
        views=AssignmentViews(sub,weights,base,pool,n_pool,removed) if assignment or enhanced_add else None
        for kind,(a,b,m) in local.items():
            if kind=="swap":
                if need_witness:
                    x=weights.features(a,b,b)
                    if windows is not None:
                        owner,sm=identity_targets(windows.get((m.id.iat[0],y)),orig,sub.src.to_numpy(),a,b,base)
                        x["y_owner"],x["y_set"]=owner,sm
                    x["a_row"],x["b_row"]=m.a_row.to_numpy(),m.b_row.to_numpy()
                    chunks.setdefault(("witness","swap"),[]).append(x)
                if assignment:
                    z=views.features(a,b,b)
                    z["a_row"],z["b_row"]=m.a_row.to_numpy(),m.b_row.to_numpy()
                    chunks.setdefault(("assign","swap"),[]).append(z)
                if windows is not None:
                    u,v=rival_pairs(np.arange(len(a)),m.base_c.to_numpy(),m.src.to_numpy(),m.a_row.to_numpy(),y)
                    if len(u):
                        if need_witness:
                            x=weights.features(a[u],a[v],b[u])
                            x["y_owner"],x["y_set"]=owner[u]-owner[v],sm[u]-sm[v]
                            x["a_row"],x["b_row"]=m.a_row.to_numpy()[u],m.a_row.to_numpy()[v]
                            chunks.setdefault(("witness","rival"),[]).append(x)
                        if assignment:
                            z=views.features(a[u],a[v],b[u])
                            z["a_row"],z["b_row"]=m.a_row.to_numpy()[u],m.a_row.to_numpy()[v]
                            chunks.setdefault(("assign","rival"),[]).append(z)
            elif enhanced_add:
                z=views.features(a,b,b)
                z["a_row"],z["b_row"]=m.a_row.to_numpy(),m.b_row.to_numpy()
                own=weights.group[(sub.src.to_numpy()==base)&(sub.n.to_numpy()>=50)]
                sim=weights.full[weights.group[a,None],own]
                z["closest"]=sim.max(axis=1,initial=0)
                z["second"]=np.sort(sim,axis=1)[:,-2] if sim.shape[1]>1 else 0.
                chunks.setdefault(("assign","add"),[]).append(z)
    for (folder,kind),ls in chunks.items():
        output[folder][kind]=pd.concat(ls,ignore_index=True)
    if enhanced_add and "add" in tables:
        m=tables["add"]
        ix=geo.index.get_indexer(pd.MultiIndex.from_frame(m[["ya","src","c"]]))
        gaps=add_gap_columns(geo,ix,gap_features(geo))
        gaps["a_row"]=m.a_row.to_numpy()
        output["gaps"]["add"]=gaps
    return output


def prepare_release(root,folder,assignment,enhanced_add):
    folder.mkdir(parents=True,exist_ok=True)
    base,pool=sources(root)
    wells=pd.read_csv(root/"wells.csv",usecols=["id","mode"],dtype=str).set_index("id")
    with open(root/"windows.pkl","rb") as f:
        windows=pickle.load(f)
    ids=sorted({wid for wid,y in windows})
    shards,profiles=partition(root,folder/"pieces",base)
    for sub in ("tables","witness","assign","gaps","local"):
        (folder/sub).mkdir(exist_ok=True)
    inventory=[]
    for i,(wid,fields) in enumerate(aligned_records(root,set(shards),folder,base+1),1):
        raw=geometry(fields)
        geo=PhysicalWell(raw,base,pool)
        obs=pd.concat([pd.read_parquet(file) for file in shards[wid]],ignore_index=True)
        tables=well_tables(obs,geo,wells.loc[wid,"mode"],profiles,windows)
        extra=extra_tables(obs,geo,raw,tables,windows,assignment,enhanced_add)
        for sub,entries in dict(tables=tables,**extra).items():
            for kind,frame in entries.items():
                frame.to_parquet(folder/sub/(token(wid)+"-"+kind+".parquet"),compression="zstd",index=False)
        if "swap" in tables:
            local=local_frames(obs,raw,tables["swap"],base,pool,profiles,wells.loc[wid,"mode"],windows)
            if local is not None:
                local.to_parquet(folder/"local"/(token(wid)+".parquet"),index=False,compression="zstd")
        inventory.append((wid,int(geo.counts[base]),len(geo.groups),sum(geo.quota.values())))
        if i%25==0 or i==len(shards):
            print(f"Prepared physical and image evidence for {i}/{len(shards)} wells",flush=True)
    pd.DataFrame(inventory,columns=["id","original_count","physical_bands","reserved"]).sort_values("id").to_csv(
        folder/"inventory.csv",index=False)
    return ids


VARIANT = 'localized'


def old_models(data,tr,weight):
    m=data.meta
    ix=choose_rows(m,tr,440000 if data.kind=="swap" else 400000,2701)
    if not len(ix):
        return []
    xx=np.ascontiguousarray(data.x[ix])
    y=m.y_exact.to_numpy()[ix]
    if data.kind=="swap":
        factor=.095+.905*np.sqrt(xx[:,data.cols.index("pair_scale")])
        model=fit_booster(xx,np.clip(y/factor,-2.5,2.5),weight[ix]*np.sqrt(factor),31,280,4091)
        return [(model,"direct")]
    fitted=[]
    for j,(leaves,steps) in enumerate(((19,235),(35,295))):
        w=weight[ix]*np.clip((4/np.maximum(1,m.wcount.to_numpy()[ix]))**(.22+.20*j),.4,2.)
        fitted.append((fit_booster(xx,np.clip(y,-1.5,1.5),w,leaves,steps,731+j),"add"))
    return fitted


def fit_original(folder,root,scratch,ids,seed,full):
    base,pool=sources(root)
    modes=pd.read_csv(root/"wells.csv",usecols=["id","mode"],dtype=str).set_index("id")["mode"]
    physical=pd.read_csv(folder/"inventory.csv",dtype={"id":str}).set_index("id").physical_bands
    ids=np.asarray(sorted(ids))
    folds=[(ids,[])] if full else [(ids[t],ids[v]) for t,v in
        GroupKFold(5,shuffle=True,random_state=seed).split(ids,groups=ids)]
    models,parts={},[]
    for kind in ("swap","add"):
        table=Features(folder,scratch,kind,base)
        if not len(table.meta):
            continue
        weight=training_weights(table.meta,ids,physical,modes)
        values=np.full((len(table.meta),2),np.nan,np.float32)
        for k,(tr,va) in enumerate(folds,1):
            fitted=old_models(table,tr,weight)
            if full:
                models[kind]=table.cols,fitted
            elif fitted:
                ix=np.flatnonzero(table.meta.id.isin(va))
                values[ix]=predict_batches(table,ix,fitted)
            print(f"Base-set {kind} fit {k}/{len(folds)}",flush=True)
        if not full:
            m=table.meta.copy()
            m["scale"]=np.array(table.x[:,table.cols.index("pair_scale")]) if kind=="swap" else 1.
            m["kind"]=kind
            m["pred0"],m["pred1"]=values.T
            parts.append(m)
        table.close()
        del table
        gc.collect()
    return models if full else (pd.concat(parts,ignore_index=True) if parts else pd.DataFrame())


def release_estimates(old,special,missing,ranking,local,base):
    if old.empty:
        return old
    p=old.copy()
    if (p.kind=="swap").any():
        if special is None or special.empty or ranking is None or ranking.empty:
            p=p[p.kind!="swap"].reset_index(drop=True)
        else:
            p=expert_scores(p,special,base,"both")
    if (p.kind=="add").any():
        if missing is None or missing.empty:
            p=p[p.kind!="add"].reset_index(drop=True)
        else:
            p=update_add(p,missing)
    sw=p.kind=="swap"
    if sw.any():
        p["rank_est"]=np.nan
        p.loc[sw,"rank_est"]=ranking.rank_score.to_numpy()
        if local is not None and len(local):
            p=p.merge(local[["a_row","b_row","local"]],on=["a_row","b_row"],how="left",validate="many_to_one")
        else:
            p["local"]=np.nan
        sw=p.kind=="swap"
        v=p.loc[sw,"pred1"].to_numpy().copy()
        rank=p.loc[sw,"rank_est"].to_numpy()
        neural=p.loc[sw,"local"].to_numpy()
        neural=np.where(np.isfinite(neural),neural,v)
        if VARIANT=="localized":
            w=.04+.45*np.exp(-5*p.loc[sw,"scale"].to_numpy())
            out=.12*v+(1-w-.12)*neural+w*rank
        else:
            out=.16*v+.68*neural+.16*rank
        p.loc[sw,"pred1"]=np.where(np.isfinite(v),out,np.nan).astype(np.float32)
    add=p.kind=="add"
    penalty=.12/np.maximum(1,p.loc[add,"wcount"].to_numpy())-.032
    for j in (0,1):
        name="pred"+str(j)
        p.loc[add,name]=(p.loc[add,name].to_numpy()-penalty).astype(np.float32)
    return p


def release_parts(folder,root,scratch,ids,seed,full,locals_folder=None,witness=None,assign=None,gaps=None):
    base,pool=sources(root)
    witness=folder/"witness" if witness is None else witness
    assign=folder/"assign" if assign is None else assign
    gaps=folder/"gaps" if gaps is None else gaps
    locals_folder=folder/"local" if locals_folder is None else locals_folder
    original=fit_original(folder,root,scratch,ids,seed,full)
    comparison=expert_train(folder,witness,root,scratch,ids,seed,full,assign)
    missing=missing_train(folder,assign,gaps,root,scratch,ids,seed,full)
    ranking=rank_train(folder,witness,assign,scratch,ids,base,seed,full)
    neural=aggregate_train(locals_folder,folder,witness,scratch,ids,seed,full)
    return original,comparison,missing,ranking,neural


def extension_matrix(main,added,cols):
    source={}
    for frame in (main,*added):
        for c in frame:
            if c not in source:
                source[c]=frame
    out=np.empty((len(main),len(cols)),np.float32)
    for j,col in enumerate(cols):
        out[:,j]=source[col][col].to_numpy()
    return out


def release_apply(root,scratch,models):
    original,expert,missing,ranking,neural=models
    base,pool=sources(root)
    modes=pd.read_csv(root/"wells.csv",usecols=["id","mode"],dtype=str).set_index("id")["mode"]
    shards,profiles=partition(root,scratch/"target",base)
    output=[]
    for wid,fields in aligned_records(root,set(shards),scratch,base+1):
        raw=geometry(fields)
        geo=PhysicalWell(raw,base,pool)
        if not sum(geo.quota.values()):
            continue
        obs=pd.concat([pd.read_parquet(path) for path in shards[wid]],ignore_index=True)
        mode=modes.loc[wid]
        if mode not in MODES:   # a scan mode never seen in training (4 test wells are 'L'): no edits
            continue
        tables=well_tables(obs,geo,mode,profiles)
        if not tables:
            continue
        extra=extra_tables(obs,geo,raw,tables,None,True,True)
        pieces=[]
        special=added=rr=local=None
        for kind in ("swap","add"):
            if kind not in tables or kind not in original:
                continue
            frame=tables[kind]
            cols,model=original[kind]
            if not model:
                continue
            x=frame[cols].to_numpy(dtype=np.float32)
            m=frame[[c for c in frame if c not in cols]].copy()
            for j,(member,style) in enumerate(model):
                m["pred"+str(j)]=np.concatenate([model_prediction(member,np.ascontiguousarray(x[i:i+6144]),cols,style)
                                                for i in range(0,len(m),6144)]).astype(np.float32)
            if len(model)==1:
                m["pred1"]=m.pred0
            m["scale"]=frame.pair_scale if kind=="swap" else 1.
            m["kind"]=kind
            pieces.append(m)
            if kind=="swap" and expert is not None and ranking is not None:
                ws,assign=extra["witness"]["swap"],extra["assign"]["swap"]
                cols,fit=expert
                xx=extension_matrix(frame,[ws,assign],cols)
                y=np.vstack([expert_predict(fit,xx[i:i+6144],cols) for i in range(0,len(xx),6144)])
                special=m[KEY+["base_c"]].copy()
                for j in range(3):
                    special["expert"+str(j)]=y[:,j]
                for name in ("match","m_w_other_base","d_w_other_base"):
                    special[name]=ws[name]
                special["d_copy"+str(base)]=frame["d_copy"+str(base)]
                rc,rank_model=ranking
                if rc!=cols:
                    raise ValueError("ranking and comparison feature order differs")
                rr=m[["a_row","b_row"]].assign(rank_score=np.concatenate([
                    rank_predict(rank_model,xx[i:i+8192],cols) for i in range(0,len(xx),8192)]))
                if neural is not None:
                    sample=local_frames(obs,raw,frame,base,pool,profiles,mode)
                    if sample is not None:
                        nc,net=neural
                        bx=sample[nc].to_numpy(dtype=np.float32).reshape(-1,SAMPLES,len(nc))
                        scale=bx[:,0,nc.index("scale")]
                        scores=np.concatenate([net_predict(net,bx[i:i+2048],scale[i:i+2048]) for i in range(0,len(bx),2048)])
                        local=sample.iloc[::SAMPLES][["a_row","b_row"]].assign(local=scores).reset_index(drop=True)
            elif kind=="add" and missing is not None:
                cols,fit=missing
                xx=extension_matrix(frame,[extra["assign"]["add"],extra["gaps"]["add"]],cols)
                if fit:
                    y=np.vstack([missing_predict(fit,xx[i:i+6144]) for i in range(0,len(xx),6144)])
                    added=m[KEY].assign(est=y[:,0],sign=y[:,1])
        if pieces:
            pred=release_estimates(pd.concat(pieces,ignore_index=True),special,added,rr,local,base)
            menu=menu_for(pred,base,pool,swap_margin=.002,add_margin=.045,risk=.13)
            output.append(paired_edits(menu,base))
    return pd.concat(output,ignore_index=True) if output else empty_edits()


def configure_torch(scratch):
    location=scratch/"runtime-cache"
    location.mkdir(exist_ok=True)
    for variable in ("TMP","TEMP","TMPDIR","TORCH_HOME","TORCHINDUCTOR_CACHE_DIR","TRITON_CACHE_DIR"):
        os.environ[variable]=str(location)
    tempfile.tempdir=str(location)
    import torch
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)


def release_main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--apply",type=Path)
    parser.add_argument("--seed",type=int,default=73)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    base,pool=sources(args.train)
    with tempfile.TemporaryDirectory(dir=args.out,prefix="curve-fit-") as temp:
        scratch=Path(temp).resolve()
        configure_torch(scratch)
        folder=scratch/"train"
        ids=prepare_release(args.train,folder,True,True)
        full=args.apply is not None
        outcome=release_parts(folder,args.train,scratch,ids,args.seed,full)
        if full:
            if sources(args.apply)!=(base,pool):
                raise ValueError("train and apply source inventories differ")
            edits=release_apply(args.apply,scratch,outcome)
        else:
            original,expert,missing,rank,neural=outcome
            pred=release_estimates(original,expert,missing,rank,neural,base)
            edits=paired_edits(menu_for(pred,base,pool,swap_margin=.002,add_margin=.045,risk=.13),base)
        write_edits(edits,args.out/"edits.parquet")
    print(f"Wrote {len(edits)} paired-format edit rows",flush=True)


if __name__ == "__main__":
    release_main()
