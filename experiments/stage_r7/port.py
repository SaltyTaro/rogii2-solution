"""Six-chain ROGII chooser with a physical-well risk budget.

python port.py --train EXTRACT --out OUT [--seed 191]
python port.py --train EXTRACT --apply TARGET_FREE_EXTRACT --out OUT
"""
import os
import sys
sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "ARROW_NUM_THREADS"):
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
STEP = 4
BINS = WIDTH // STEP
TAU = 4.0
KEY = ["id", "ya"]
MODES = ["RGB", "1", "P", "RGBA"]



import uuid
import warnings
from scipy.spatial import cKDTree
if __name__=="__main__" and "--out" in sys.argv:
    output_root=Path(sys.argv[sys.argv.index("--out")+1]).resolve()
    output_root.mkdir(parents=True,exist_ok=True)
    for variable in ("TMPDIR","TMP","TEMP"):
        os.environ[variable]=str(output_root)
    tempfile.tempdir=str(output_root)
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
warnings.filterwarnings("ignore",category=pd.errors.PerformanceWarning)
R6_PAIRS=((0,1),(0,2),(1,2))



def aligned_records(root, needed, scratch, k):
    """Zip files commonly use the same order. Spool mismatched records by well when needed."""
    csv.field_size_limit(2**31 - 1)
    pending = defaultdict(dict)
    seen = [set() for _ in range(k)]
    with ExitStack() as stack:
        readers = []
        for c in range(k):
            z = stack.enter_context(zipfile.ZipFile(root / f"chain{c}.csv.zip"))
            member, = [name for name in z.namelist() if name.lower().endswith(".csv")]
            f = stack.enter_context(io.TextIOWrapper(z.open(member), encoding="utf-8-sig", newline=""))
            readers.append(csv.DictReader(f))
        for group in itertools.zip_longest(*readers):
            for c, rec in enumerate(group):
                if rec is not None:
                    wid = rec["id"]
                    if wid in seen[c]:
                        raise ValueError(f"duplicate well {wid} in chain {c}")
                    seen[c].add(wid)
            if all(rec is not None for rec in group) and len({rec["id"] for rec in group}) == 1:
                wid = group[0]["id"]
                if wid in needed:
                    yield wid, [rec["curves"] for rec in group]
                continue
            for c, rec in enumerate(group):
                if rec is None or rec["id"] not in needed:
                    continue
                wid = rec["id"]
                files = pending[wid]
                if len(files) == k - 1:
                    curves = [rec["curves"] if j == c else files[j].read_text(encoding="utf-8")
                              for j in range(k)]
                    for path in files.values():
                        path.unlink()
                    del pending[wid]
                    yield wid, curves
                else:
                    digest = hashlib.sha256(wid.encode()).hexdigest()
                    path = scratch / f"{digest}.{c}.json"
                    path.write_text(rec["curves"], encoding="utf-8")
                    files[c] = path
    if pending or any(needed - s for s in seen):
        raise ValueError("a requested well is missing from a chain CSV")


def iter_curves(raw):
    """Decode one curve at a time, so Python point lists never span a whole large well."""
    dec = json.JSONDecoder()
    stripped = raw.strip()
    if not stripped.startswith("["):
        raise ValueError("invalid curve list")
    pos = 1
    while pos < len(stripped):
        while stripped[pos] in " \t\r\n,":
            pos += 1
        if stripped[pos] == "]":
            return
        curve, pos = dec.raw_decode(stripped, pos)
        yield curve


class Piece:
    def __init__(self, curve):
        self.curve = curve
        self.lo = np.full(BINS, np.inf, np.float32)
        self.hi = np.full(BINS, -np.inf, np.float32)
        self.arc = self.travel = self.seam = self.max_run = self.long_part = 0.
        self.top, self.bottom = WIDTH, 0.
        self.npart = self.nvertex = 0

    def add(self, x, y, part_height):
        dx, dy = np.diff(x), np.diff(y)
        dist = np.hypot(dx, dy)
        arc = dist.sum()
        if arc <= 0:
            return
        lo, hi = y.min(), y.max()
        self.arc += arc
        self.travel += np.abs(dx).sum()
        self.seam += dist[(dy == 0) & ((y[:-1] == 0) | (y[:-1] == WIDTH))].sum()
        self.max_run = max(self.max_run, hi - lo)
        self.long_part = max(self.long_part, part_height)
        self.top, self.bottom = min(self.top, lo), max(self.bottom, hi)
        self.npart += 1
        self.nvertex += len(x)
        # The interval spans every vertex in the four-row cell and the
        # interpolated coordinates at its two edges. Flat boundary runs survive.
        bins = np.clip((y / STEP).astype(np.int32), 0, BINS - 1)
        first, last = bins[0], bins[-1]
        grid = np.arange(first, last + 2) * STEP
        edge = np.interp(grid, y, x)
        low, high = np.minimum(edge[:-1], edge[1:]), np.maximum(edge[:-1], edge[1:])
        start = np.r_[0, np.flatnonzero(np.diff(bins)) + 1]
        occupied = bins[start] - first
        low[occupied] = np.minimum(low[occupied], np.minimum.reduceat(x, start))
        high[occupied] = np.maximum(high[occupied], np.maximum.reduceat(x, start))
        sl = slice(first, last + 1)
        np.minimum(self.lo[sl], low, out=self.lo[sl])
        np.maximum(self.hi[sl], high, out=self.hi[sl])


def clip_part(blocks, c, xy):
    """Clip a monotone polyline run to closed scoring windows (including both seam rows)."""
    x, y = xy.T
    if (np.diff(y) < 0).any():
        # The supplied curves run downwards. Preserve the geometry of reverse
        # stretches as separate monotone parts for compatible external inputs.
        turns = np.flatnonzero(np.diff(np.sign(np.diff(y))) != 0) + 1
        for a, b in zip(np.r_[0, turns], np.r_[turns, len(y) - 1]):
            if b > a:
                part = xy[a:b + 1]
                clip_part(blocks, c, part[::-1] if part[-1, 1] < part[0, 1] else part)
        return
    first = max(0, int(np.ceil(y[0] / WIDTH)) - 1)
    last = int(np.floor(y[-1] / WIDTH))
    full_height = y[-1] - y[0]
    for b in range(first, last + 1):
        ya = WIDTH * b
        lo, hi = y.searchsorted(ya, "left"), y.searchsorted(ya + WIDTH, "right")
        xx, yy = x[lo:hi], y[lo:hi]
        if 0 < lo < len(y) and y[lo] > ya:
            xx, yy = np.r_[np.interp(ya, y[lo - 1:lo + 1], x[lo - 1:lo + 1]), xx], np.r_[ya, yy]
        if 0 < hi < len(y) and y[hi - 1] < ya + WIDTH:
            xx = np.r_[xx, np.interp(ya + WIDTH, y[hi - 1:hi + 1], x[hi - 1:hi + 1])]
            yy = np.r_[yy, ya + WIDTH]
        if len(xx) < 2:
            continue
        pieces = blocks[ya]
        if c not in pieces:
            pieces[c] = Piece(c)
        pieces[c].add(xx, yy - ya, full_height)


def chain_blocks(raw):
    blocks = defaultdict(dict)
    for c, curve in enumerate(iter_curves(raw)):
        for present, points in itertools.groupby(curve, key=lambda v: v is not None):
            if present:
                part = np.asarray(list(points), dtype=np.float64)
                if len(part) >= 2:
                    clip_part(blocks, c, part)
    return blocks


class CurvesInBlock:
    def __init__(self, pieces):
        self.items = [p for p in pieces.values() if p.arc >= 49 and np.isfinite(p.lo).any()]
        n = len(self.items)
        self.curve = np.array([p.curve for p in self.items], np.int32)
        self.lo = np.array([p.lo for p in self.items], np.float32).reshape(n, BINS)
        self.hi = np.array([p.hi for p in self.items], np.float32).reshape(n, BINS)
        self.present = np.isfinite(self.lo)
        self.span = np.where(self.present, self.hi - self.lo + 1, 1)
        self.mass = np.where(self.present, self.span + STEP - 1, 0)
        self.total_mass = self.mass.sum(axis=1)
        self.xmin, self.xmax = self.lo.min(axis=1), self.hi.max(axis=1)
        self.props = {}
        self.attributes()

    def attributes(self):
        f = self.props
        seq = self.items
        for name in ("arc", "travel", "seam", "max_run", "top", "bottom", "long_part", "npart", "nvertex"):
            f[name] = np.asarray([getattr(p, name) for p in seq], dtype=np.float32)
        f["arc"] /= WIDTH
        f["rough"] = f.pop("travel") / np.maximum(1, f["arc"] * WIDTH)
        f["vertex_rate"] = f.pop("nvertex") / np.maximum(1, f["arc"] * WIDTH)
        f["seam"] /= np.maximum(1, f["arc"] * WIDTH)
        f["height"] = self.present.mean(axis=1)
        f["short"] = (f["height"] < .16).astype(np.float32)
        f["full"] = (f["height"] > .90).astype(np.float32)
        f["width"] = self.xmax - self.xmin
        f["flat_x"] = (f["width"] < 7).astype(np.float32)
        f["remnant"] = (f["max_run"] < 8).astype(np.float32)
        f["max_run"] /= WIDTH
        f["long_part"] = np.log1p(f["long_part"] / WIDTH)
        f["internal_ends"] = ((f["top"] > 12).astype(np.float32) + (f["bottom"] < WIDTH - 12))
        f["top"] /= WIDTH
        f["bottom"] /= WIDTH
        midpoint = np.zeros_like(self.lo)
        np.add(self.lo, self.hi, out=midpoint, where=self.present)
        mid = midpoint * .5
        nrow = np.maximum(1, self.present.sum(axis=1))
        f["center"] = mid.sum(axis=1) / nrow
        f["xstd"] = np.sqrt(np.where(self.present, (mid - f["center"][:, None]) ** 2, 0).sum(axis=1) / nrow)
        both = self.present[:, 1:] & self.present[:, :-1]
        increments = np.abs(np.diff(mid, axis=1))
        f["steady"] = ((increments < 1) & both).sum(axis=1) / np.maximum(1, both.sum(axis=1))


def coverage(a, b, same=False):
    """Fraction of each directed curve's raster mass within four x pixels in the same four-row cell."""
    na, nb = len(a.items), len(b.items)
    ab, ba = np.zeros((na, nb), np.float32), np.zeros((nb, na), np.float32)
    feasible = (a.xmin[:, None] <= b.xmax + TAU) & (a.xmax[:, None] >= b.xmin - TAU)
    if same:
        feasible = np.triu(feasible, 1)
    rows, cols = np.nonzero(feasible)
    for start in range(0, len(rows), 128):
        ia, ib = rows[start:start + 128], cols[start:start + 128]
        al, ah, bl, bh = a.lo[ia], a.hi[ia], b.lo[ib], b.hi[ib]
        overlap_a = np.maximum(0, np.minimum(ah, bh + TAU) - np.maximum(al, bl - TAU) + 1)
        overlap_b = np.maximum(0, np.minimum(bh, ah + TAU) - np.maximum(bl, al - TAU) + 1)
        ab[ia, ib] = (overlap_a / a.span[ia] * a.mass[ia]).sum(axis=1) / a.total_mass[ia]
        ba[ib, ia] = (overlap_b / b.span[ib] * b.mass[ib]).sum(axis=1) / b.total_mass[ib]
    if same:
        ab += ba
        ba = ab
    return ab, ba


def matching(ab, ba):
    f = 2 * ab * ba.T / np.maximum(1e-12, ab + ba.T)
    rr, cc = linear_sum_assignment(f, maximize=True)
    assigned = np.zeros_like(f)
    assigned[rr, cc] = f[rr, cc]
    return f, assigned


def match_props(ab, ba, f, assigned):
    best = f.max(axis=1, initial=0)
    assigned = assigned.max(axis=1, initial=0)
    first = ab.max(axis=1, initial=0)
    peer = f.argmax(axis=1) if f.shape[1] else np.full(len(f), -1, dtype=int)
    return dict(best=best, assigned=assigned, peer=peer, own=first, back=ba.T.max(axis=1, initial=0),
                second=f.sum(axis=1) - best, diverse=np.minimum(ab.sum(axis=1), 1) - first,
                split=((ba.T > .65) & (ab > .045)).sum(axis=1))


def chain_count(root):
    table = pd.read_csv(root / "chains.csv")
    if list(table.c) != list(range(len(table))) or len(table) < 2:
        raise ValueError("expected consecutive chain indices starting at zero")
    return len(table)


def read_windows(root, k):
    columns = [f"agree_{i}_{j}" for i in range(k) for j in range(k) if i != j]
    columns += [f"{prefix}_{i}" for i in range(k) for prefix in ("npts", "ncurv")]
    w = pd.read_parquet(root / "windows.parquet", columns=KEY + columns).sort_values(KEY, ignore_index=True)
    modes = pd.read_csv(root / "wells.csv", usecols=["id", "mode"], dtype=str)
    if w.duplicated(KEY).any():
        raise ValueError("duplicate window")
    w = w.merge(modes, on="id", how="left", validate="many_to_one")
    if w["mode"].isna().any():
        raise ValueError("well mode missing")
    return w


def read_targets(root, w, k):
    cols = [f"true_{i}" for i in range(k)]
    t = pd.read_parquet(root / "windows.parquet", columns=KEY + cols)
    return w[KEY].merge(t, on=KEY, validate="one_to_one")[cols].to_numpy()


def matched_distance(a, b, m):
    # Equal-weighted rows characterise lateral drift even when both traces
    # fall inside the matching tolerance. A split can have perfect overlap
    # where present but much lower directed coverage.
    n = len(a.curve)
    peer = m["peer"]
    mean, close = np.full(n, 16., np.float32), np.zeros(n, np.float32)
    ix = np.flatnonzero(m["best"] > .01)
    if len(ix):
        jx = peer[ix]
        both = a.present[ix] & b.present[jx]
        dist = np.abs(a.middle[ix] - b.middle[jx])
        cnt = np.maximum(1, both.sum(axis=1))
        mean[ix] = (np.minimum(16., dist) * both).sum(axis=1) / cnt
        close[ix] = ((dist <= 1.5) & both).sum(axis=1) / cnt
    return mean, close


def block_evidence(chains, ya, pieces, summary):
    k = len(chains)
    n = [len(c.curve) for c in chains]
    record = {"ya": ya}
    geom = []
    for i, a in enumerate(chains):
        a.middle = np.zeros_like(a.lo)
        np.add(a.lo, a.hi, out=a.middle, where=a.present)
        a.middle *= .5
        dup, back = coverage(a, a, same=True)
        f, _ = matching(dup, back)
        g = dict(a.props)
        g["duplicate"] = f.max(axis=1, initial=0)
        g["covered"] = dup.max(axis=1, initial=0)
        for lag in (1,8,32):
            valid = a.present[:,lag:] & a.present[:,:-lag]
            dx = np.abs(a.middle[:,lag:]-a.middle[:,:-lag])
            nvalid = np.maximum(1,valid.sum(axis=1))
            g[f"step_{lag}"] = (np.minimum(60.,dx)*valid).sum(axis=1)/nvalid
            g[f"motion_{lag}"] = ((dx>2.) & valid).sum(axis=1)/nvalid
        first = a.present.argmax(axis=1)
        last = BINS-1-a.present[:,::-1].argmax(axis=1)
        g["start_x"] = a.middle[np.arange(n[i]),first]
        g["end_x"] = a.middle[np.arange(n[i]),last]
        g["rank_x"] = np.argsort(np.argsort(g["center"], kind="stable"), kind="stable") / max(1, n[i]-1)
        g["neighbour_x"] = np.full(n[i], 100., np.float32)
        if n[i] > 1:
            sep = np.abs(g["center"][:, None] - g["center"])
            np.fill_diagonal(sep, np.inf)
            g["neighbour_x"] = np.minimum(100., sep.min(axis=1))
        g.update(curve=a.curve, source=np.full(n[i], i), ya=np.full(n[i], ya))
        geom.append(g)
        record[f"active_{i}"] = n[i]
        record[f"rowmass_{i}"] = g["height"].sum()
    for i, j in itertools.combinations(range(k), 2):
        a, b = chains[i], chains[j]
        ab, ba = coverage(a, b)
        f, assigned = matching(ab, ba)
        record[f"pq_{i}_{j}"] = (2 * assigned[assigned >= .5].sum() / (n[i]+n[j])
                                    if n[i]+n[j] else 1.)
        for x, z, m in ((i, j, match_props(ab, ba, f, assigned)), (j, i, match_props(ba, ab, f.T, assigned.T))):
            delta, close = matched_distance(chains[x], chains[z], m)
            for p in ("assigned", "best", "own", "back", "diverse", "second", "split"):
                geom[x][f"{p}_{z}"] = m[p]
            geom[x][f"drift_{z}"] = delta
            geom[x][f"close_{z}"] = close
            peer = np.full(n[x], -1, np.int32)
            ix = m["best"] > .10
            peer[ix] = chains[z].curve[m["peer"][ix]]
            geom[x][f"peer_{z}"] = peer
    for i, g in enumerate(geom):
        for name, val in (("assigned", 1), ("best", 1), ("own", 1), ("back", 1), ("diverse", 0),
                          ("second", 0), ("split", 1), ("drift", 0), ("close", 1)):
            g[f"{name}_{i}"] = np.full(n[i], val, np.float32)
        g[f"peer_{i}"] = g["curve"]
        for name, val in g.items():
            pieces[name].append(np.asarray(val, np.int32 if name in ("ya", "source", "curve")
                                          or name.startswith("peer_") else np.float32))
    summary.append(record)


def trace_context(p, k):
    if p.empty:
        return p
    p = p.sort_values(["source", "curve", "ya"], ignore_index=True)
    source = p.source.to_numpy()
    curve = p.curve.to_numpy()
    ya = p.ya.to_numpy()
    group = np.cumsum(np.r_[True, (source[1:] != source[:-1]) | (curve[1:] != curve[:-1])]) - 1
    h = p.height.to_numpy()
    weight = np.maximum(.05, h)
    mass = np.bincount(group, weight)
    nb = np.bincount(group)
    p["track_height"] = np.log1p(np.bincount(group, h)[group]).astype(np.float32)
    p["track_blocks"] = np.log1p(nb[group]).astype(np.float32)
    # Use physical row offsets, including unlisted blocks in the input curves.
    # A gap in the list of scored windows is never a context feature.
    n = len(p)
    srcs, dests = [], []
    for shift in (1, 2):
        r = np.arange(shift, n)
        l = r-shift
        ok = (group[r] == group[l]) & (ya[r]-ya[l] <= 2*WIDTH)
        srcs.extend((l[ok], r[ok]))
        dests.extend((r[ok], l[ok]))
    src, dest = np.concatenate(srcs), np.concatenate(dests)
    near_weight = np.bincount(dest, weight[src], minlength=n)
    p["adjacent"] = np.bincount(dest[np.abs(ya[dest]-ya[src]) == WIDTH], minlength=n).astype(np.float32)
    for j in range(k):
        best = p[f"best_{j}"].to_numpy()
        peer = p[f"peer_{j}"].to_numpy()
        p[f"track_{j}"] = (np.bincount(group, weight*best)[group] / mass[group]).astype(np.float32)
        nearby = np.bincount(dest, weight[src]*best[src], minlength=n)
        p[f"near_{j}"] = np.divide(nearby, near_weight, out=np.full(n,.5), where=near_weight>0).astype(np.float32)
        same = (peer[dest] != -1) & (peer[src] == peer[dest])
        common = np.bincount(dest, weight[src]*same, minlength=n)
        p[f"stable_{j}"] = np.divide(common, near_weight, out=np.full(n,.5), where=near_weight>0).astype(np.float32)
    return p


def spatial_context(p,k):
    if p.empty:
        return p
    x = p.center.to_numpy()
    low,high = np.quantile(x,[.01,.99])
    normalized = (x-low)/max(32.,high-low)
    p["well_x"] = normalized.astype(np.float32)
    p["well_edge"] = np.minimum(normalized,1-normalized).astype(np.float32)
    xpos = np.clip((normalized*39).astype(int),0,39)
    chain = p.source.to_numpy()
    h = p.height.to_numpy()
    for j in range(k):
        select = chain==j
        hist = np.bincount(xpos[select],weights=h[select],minlength=40)
        smooth = np.convolve(hist,np.array([1.,2.,3.,2.,1.])/9,mode="same")
        p[f"lane_{j}"] = (smooth[xpos]/max(1e-4,hist.sum()/40)).astype(np.float32)
    ends = [(p.top.to_numpy(),p.start_x.to_numpy()),(1-p.bottom.to_numpy(),p.end_x.to_numpy())]
    blocks = p.groupby("ya",sort=False).indices
    continuation = np.zeros((len(p),k),np.float32)
    best = np.zeros_like(continuation)
    weight = np.zeros(len(p),np.float32)
    for y,rows in blocks.items():
        for side,dy in enumerate((-WIDTH,WIDTH)):
            next_rows = blocks.get(y+dy)
            if next_rows is None:
                continue
            a = rows[ends[side][0][rows]<.18]
            b = next_rows[ends[1-side][0][next_rows]<.18]
            if not len(a):
                continue
            w = np.exp(-ends[side][0][a]*9)
            weight[a] += w
            if not len(b):
                continue
            sep = np.abs(ends[side][1][a,None]-ends[1-side][1][b])
            gap = ends[1-side][0][b]
            close = np.exp(-sep/(5+24*(ends[side][0][a,None]+gap)))*np.exp(-9*gap)
            for j in np.unique(chain[b]):
                value = close[:,chain[b]==j].max(axis=1)
                continuation[a,j] += w*value
                best[a,j] = np.maximum(best[a,j],value)
    p["seam_opportunity"] = weight
    for j in range(k):
        p[f"bridge_{j}"] = np.divide(continuation[:,j],weight,out=np.full(len(p),.5,np.float32),where=weight>0)
        p[f"bridge_best_{j}"] = np.where(weight>0,best[:,j],.5)
    return p


def block_context(records):
    s = pd.DataFrame(records).set_index("ya")
    active = s.filter(regex="^active_").to_numpy()
    denom = np.maximum(1., active.mean(axis=1))
    local = {}
    for col in s:
        if col.startswith("active_"):
            local["share_"+col] = s[col].to_numpy() / denom
        elif col.startswith("pq_"):
            local[col] = s[col].to_numpy()
    local = pd.DataFrame(local, index=s.index)
    # Well averages only use blocks with observable curve activity.
    valid = active.max(axis=1) > 0
    mean = local.loc[valid].mean().fillna(0.)
    near = sum(local.reindex(s.index+d*WIDTH).fillna(0.).to_numpy() for d in (-2,-1,1,2))
    near_n = sum(s.index.isin(s.index+d*WIDTH).astype(np.int32) for d in (-2,-1,1,2))
    near = np.divide(near, near_n[:,None], out=local.to_numpy(copy=True), where=near_n[:,None]>0)
    return pd.concat([s, pd.DataFrame(near,index=s.index,columns="near_"+local.columns),
                      pd.DataFrame(np.broadcast_to(mean,(len(s),len(mean))),index=s.index,
                                   columns="well_"+local.columns)], axis=1).astype(np.float32)


def inventory_context(s,k):
    # Each block is described relative to the vertical inventory in nearby
    # physical blocks. Missing geometric blocks supply no candidate counts.
    y = s.index.to_numpy()
    raw = s[[f"active_{i}" for i in range(k)]+[f"rowmass_{i}" for i in range(k)]].to_numpy(np.float32)
    active = raw[:,:k].max(axis=1)>0
    result = {}
    for name,values in (("count",raw[:,:k]),("height",raw[:,k:])):
        local = np.median(values,axis=1)
        den = np.maximum(1.,local)
        population = values[active]
        if not len(population):
            population = np.zeros((1,k),np.float32)
        for q in (.25,.5,.75):
            prior = np.quantile(population,q,axis=0)
            for i in range(k):
                result[f"inv_{name}_well{int(q*100)}_{i}"] = (prior[i]-values[:,i])/den
        for radius in (2,6):
            slab = np.full((len(s),2*radius,k),np.nan,np.float32)
            for h,off in enumerate([i for i in range(-radius,radius+1) if i]):
                ix = s.index.get_indexer(y+off*WIDTH)
                ok = ix>=0
                ok[ok] &= active[ix[ok]]
                slab[ok,h] = values[ix[ok]]
            # Use the current geometric count when no neighbouring blocks exist.
            missing = ~np.isfinite(slab[:,:,0]).any(axis=1)
            slab[missing,0] = values[missing]
            median = np.nanmedian(slab,axis=1)
            spread = np.nanmedian(np.abs(slab-median[:,None,:]),axis=1)
            for i in range(k):
                result[f"inv_{name}_local{radius}_{i}"] = (median[:,i]-values[:,i])/den
                result[f"inv_{name}_spread{radius}_{i}"] = spread[:,i]/den
            typical = np.median(median,axis=1)
            for i in range(k):
                result[f"inv_{name}_excess{radius}_{i}"] = (values[:,i]-typical)/den
    return pd.DataFrame(result,index=s.index,dtype=np.float32)


def geometry_one(raw, requested, full=False):
    source = [chain_blocks(c) for c in raw]
    # Context has a fixed universe given by the geometries. Adding an empty
    # application window must not affect any other prediction.
    source_y = sorted(set().union(*(set(x) for x in source)))
    pieces, summary = defaultdict(list), []
    for ya in source_y:
        block_evidence([CurvesInBlock(s.pop(ya, {})) for s in source], ya, pieces, summary)
    k = len(raw)
    if summary:
        p = spatial_context(trace_context(pd.DataFrame({name: np.concatenate(v) for name, v in pieces.items()}), k),k)
        s = block_context(summary)
    else:
        block_evidence([CurvesInBlock({}) for _ in raw], 0, pieces, summary)
        p = trace_context(pd.DataFrame({name: np.concatenate(v) for name, v in pieces.items()}), k)
        s = block_context(summary).iloc[:0]
    if full:
        return p, s.rename_axis("ya").reset_index()
    s = s.reindex(requested)
    for name in s:
        s[name] = s[name].fillna(1. if "pq_" in name else 0.)
    return p[p.ya.isin(requested)].reset_index(drop=True), s.rename_axis("ya").reset_index()


def families(root):
    return pd.read_csv(root / "chains.csv").chain.str.endswith("-split").to_numpy()


def index_pieces(w, p):
    if not len(p):
        return np.empty(0, np.int32)
    index = pd.MultiIndex.from_frame(w[KEY]).get_indexer(pd.MultiIndex.from_frame(p[KEY]))
    if (index < 0).any():
        raise ValueError("piece outside the requested windows")
    return index.astype(np.int32)


def family_support(table, field, witnesses, default=.5):
    if not len(witnesses):
        empty = np.full(len(table), default, np.float32)
        return empty, empty
    v = table[[f"{field}_{q}" for q in witnesses]].to_numpy(np.float32)
    return v.max(axis=1), v.mean(axis=1)


def direction(p, ix, nw, i, j, dec, denom):
    def total(v):
        return np.bincount(ix, weights=v, minlength=nw).astype(np.float32)
    if not len(p):
        # Supply the same column set even when every trajectory is empty.
        p = empty_pieces(len(dec))
    a = p[f"assigned_{j}"].to_numpy()
    best = p[f"best_{j}"].to_numpy()
    loss = 1 - np.where(a >= .5, a, 0.)
    orphan = (best < .5).astype(np.float32)
    mass = total(loss)
    output = {"loss": mass/denom, "orphan": total(orphan)/denom,
              "collision": total(best-a)/denom,
              "split": total(p[f"split_{j}"].to_numpy() > 1)/denom,
              "covered_unmatched": total(orphan*p[f"own_{j}"].to_numpy())/denom,
              "fragment": total(orphan*p[f"back_{j}"].to_numpy())/denom}
    other = [x for x in range(len(dec)) if x not in (i,j)]
    family_votes = []
    for name, group in (("pipe", [q for q in other if not dec[q]]), ("decode", [q for q in other if dec[q]])):
        support, average = family_support(p, "assigned", group)
        track, _ = family_support(p, "track", group)
        near, _ = family_support(p, "near", group)
        stable, _ = family_support(p, "stable", group)
        own, _ = family_support(p, "own", group)
        family_votes.append(support)
        for prefix, obs in (("supported", support), ("average", average), ("persists", track),
                            ("near", near), ("same_peer", stable), ("directed", own)):
            output[name+"_"+prefix] = total(loss*obs)/denom
        output[name+"_full_orphan"] = total(orphan*support*p.height.to_numpy())/denom
    cross = np.minimum(*family_votes)
    output["both_support"] = total(loss * cross)/denom
    output["neither_support"] = total(loss*(1-np.maximum(*family_votes)))/denom
    for q in range(len(dec)):
        support = p[f"assigned_{q}"].to_numpy()
        output[f"vote{q}"] = total(loss*support)/denom
    for name in ("height","arc","long_part","short","flat_x","xstd","rough","vertex_rate","steady","seam",
                 "remnant","internal_ends","neighbour_x","rank_x","duplicate","covered","track_height",
                 "adjacent",f"drift_{j}",f"close_{j}",f"near_{j}",f"stable_{j}"):
        stem = name.rsplit("_",1)[0] if name.endswith("_"+str(j)) else name
        output["disputed_"+stem] = total(loss*p[name].to_numpy()) / (.15+mass)
    output["other_track"] = total(loss*p[f"track_{j}"].to_numpy()) / denom
    output["short_unconfirmed"] = total(loss*p.short.to_numpy()*(1-cross))/denom
    return output


def empty_pieces(k):
    # Real column definitions, including those that require at least one
    # trajectory to compute. Used for target-free wells with empty candidates.
    bag, records = defaultdict(list), []
    block_evidence([CurvesInBlock({}) for _ in range(k)], 0, bag, records)
    cols = {n: np.concatenate(v) for n,v in bag.items()}
    for name in ("track_height","track_blocks","adjacent","well_x","well_edge","seam_opportunity"):
        cols[name] = np.empty(0,np.float32)
    for i in range(k):
        for name in ("track","near","stable","lane","bridge","bridge_best"):
            cols[f"{name}_{i}"] = np.empty(0,np.float32)
    return pd.DataFrame(cols)


class PairData:
    def __init__(self, w, p, s, dec):
        self.windows = w
        self.dec = dec
        k, nw = len(dec), len(w)
        self.pairs = list(itertools.combinations(range(k),2))
        s = w[KEY].merge(s, on=KEY, how="left", validate="one_to_one")
        if s["active_0"].isna().any():
            raise ValueError("missing block geometry")
        active = s[[f"active_{i}" for i in range(k)]].to_numpy(np.float32)
        self.active = active
        points = w[[f"npts_{i}" for i in range(k)]].to_numpy(np.float32)
        count = w[[f"ncurv_{i}" for i in range(k)]].to_numpy(np.float32)
        def exact(i,j):
            return .5*(w[f"agree_{i}_{j}"].to_numpy()+w[f"agree_{j}_{i}"].to_numpy()) if i!=j else np.ones(nw)
        def geom(prefix,i,j):
            a,b = sorted((i,j))
            return s[f"{prefix}pq_{a}_{b}"].to_numpy() if i!=j else np.ones(nw)
        ix = index_pieces(w,p)
        self.pix = ix
        self.exact0 = np.stack([exact(0,j) for j in range(k)],axis=1)
        self.x = None
        self.scale = np.empty((nw,len(self.pairs)),np.float32)
        self.locs = [np.flatnonzero(p.source.to_numpy() == i) for i in range(k)] if len(p) else [ix]*k
        by_source = [p.iloc[rr] if len(rr) else empty_pieces(k) for rr in self.locs]
        for e,(i,j) in enumerate(self.pairs):
            mean = (active[:,i]+active[:,j])*.5
            den = np.maximum(1.,mean)
            dij = 1-exact(i,j)
            dapprox = 1-geom("",i,j)
            scale = np.clip(.013 + .72*dij + .28*dapprox,.013,1.)
            self.scale[:,e] = scale
            f = dict(mode_bits=(w["mode"]=="1"), mode_palette=(w["mode"]=="P"), mode_alpha=(w["mode"]=="RGBA"),
                     recipe_a=i, recipe_b=j, decoder_a=dec[i], decoder_b=dec[j], disagree=dij,
                     raster_disagree=dapprox, count_mean=mean, active_delta=(active[:,j]-active[:,i])/den,
                     points_delta=np.log1p(points[:,j])-np.log1p(points[:,i]),
                     vertices_a=points[:,i]/np.maximum(1,active[:,i]), vertices_b=points[:,j]/np.maximum(1,active[:,j]),
                     curves_delta=(count[:,j]-count[:,i])/den,
                     curves_a=count[:,i]/den, curves_b=count[:,j]/den,
                     raster_scale=mean*dapprox, near_agree=geom("near_",i,j), well_agree=geom("well_",i,j),
                     near_count_delta=s[f"near_share_active_{j}"]-s[f"near_share_active_{i}"],
                     well_count_delta=s[f"well_share_active_{j}"]-s[f"well_share_active_{i}"],
                     directed_diff=w[f"agree_{i}_{j}"]-w[f"agree_{j}_{i}"],
                     rowmass_delta=(s[f"rowmass_{j}"]-s[f"rowmass_{i}"])/den)
            for q in range(k):
                f[f"agree_a_{q}"] = exact(i,q)
                f[f"vote_delta_{q}"] = (exact(j,q)-exact(i,q))/scale
                f[f"near_delta_{q}"] = geom("near_",j,q)-geom("near_",i,q)
                f[f"well_delta_{q}"] = geom("well_",j,q)-geom("well_",i,q)
            a = direction(by_source[i],ix[self.locs[i]],nw,i,j,dec,den)
            b = direction(by_source[j],ix[self.locs[j]],nw,j,i,dec,den)
            for name in a:
                f["a_"+name] = a[name]
                f["delta_"+name] = b[name]-a[name]
            if self.x is None:
                self.columns = sorted(f)
                self.x = np.empty((nw,len(self.pairs),len(self.columns)),np.float32)
            for col,name in enumerate(self.columns):
                self.x[:,e,col] = f[name]


def well_weights(w):
    size = w.groupby("id",sort=False)["ya"].transform("size").to_numpy()
    return np.clip(np.sqrt(32/size),.5,2.5)


def pair_margins(y, pairs):
    return np.column_stack([y[:,j]-y[:,i] for i,j in pairs])


def reconcile(margins, scales, pairs, k):
    # Weighted least squares with chain zero as the reference. Equivalently
    # solve the reduced graph Laplacian independently in every window.
    design = np.zeros((len(pairs),k-1))
    for e,(i,j) in enumerate(pairs):
        if i:
            design[e,i-1] = -1
        design[e,j-1] = 1
    precision = 1/np.maximum(.012,scales.astype(np.float64))**2
    lhs = (precision @ (design[:,:,None]*design[:,None,:]).reshape(len(pairs),-1)).reshape(-1,k-1,k-1)
    rhs = (precision*margins) @ design
    return np.column_stack([np.zeros(len(margins)),np.linalg.solve(lhs,rhs[:,:,None])[:,:,0]])


def adjusted(samples, risk=.75):
    return np.mean(samples,axis=0) - risk*np.std(samples,axis=0)


def projected(samples,data,rows):
    return np.stack([reconcile(m,data.scale[rows],data.pairs,len(data.dec)) for m in samples])


def support_budget(train, hold):
    counts = train.groupby("mode").id.nunique()
    return np.clip(.10*np.sqrt(hold["mode"].map(counts).fillna(0).to_numpy()/25),.10,.25)


def r6_compare_block(chains):
    pairs = {}
    for i, j in R6_PAIRS:
        ab, ba = coverage(chains[i], chains[j])
        f, assigned = matching(ab, ba)
        pairs[i, j] = match_props(ab, ba, f, assigned)
        pairs[j, i] = match_props(ba, ab, f.T, assigned.T)
    for a in chains:
        dup, back = coverage(a, a, same=True)
        f, _ = matching(dup, back)
        a.props["duplicate"] = f.max(axis=1, initial=0)
        a.props["covered"] = dup.max(axis=1, initial=0)

    return pairs


def r6_add_context(blocks):
    for i in range(3):
        by_curve = defaultdict(list)
        for ya, (chains, pairs) in blocks.items():
            a = chains[i]
            for name in ("track_blocks", "adjacent", "track_height"):
                a.props[name] = np.zeros(len(a.items), np.float32)
            for j in range(3):
                if i != j:
                    for name in ("track_match", "adj_match"):
                        pairs[i, j][name] = np.zeros(len(a.items), np.float32)
            for r, curve in enumerate(a.curve):
                by_curve[curve].append((ya, r))
        for track in by_curve.values():
            keys = [ya for ya, _ in track]
            height = np.array([blocks[y][0][i].props["height"][r] for y, r in track])
            size = np.maximum(.05, height)
            for t, (y, r) in enumerate(track):
                p = blocks[y][0][i].props
                p["track_blocks"][r] = np.log1p(len(track))
                p["track_height"][r] = np.log1p(height.sum())
                p["adjacent"][r] = (t > 0 and keys[t-1] == y-WIDTH) + int(t+1 < len(keys) and keys[t+1] == y+WIDTH)
            for j in range(3):
                if i == j:
                    continue
                matched = np.array([blocks[y][1][i, j]["best"][r] for y, r in track])
                track_mean = np.average(matched, weights=size)
                for t, (y, r) in enumerate(track):
                    lo, hi = np.searchsorted(keys, [y-2*WIDTH, y+2*WIDTH+1])
                    weight = size[lo:hi].sum() - size[t]
                    near = (np.dot(matched[lo:hi], size[lo:hi]) - matched[t]*size[t]) / max(weight, 1e-8)
                    attr = blocks[y][1][i, j]
                    attr["track_match"][r] = track_mean
                    attr["adj_match"][r] = near if weight > 1e-5 else .5


def r6_summarize_block(chains, pairs):
    result = {}
    counts = [len(a.items) for a in chains]
    norm = max(1., np.mean(counts))
    for i, a in enumerate(chains):
        p = a.props
        result[f"active__{i}"] = counts[i]
        for name in ("height", "arc", "seam", "short", "remnant", "duplicate", "covered", "internal_ends",
                     "track_height", "adjacent", "flat_x"):
            result[f"sum_{name}__{i}"] = p[name].sum() / norm
        q, r = [k for k in range(3) if k != i]
        solitary = (1 - pairs[i, q]["best"]) * (1 - pairs[i, r]["best"])
        result[f"solitary__{i}"] = solitary.sum() / norm
        for j in range(3):
            if i == j:
                continue
            k = 3 - i - j
            pair, third = pairs[i, j], pairs[i, k]
            best, assigned = pair["best"], pair["assigned"]
            # An F below .5 cannot earn a matched instance in the metric.
            loss = 1 - np.where(assigned >= .5, assigned, 0)
            orphan = (best < .5).astype(np.float32)
            total = loss.sum()
            attr = dict(loss=total, orphan=orphan.sum(), soft=(1 - best).sum(),
                        split=(pair["split"] > 1).sum(), divided=pair["diverse"].sum(),
                        collision=(best - assigned).sum(), second=pair["second"].sum(),
                        covered_extra=np.dot(orphan, pair["own"]), covered_back=np.dot(orphan, pair["back"]),
                        vote=np.dot(loss, third["assigned"]), exclusive=np.dot(loss, 1 - third["best"]),
                        trackvote=np.dot(loss, pair["track_match"]), nearvote=np.dot(loss, pair["adj_match"]),
                        other_trackvote=np.dot(loss, third["track_match"]),
                        other_nearvote=np.dot(loss, third["adj_match"]))
            for name, v in attr.items():
                result[f"{name}__{i}{j}"] = v / norm
            for name, value in pair.items():
                if name.startswith("row_"):
                    result[f"{name}__{i}{j}"] = value.sum() / norm
            # Descriptions pertain specifically to the curves on which the two
            # recipes differ. A small stabilizer shrinks nearly identical pairs.
            denom = .15 + total
            for name in ("height", "arc", "short", "full", "width", "xstd", "flat_x", "seam", "remnant",
                         "rough", "steady", "vertex_rate", "internal_ends", "long_part", "npart", "edge",
                         "duplicate", "covered", "adjacent", "track_height"):
                result[f"disputed_{name}__{i}{j}"] = np.dot(loss, p[name]) / denom
    return result


def r6_dispute_events(blocks, requested):
    columns = defaultdict(list)
    for ya in requested:
        chains, pairs = blocks[ya]
        norm = max(1., np.mean([len(a.curve) for a in chains]))
        for pair_id, (a, b) in enumerate(R6_PAIRS):
            for i, j in ((a, b), (b, a)):
                k = 3 - i - j
                pair, third = pairs[i, j], pairs[i, k]
                loss = 1 - np.where(pair["assigned"] >= .5, pair["assigned"], 0)
                keep = np.flatnonzero(loss > .002)
                if not len(keep):
                    continue
                n = len(keep)
                columns["ya"].append(np.full(n, ya, np.int32))
                columns["pair"].append(np.full(n, pair_id, np.int8))
                columns["source"].append(np.full(n, i, np.int8))
                columns["other"].append(np.full(n, j, np.int8))
                columns["coefficient"].append(((1 if i == b else -1) * loss[keep] / norm).astype(np.float32))
                columns["count_mean"].append(np.full(n, norm, np.float32))
                columns["relative_count"].append(np.full(n, (len(chains[i].curve)-len(chains[j].curve))/norm,
                                                         np.float32))
                for name in ("arc", "rough", "vertex_rate", "seam", "height", "width", "xstd", "steady", "edge",
                             "npart", "max_run", "internal_ends", "long_part", "track_height", "track_blocks",
                             "adjacent", "duplicate", "covered"):
                    columns[name].append(chains[i].props[name][keep].astype(np.float32))
                for prefix, match in (("other_", pair), ("witness_", third)):
                    for key in ("assigned", "best", "own", "back", "diverse", "second", "split", "track_match",
                                "adj_match"):
                        columns[prefix+key].append(match[key][keep].astype(np.float32))
                    for key, value in match.items():
                        if key.startswith("row_"):
                            columns[prefix+key].append(value[keep])
                peer = pair["peer"][keep]
                ok = pair["best"][keep] > .02
                for name in ("height", "width", "rough", "duplicate", "track_height"):
                    delta = np.full(n, np.nan, np.float32)
                    delta[ok] = chains[i].props[name][keep[ok]] - chains[j].props[name][peer[ok]]
                    columns["peer_diff_"+name].append(delta)
    return pd.DataFrame({name: np.concatenate(vals) for name, vals in columns.items()})


def r6_geometry_for_well(raw, requested):
    source = [chain_blocks(s) for s in raw]
    all_y = sorted(set.union(set(requested), *(set(s) for s in source)))
    xmin, xmax = np.inf, -np.inf
    blocks = {}
    for ya in all_y:
        curves = [CurvesInBlock(s.pop(ya, {})) for s in source]
        for a in curves:
            xmin = min(xmin, a.xmin.min(initial=np.inf))
            xmax = max(xmax, a.xmax.max(initial=-np.inf))
        pairs = r6_compare_block(curves)
        for a in curves:
            a.items = a.curve
            del a.lo, a.hi, a.span, a.mass, a.present, a.total_mass
        blocks[ya] = (curves, pairs)
    for curves, _ in blocks.values():
        for a in curves:
            center = (a.props["center"] - xmin) / max(1, xmax - xmin)
            a.props["edge"] = np.minimum(center, 1-center)
    r6_add_context(blocks)
    frame = pd.DataFrame([r6_summarize_block(*blocks[y]) for y in requested],
                         index=requested, dtype=np.float32).rename_axis("ya").reset_index()
    return frame, r6_dispute_events(blocks, requested)


def r6_relative_features(w, geom=None, pairs=R6_PAIRS):
    pts = [w[f"npts_{i}"].to_numpy() for i in range(3)]
    counts = [w[f"ncurv_{i}"].to_numpy() for i in range(3)]
    avg_count = np.mean(counts, axis=0)
    den = np.maximum(1, avg_count)
    d = {(i, j): 1 - .5 * (w[f"agree_{i}_{j}"] + w[f"agree_{j}_{i}"]).to_numpy()
         for i in range(3) for j in range(3) if i != j}
    common = {f"mode_{mode}": (w["mode"] == mode).to_numpy() for mode in MODES}
    common["count_mean"] = avg_count
    features, scales = [], []
    for i, j in pairs:
        k = 3 - i - j
        f = dict(common)
        f.update(i_recipe=np.full(len(w), i), j_recipe=np.full(len(w), j))
        for pos, c, other in (("base", i, j), ("option", j, i), ("witness", k, i)):
            f[pos + "_count"] = counts[c]
            f[pos + "_points_per_curve"] = pts[c] / np.maximum(1, counts[c])
            f[pos + "_points_share"] = pts[c] / np.maximum(1, pts[i] + pts[j] + pts[k])
            f[pos + "_relative_count"] = (counts[c] - counts[other]) / den
        f["vertex_logratio"] = np.log1p(pts[j]) - np.log1p(pts[i])
        f["delta_count"] = counts[j] - counts[i]
        f["disagree"] = d[i, j]
        f["base_to_witness"] = d[i, k]
        f["option_to_witness"] = d[j, k]
        f["witness_advantage"] = d[i, k] - d[j, k]
        f["witness_fraction"] = (d[i, k] - d[j, k]) / (.01 + d[i, j])
        f["disagree_count"] = d[i, j] * den
        if geom is not None:
            r6_add_geometry(f, geom, i, j, k)
        features.append(pd.DataFrame(f, columns=sorted(f), dtype="float32"))
        scales.append(np.clip(.012 + d[i, j], .012, 1))
    return features, np.column_stack(scales)


def r6_add_geometry(f, geom, i, j, k):
    # Column suffixes encode chain identities. Remap them so a common model can
    # learn a property such as excess unsupported length in any candidate.
    for name, values in geom.items():
        if name in KEY:
            continue
        stem, sep, role = name.rpartition("__")
        if not sep:
            f[name] = values
        elif role == str(i):
            f["a_" + stem] = values
            f["diff_" + stem] = geom[stem + "__" + str(j)] - values
        elif role == str(j):
            f["b_" + stem] = values
        elif role == str(k):
            f["w_" + stem] = values
        elif role == f"{i}{j}":
            f["ab_" + stem] = values
            f["pairdiff_" + stem] = geom[stem + "__" + f"{j}{i}"] - values
        elif role == f"{j}{i}":
            f["ba_" + stem] = values
        elif role == f"{i}{k}":
            f["aw_" + stem] = values
            f["wdiff_" + stem] = geom[stem + "__" + f"{j}{k}"] - values
        elif role == f"{j}{k}":
            f["bw_" + stem] = values


def r6_fit_window_model(train_x, train_y, weights, member):
    leaves, minimum, iterations, shrinkage = [(12, 85, 180, .045), (22, 100, 160, .04),
                                                (8, 65, 220, .05)][member]
    seed = 451 + member * 573
    params = dict(objective="regression", num_leaves=leaves, min_data_in_leaf=minimum,
                  learning_rate=shrinkage, lambda_l2=4, feature_fraction=.78, bagging_fraction=.86,
                  bagging_freq=3, max_bin=63, num_threads=4, verbosity=-1, seed=seed,
                  deterministic=True, force_col_wise=True, histogram_pool_size=72)
    train = lgb.Dataset(train_x, label=train_y, weight=weights / weights.mean(), params={"max_bin": 63})
    model = lgb.train(params, train, num_boost_round=iterations)
    return model


def r6_prepare_events(e, w):
    ix = pd.MultiIndex.from_frame(w[KEY]).get_indexer(pd.MultiIndex.from_frame(e[KEY]))
    if (ix < 0).any():
        raise ValueError("unknown event window")
    group = (ix * 3 + e.pair.to_numpy()).astype(np.int32)
    raw_coeff = e.coefficient.to_numpy(dtype=np.float64)
    counts = np.bincount(group, weights=np.abs(raw_coeff), minlength=len(w)*3)
    observed = np.column_stack([1 - w[f"agree_{i}_{j}"].to_numpy() for i, j in R6_PAIRS])
    scale = np.clip(.012 + .5 * observed + .25 * counts.reshape(-1,3), .012, 1)
    p = e.pair.to_numpy()
    q = e.source.to_numpy()
    other = e.other.to_numpy()
    witness = 3 - q - other
    f = e.drop(columns=KEY + ["coefficient", "pair"]).astype(np.float32)
    for mode in MODES:
        f["mode_" + mode] = (w["mode"].to_numpy()[ix] == mode).astype(np.float32)
    f["difference"] = observed[ix,p]
    npts = w[[f"npts_{c}" for c in range(3)]].to_numpy()
    f["point_ratio"] = (np.log1p(npts[ix,q]) - np.log1p(npts[ix,other])).astype(np.float32)
    f["witness_point_ratio"] = (np.log1p(npts[ix,q])-np.log1p(npts[ix,witness])).astype(np.float32)
    f["disputed_share"] = (np.abs(raw_coeff) / np.maximum(.0001, counts[group])).astype(np.float32)
    return f, group, raw_coeff, scale


def r6_fit_event_model(x, group, coeff, target, weights, params, iterations):
    n_groups = len(target)
    mass = np.bincount(group, weights=np.abs(coeff), minlength=n_groups)
    # Diagonal upper bound on the Hessian of the squared residual of a SUM of
    # signed curve predictions. It respects cancellation of opposite edits.
    hessian = (weights[group] * np.abs(coeff) * mass[group]).astype(np.float32)
    grad_weight = weights[group] * coeff
    def objective(pred, unused_data):
        total = np.bincount(group, weights=coeff * pred, minlength=n_groups)
        gradient = ((total - target)[group] * grad_weight).astype(np.float32)
        return gradient, hessian

    train = lgb.Dataset(x, label=np.zeros(len(x), np.float32), params={"max_bin": 63})
    model = lgb.train(dict(params, objective=objective), train, num_boost_round=iterations)
    return model


class r6_Features:
    def __init__(self, windows, geometry, events):
        self.windows = windows
        joined = windows[KEY].merge(geometry, on=KEY, how="left", validate="one_to_one", indicator=True)
        if not (joined.pop("_merge") == "both").all():
            raise ValueError("missing curve features")
        self.active = joined[[f"active__{i}" for i in range(3)]].to_numpy() > 0
        # The aggregate model uses the current block. The curve model also sees
        # the support along the same trajectory outside that block.
        outside = ("well_", "near_", "long_part", "adjacent", "track", "nearvote", "_edge")
        block = {name: joined[name].to_numpy() for name in joined if name not in KEY and
                 not any(s in name.split("__")[0] for s in outside)}
        self.by_pair, self.scale = r6_relative_features(windows, block)
        if len(events):
            self.events, self.group, self.coefficient, self.event_scale = r6_prepare_events(events, windows)
        else:
            self.events = None
            self.group = np.empty(0, np.int32)
            self.coefficient = np.empty(0, np.float64)
            distances = np.column_stack([1 - windows[f"agree_{i}_{j}"].to_numpy() for i, j in R6_PAIRS])
            self.event_scale = np.clip(.012 + .5 * distances, .012, 1.)


def r6_fit_policy(data, rows, targets):
    """Both families receive only the labels and metric weights of the training wells."""
    training_wells = data.windows.iloc[rows]
    weights = well_weights(training_wells)
    margins = np.column_stack([targets[rows, j] - targets[rows, i] for i, j in R6_PAIRS])
    x = np.concatenate([part.iloc[rows].to_numpy() for part in data.by_pair])
    scales = data.scale[rows]
    normalized = np.clip(margins / scales, -2, 2).T.ravel()
    weight = (weights[:, None] * np.sqrt(scales)).T.ravel()
    window_models = [r6_fit_window_model(x, normalized, weight, member) for member in range(3)]
    del x

    event_rows = np.flatnonzero(np.isin(data.group // 3, rows))
    event_models = []
    if len(event_rows):
        local = np.full(len(data.windows), -1, np.int32)
        local[rows] = np.arange(len(rows), dtype=np.int32)
        raw_group = data.group[event_rows]
        group = local[raw_group // 3] * 3 + raw_group % 3
        scales = data.event_scale[rows]
        normalized = np.clip(margins / scales, -2, 2).ravel()
        weight = (weights[:, None] * np.sqrt(scales)).ravel()
        weight /= weight.mean()
        coeff = data.coefficient[event_rows] / data.event_scale.ravel()[raw_group]
        x = data.events.iloc[event_rows]
        for member, (leaves, minimum, iterations) in enumerate(((12, 120, 260), (24, 180, 280))):
            params = dict(learning_rate=.075, num_leaves=leaves, min_data_in_leaf=minimum, lambda_l2=5.,
                          feature_fraction=.84, deterministic=True, force_col_wise=True, max_bin=63,
                          histogram_pool_size=80, num_threads=4, verbosity=-1, seed=817+member)
            event_models.append(r6_fit_event_model(x, group, coeff, normalized, weight, params, iterations))
    support = training_wells.groupby("mode").id.nunique()
    return window_models, event_models, support


def r6_project(margins, scales):
    """Reconcile the cycle 0→1, 1→2, 0→2, trusting smaller discrepancies more."""
    variance = scales ** 2
    residual = (margins[:, 0] - margins[:, 1] + margins[:, 2]) / variance.sum(axis=1)
    return np.column_stack([margins[:, 0] - residual * variance[:, 0],
                            margins[:, 1] + residual * variance[:, 1]])


def r6_risk_adjusted(members):
    return np.mean(members, axis=0) - .75 * np.std(members, axis=0)


def r6_soft(models,data,rows):
    window,curve,support = models
    n = len(rows)
    x = np.concatenate([part.iloc[rows].to_numpy() for part in data.by_pair])
    window_gain = r6_risk_adjusted([r6_project(model.predict(x,num_threads=4).reshape(3,n).T*data.scale[rows],
                                              data.scale[rows]) for model in window])
    selected = np.flatnonzero(np.isin(data.group//3,rows))
    curve_gain = np.zeros((n,2))
    if len(selected) and curve:
        estimates = []
        for model in curve:
            g = data.group[selected]
            val = data.coefficient[selected]*model.predict(data.events.iloc[selected],num_threads=4)
            margins = np.bincount(g,val,minlength=len(data.windows)*3).reshape(-1,3)
            estimates.append(r6_project(margins[rows],data.event_scale[rows]))
        curve_gain = r6_risk_adjusted(estimates)
    gains = .5*(window_gain+curve_gain)
    weights = np.column_stack([np.zeros(n),gains-.0005])
    w = data.windows.iloc[rows]
    budget = np.clip(.10*np.sqrt(w["mode"].map(support).fillna(0).to_numpy()/25),.10,.25)
    invalid = (1-w[["agree_0_1","agree_0_2"]].to_numpy()>budget[:,None])&data.active[rows,:1]
    weights[:,1:][invalid] = -np.inf
    weights[~data.active[rows]] = -np.inf
    return np.column_stack([window_gain,curve_gain,weights.argmax(1),budget])


def lookup_peers(p,wi,k):
    src = p.source.to_numpy()
    curve = p.curve.to_numpy()
    stride = 1+int(np.max(curve,initial=0))
    result = []
    for j in range(k):
        ids = np.flatnonzero(src==j)
        keys = wi[ids].astype(np.int64)*stride+curve[ids]
        order = np.argsort(keys)
        ids,keys = ids[order],keys[order]
        peer = p[f"peer_{j}"].to_numpy()
        wanted = wi.astype(np.int64)*stride+peer
        pos = np.searchsorted(keys,wanted)
        ok = (peer>=0)&(pos<len(keys))
        ok[ok] &= keys[pos[ok]]==wanted[ok]
        idx = np.full(len(p),-1,np.int32)
        idx[ok] = ids[pos[ok]]
        result.append(idx)
    return result


def mode_weights(w):
    # Interpolate the well population and the published test scan mix.
    wanted = {"RGB":.569,"1":.192,"P":.184,"RGBA":.051}
    freq = w.drop_duplicates("id")["mode"].value_counts(normalize=True)
    return w["mode"].map({x:np.clip(np.sqrt(wanted.get(x,r)/r),.75,1.8) for x,r in freq.items()}).to_numpy()


def surrogate_scores(w,p,pair,wi):
    k,nw = len(pair.dec),len(w)
    src = p.source.to_numpy(np.int32)
    a = p[[f"assigned_{j}" for j in range(k)]].to_numpy(np.float32,copy=True)
    best = p[[f"best_{j}" for j in range(k)]].to_numpy(np.float32)
    near = p[[f"near_{j}" for j in range(k)]].to_numpy(np.float32)
    bridge = p[[f"bridge_{j}" for j in range(k)]].to_numpy(np.float32)
    overlap = a*np.clip((a-.43)/.14,0,1)
    for i in range(k):
        r = np.flatnonzero(src==i)
        g = wi[r]
        for j in range(k):
            if i==j:
                continue
            target = .5*(pair.active[:,i]+pair.active[:,j])*w[f"agree_{j}_{i}"].to_numpy()
            f = overlap[r,j]
            current = np.bincount(g,f,minlength=nw)
            delta = target-current
            close = p[f"close_{j}"].to_numpy()[r]
            diff = np.where(delta[g]<0,f*(.03+1-close),(1-f)*(.01+best[r,j]))
            tot = np.bincount(g,diff,minlength=nw)
            overlap[r,j] = np.clip(f+delta[g]*diff/np.maximum(1e-7,tot[g]),0,1)
    fw = np.where(pair.dec,.4/max(1,pair.dec.sum()),.6/max(1,(~pair.dec).sum()))
    multiplicity = np.clip((best-.13)/.55,0,1) @ fw
    allocation = fw[src]/np.maximum(fw[src],multiplicity)
    other = np.arange(k)[None,:]!=src[:,None]
    def peak(x,mask):
        sel = other & mask[None,:]
        return np.where(sel.any(axis=1),np.where(sel,x,0).max(axis=1),.5)
    pipe,dec = peak(a,~pair.dec),peak(a,pair.dec)
    near_e = .5*(peak(near,~pair.dec)+peak(near,pair.dec))
    bridge_e = .5*(peak(bridge,~pair.dec)+peak(bridge,pair.dec))
    high,low = np.maximum(pipe,dec),np.minimum(pipe,dec)
    dup = p.duplicate.to_numpy()
    persist = np.clip(p.track_height.to_numpy()/2,0,1)
    scores = []
    for cred in (.04+.45*high+.46*low+.10*near_e-.2*dup,
                 .20+.37*high+.23*near_e+.16*bridge_e+.15*persist-.24*dup,
                 .06+.85*low+.12*high-.15*dup,
                 .08+.66*dec+.16*pipe+.12*persist-.18*dup,
                 .08+.66*pipe+.16*dec+.12*persist-.18*dup):
        z = allocation*np.clip(cred,0,1.1)
        count = np.bincount(wi,z,minlength=nw)
        mass = np.column_stack([np.bincount(wi,z*overlap[:,j],minlength=nw) for j in range(k)])
        scores.append((2*mass/np.maximum(.5,count[:,None]+pair.active)).astype(np.float32))
    return scores


def curve_comparison(p,wi,rows,peers,dec,i,j,den):
    n = len(den)
    g = wi[rows]
    a = p[f"assigned_{j}"].to_numpy()[rows]
    loss = 1-np.where(a>=.5,a,0)
    def total(obs):
        return np.bincount(g,weights=obs,minlength=n).astype(np.float32)
    mass = total(loss)
    out = {}
    for name in ("well_edge","seam_opportunity","step_1","step_8","step_32","motion_1","motion_8"):
        out[name] = total(loss*p[name].to_numpy()[rows])/(.15+mass)
    both = []
    partner = peers[j][rows]
    has = partner>=0
    safe = np.maximum(0,partner)
    for family,mask in (("pipe",~dec),("decode",dec)):
        who = [q for q in range(len(dec)) if mask[q] and q not in (i,j)]
        stats = {}
        for q in who:
            assigned = p[f"assigned_{q}"].to_numpy()
            support = assigned[rows]
            ww = peers[q][rows]
            ok = ww>=0
            sw = np.maximum(0,ww)
            alternate = np.where(ok,p[f"assigned_{j}"].to_numpy()[sw],0.)
            back = np.where(ok,p[f"best_{j}"].to_numpy()[sw],0.)
            cycle = (peers[j][sw]==partner)&ok&has
            for name,val in dict(novel=support*(1-alternate),exclusive=support*(1-back),
                                 preference=support-np.where(has,assigned[safe],0.),
                                 cycle=support*alternate*cycle,redirect=support*alternate*(~cycle),
                                 bridge=p[f"bridge_{q}"].to_numpy()[rows],lane=p[f"lane_{q}"].to_numpy()[rows],
                                 confirmed=support*p[f"near_{q}"].to_numpy()[rows]*(1-back)).items():
                stats.setdefault(name,[]).append(val)
        for name in ("novel","exclusive","preference","cycle","redirect","bridge","lane","confirmed"):
            obs = np.max(stats[name],axis=0) if who else np.full(len(rows),.5,np.float32)
            out[family+"_"+name] = total(loss*obs)/den
            if name=="exclusive":
                both.append(obs)
    out["joint_exclusive"] = total(loss*np.minimum(*both))/den
    return out


class RichData:
    def __init__(self,w,p,pair,inventory):
        self.windows,self.dec,self.pairs = w,pair.dec,pair.pairs
        self.active,self.exact0,self.scale = pair.active,pair.exact0,pair.scale
        if not len(p):
            p = empty_pieces(len(pair.dec))
        wi = index_pieces(w,p)
        src = p.source.to_numpy()
        peers = lookup_peers(p,wi,len(pair.dec))
        proxies = surrogate_scores(w,p,pair,wi)
        inv = w[KEY].merge(inventory,on=KEY,how="left",validate="one_to_one")
        self.offset = np.empty_like(pair.scale)
        self.x = None
        for e,(i,j) in enumerate(pair.pairs):
            den = np.maximum(1.,.5*(pair.active[:,i]+pair.active[:,j]))
            a = curve_comparison(p,wi,np.flatnonzero(src==i),peers,pair.dec,i,j,den)
            b = curve_comparison(p,wi,np.flatnonzero(src==j),peers,pair.dec,j,i,den)
            f = {}
            for name in a:
                f["base_"+name] = a[name]
                f["diff_"+name] = b[name]-a[name]
            for col in inv:
                if col.endswith("_"+str(i)):
                    stem = col.rsplit("_",1)[0]
                    aa,bb = inv[col].to_numpy(),inv[f"{stem}_{j}"].to_numpy()
                    f[stem] = aa
                    f[stem+"_delta"] = bb-aa
                    f[stem+"_absdiff"] = np.abs(bb)-np.abs(aa)
            for q,v in enumerate(proxies):
                f[f"surrogate_{q}"] = (v[:,j]-v[:,i])/pair.scale[:,e]
                f[f"surrogate_level_{q}"] = .5*(v[:,i]+v[:,j])
            self.offset[:,e] = np.clip(f["surrogate_0"],-1,1)
            if self.x is None:
                names = sorted(f)
                self.columns = pair.columns+names
                self.x = np.empty((len(w),len(pair.pairs),len(self.columns)),np.float32)
                self.x[:,:,:len(pair.columns)] = pair.x
            for col,name in enumerate(names,len(pair.columns)):
                self.x[:,e,col] = f[name]


def fit_rich(d,rows,y):
    scale = d.scale[rows]
    trw = d.windows.iloc[rows]
    wt = (well_weights(trw)*mode_weights(trw))[:,None]*np.sqrt(scale)
    target = np.clip(pair_margins(y[rows],d.pairs)/scale,-2.,2.)
    x = d.x[rows].reshape(-1,len(d.columns))
    weight = (wt/wt.mean()).ravel()
    train = lgb.Dataset(x,label=target.ravel(),weight=weight,params={"max_bin":63,"feature_pre_filter":False})
    models = []
    for seed,leaves,minimum,iters,baseline in ((7411,20,170,245,0.),(7421,13,145,265,.45),(7433,31,205,235,.23)):
        train.set_label((target-baseline*d.offset[rows]).ravel())
        params = dict(objective="regression",num_leaves=leaves,min_data_in_leaf=minimum,max_bin=63,learning_rate=.048,
                      lambda_l2=9.,feature_fraction=.72,bagging_fraction=.86,bagging_freq=3,num_threads=4,
                      verbosity=-1,deterministic=True,force_col_wise=True,histogram_pool_size=96,seed=seed,
                      feature_pre_filter=False)
        models.append((lgb.train(params,train,num_boost_round=iters),baseline))
    return models


def predict_rich(models,d,rows):
    scale = d.scale[rows]
    x = d.x[rows].reshape(-1,len(d.columns))
    return np.stack([(model.predict(x,num_threads=4).reshape(scale.shape)+bl*d.offset[rows])*scale for model,bl in models])


def track_anchors(p,k,dec):
    if p.empty:
        return pd.DataFrame()
    p=p.sort_values(["source","curve","ya"],ignore_index=True)
    n=len(p)
    rows=np.arange(n)
    source=p.source.to_numpy()
    curve=p.curve.to_numpy()
    y=p.ya.to_numpy()//WIDTH
    group=np.cumsum(np.r_[True,(source[1:]!=source[:-1])|(curve[1:]!=curve[:-1])])-1
    lengths=np.bincount(group)
    support=p[[f"assigned_{j}" for j in range(k)]].to_numpy()
    different=source[:,None]!=np.arange(k)
    def family(mask):
        other=mask[None,:]&different
        return np.where(other.any(axis=1),np.where(other,support,0.).max(axis=1),.5)
    consensus=np.minimum(family(~dec),family(dec))
    common=(consensus>=.85)&(p.duplicate.to_numpy()<.60)
    features={}
    for j in range(k+1):
        good=(support[:,j]>=.78) if j<k else common
        last=np.maximum.accumulate(np.r_[-1,np.where(good,rows,-1)[:-1]])
        after=np.minimum.accumulate(np.r_[np.where(good,rows,n)[1:],n][::-1])[::-1]
        prev,follow=np.maximum(0,last),np.minimum(n-1,after)
        prev_ok=(last>=0)&(group[prev]==group)
        next_ok=(after<n)&(group[follow]==group)
        left=np.where(prev_ok,y-y[prev],200)
        right=np.where(next_ok,y[follow]-y,200)
        name=str(j) if j<k else "common"
        features["bracket_"+name]=np.exp(-np.maximum(0,left+right-2)/10.)
        features["closest_"+name]=np.exp(-np.maximum(0,np.minimum(left,right)-1)/6.)
        features["frequency_"+name]=np.bincount(group,good)[group]/lengths[group]
        if j<k:
            peer=p[f"peer_{j}"].to_numpy()
            same=prev_ok&next_ok&(peer[prev]==peer[follow])&(peer[prev]>=0)
            features["same_"+name]=features["bracket_"+name]*same
    desc=p[["rough","step_1","step_8","step_32","motion_1","motion_8","vertex_rate","xstd","steady"]].to_numpy(copy=True)
    desc[:,[1,2,3,7]]=np.log1p(desc[:,[1,2,3,7]])
    style=np.full(n,2.,np.float32)
    local_style=style.copy()
    proportion=style.copy()
    x=p.well_x.to_numpy()
    for i in range(k):
        rr=np.flatnonzero(source==i)
        if not len(rr):
            continue
        refs=rr[common[rr]&(p.height.to_numpy()[rr]>.3)]
        proportion[rr]=len(refs)/len(rr)
        if not len(refs):
            continue
        spread=np.maximum(.12,np.quantile(desc[refs],.80,axis=0)-np.quantile(desc[refs],.20,axis=0))
        norm=np.clip((desc[rr]-np.median(desc[refs],axis=0))/spread,-8,8)
        refpos=np.searchsorted(rr,refs)
        for loc,out in ((False,style),(True,local_style)):
            feat=np.column_stack([norm,5*x[rr]]) if loc else norm
            tree=cKDTree(feat[refpos])
            nnear=min(5,len(refs))
            distance=tree.query(feat,k=nnear,workers=1)[0]
            out[rr]=distance if nnear==1 else distance.mean(axis=1)
    features.update(style=style,local_style=local_style,anchor_fraction=proportion)
    z=pd.DataFrame(features,dtype=np.float32)
    return pd.concat([p[["ya","source","curve"]],z],axis=1)


class AnchorData:
    def __init__(self,w,p,z,rich):
        self.windows,self.dec,self.pairs=w,rich.dec,rich.pairs
        self.active,self.exact0,self.scale,self.offset=rich.active,rich.exact0,rich.scale,rich.offset
        keys=KEY+["source","curve"]
        joined=p[keys].merge(z,on=keys,how="left",validate="one_to_one")
        wi=index_pieces(w,p)
        src=p.source.to_numpy()
        n=len(w)
        self.x=None
        for e,(i,j) in enumerate(self.pairs):
            den=np.maximum(1.,.5*(self.active[:,i]+self.active[:,j]))
            f={}
            for a,b,sign in ((i,j,-1),(j,i,1)):
                rr=np.flatnonzero(src==a)
                g=wi[rr]
                assigned=p[f"assigned_{b}"].to_numpy()[rr]
                loss=1-np.where(assigned>=.5,assigned,0.)
                for name in ("bracket","closest","frequency","same","bracket_common","closest_common","frequency_common",
                             "style","local_style","anchor_fraction"):
                    col=name if name in joined else f"{name}_{b}"
                    v=joined[col].to_numpy()[rr]
                    val=np.bincount(g,loss*v,minlength=n)/den
                    if sign<0:
                        f["anchor_a_"+name]=val
                        f["anchor_delta_"+name]=-val
                    else:
                        f["anchor_delta_"+name]+=val
                for tag,family in (("pipe",~self.dec),("dec",self.dec)):
                    who=[j0 for j0 in range(len(self.dec)) if family[j0] and j0 not in (a,b)]
                    for att in ("bracket","closest","frequency"):
                        obs=joined[[f"{att}_{q}" for q in who]].to_numpy()[rr].max(axis=1) if who else np.full(len(rr),.5)
                        val=np.bincount(g,loss*obs,minlength=n)/den
                        name=tag+"_"+att
                        if sign<0:
                            f["anchor_a_"+name]=val
                            f["anchor_delta_"+name]=-val
                        else:
                            f["anchor_delta_"+name]+=val
            if self.x is None:
                names=sorted(f)
                self.columns=rich.columns+names
                self.x=np.empty((n,len(self.pairs),len(self.columns)),np.float32)
                self.x[:,:,:len(rich.columns)]=rich.x
            for col,name in enumerate(names,len(rich.columns)):
                self.x[:,e,col]=f[name]


class ProxyData:
    def __init__(self,w,p,pair):
        self.windows, self.pairs, self.scale = w,pair.pairs,pair.scale
        nw, k = len(w),len(pair.dec)
        if not len(p):
            p = empty_pieces(k)
        wi = index_pieces(w,p)
        order = np.argsort(wi,kind="stable")
        p = p.iloc[order].reset_index(drop=True)
        wi = wi[order]
        self.offset = np.r_[0,np.bincount(wi,minlength=nw).cumsum()]
        src = p.source.to_numpy(np.int64)
        self.src = torch.from_numpy(src.copy())
        self.active = torch.from_numpy(np.asarray(pair.active,dtype=np.float32).copy())
        a = p[[f"assigned_{j}" for j in range(k)]].to_numpy(np.float32,copy=True)
        best = p[[f"best_{j}" for j in range(k)]].to_numpy(np.float32)
        close = p[[f"close_{j}" for j in range(k)]].to_numpy(np.float32)
        drift = p[[f"drift_{j}" for j in range(k)]].to_numpy(np.float32)
        overlap = a * np.clip((a-.43)/.14,0,1)
        # The extract supplies each exact directed chain score. Allocate the
        # difference between exact and raster total among the nonidentical
        # matched traces so small geometric discrepancies remain visible.
        for i in range(k):
            r = np.flatnonzero(src==i)
            ix = wi[r]
            for j in range(k):
                if j==i:
                    continue
                f = overlap[r,j]
                total = np.bincount(ix,f,minlength=nw)
                desired = .5*(pair.active[:,i]+pair.active[:,j])*w[f"agree_{j}_{i}"].to_numpy()
                change = desired-total
                down = f*(.03+1-close[r,j]+np.minimum(1.,drift[r,j]/4))
                up = (1-f)*(.01+best[r,j])
                weight = np.where(change[ix]<0,down,up)
                norm = np.bincount(ix,weight,minlength=nw)
                overlap[r,j] = np.clip(f+change[ix]*weight/np.maximum(1e-6,norm[ix]),0,1)
        self.overlap = torch.from_numpy(np.ascontiguousarray(overlap))
        family_weight = np.where(pair.dec,.4/max(1,pair.dec.sum()),.6/max(1,(~pair.dec).sum()))
        identity = np.clip((best-.13)/.55,0,1)
        multiplicity = identity @ family_weight
        allocation = family_weight[src]/np.maximum(family_weight[src],multiplicity)
        self.allocation = torch.from_numpy(allocation.astype(np.float32))
        f = {}
        for name in ("arc","rough","vertex_rate","seam","height","width","xstd","steady","rank_x","npart",
                     "max_run","internal_ends","long_part","track_height","track_blocks","adjacent","duplicate",
                     "covered","neighbour_x","short","flat_x","remnant","top","bottom"):
            v = p[name].to_numpy(np.float32)
            f[name] = np.log1p(np.maximum(0,v)) if name in ("arc","width","xstd","npart","neighbour_x") else v
        mean = np.maximum(1.,pair.active.mean(axis=1))
        for j in range(k):
            f[f"is{j}"] = src==j
            f[f"size{j}"] = pair.active[wi,j]/mean[wi]
            for name in ("assigned","best","own","back","diverse","second","split","drift","close","near","stable","track"):
                v = p[f"{name}_{j}"].to_numpy(np.float32)
                f[f"{name}{j}"] = np.log1p(v) if name in ("second","split","drift") else v
        f["relative_size"] = pair.active[wi,src]/mean[wi]
        f["log_size"] = np.log1p(mean[wi])
        f["allocation"] = allocation
        for mode in MODES:
            f["mode_"+mode] = w["mode"].to_numpy()[wi]==mode
        self.x = torch.from_numpy(np.column_stack([f[name] for name in sorted(f)]).astype(np.float32))
        self.disputed = torch.from_numpy((1-best.mean(axis=1)).astype(np.float32))

    def indices(self,rows):
        sizes = self.offset[rows+1]-self.offset[rows]
        group = np.repeat(np.arange(len(rows)),sizes)
        begin = np.r_[0,sizes.cumsum()[:-1]]
        ix = self.offset[rows[group]]+np.arange(len(group))-begin[group]
        return torch.from_numpy(ix),torch.from_numpy(group),len(rows)


class FractionalAnnotations(nn.Module):
    def __init__(self,width,k,nfeatures):
        super().__init__()
        self.k = k
        self.layers = nn.Sequential(nn.Linear(nfeatures,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),
                                    nn.Linear(width,3))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
        self.register_buffer("center",torch.zeros(nfeatures))
        self.register_buffer("spread",torch.ones(nfeatures))

    def forward(self,d,rows,ids):
        ix,g,n = ids
        x = ((d.x[ix]-self.center)/self.spread).clamp(-6,6)
        h = self.layers(x)
        mass = d.allocation[ix] * (1.35*torch.sigmoid(h[:,0]+.7))
        quality = .55+.55*torch.sigmoid(h[:,1]+1.2)
        correction = .16*torch.tanh(h[:,2])*(.15+d.disputed[ix])
        counts = d.active[rows]
        expected = torch.zeros(n).index_add_(0,g,mass) + .04*counts.mean(1)
        matched = torch.zeros(n,self.k).index_add_(0,g,(mass*quality)[:,None]*d.overlap[ix])
        adjust = torch.zeros(n*self.k).index_add_(0,g*self.k+d.src[ix],correction).reshape(n,self.k)
        return 2*(matched+adjust)/(counts+expected[:,None]).clamp_min(.5)


def fit_proxy(d,rows,y):
    k = d.active.shape[1]
    npair = len(d.pairs)
    aa,bb = np.array(d.pairs).T
    weights = well_weights(d.windows.iloc[rows]).astype(np.float32)
    dst = torch.from_numpy(np.asarray(y[rows],dtype=np.float32))
    scale = torch.from_numpy(np.maximum(.018,d.scale[rows]).astype(np.float32))
    pair_y = dst[:,bb]-dst[:,aa]
    pweight = torch.from_numpy(weights)
    zs = d.indices(rows)[0]
    # Fixed systematic subsample of training pieces only, for input units.
    xs = d.x[zs[::max(1,len(zs)//60000)]]
    center = xs.mean(0) if len(xs) else torch.zeros(d.x.shape[1])
    spread = xs.std(0,unbiased=False).clamp_min(.08) if len(xs) else torch.ones(d.x.shape[1])
    models = []
    for seed,width,epochs in ((7229,48,21),(7243,64,24)):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = FractionalAnnotations(width,k,d.x.shape[1])
        model.center.copy_(center)
        model.spread.copy_(spread)
        opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.012)
        for epoch in range(epochs):
            order = rng.permutation(len(rows))
            if epoch in (int(epochs*.60),int(epochs*.84)):
                for param in opt.param_groups:
                    param["lr"] *= .45
            for start in range(0,len(rows),160):
                local = order[start:start+160]
                tr = rows[local]
                scores = model(d,tr,d.indices(tr))
                diff = (scores[:,bb]-scores[:,aa]-pair_y[local])/scale[local]
                rel = F.smooth_l1_loss(diff,torch.zeros_like(diff),reduction="none",beta=.55)
                rel = (rel*torch.sqrt(scale[local])).sum(1)/npair
                abs_error = F.smooth_l1_loss(scores,dst[local],reduction="none",beta=.12).mean(1)
                loss = ((rel+.26*abs_error)*pweight[local]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
        models.append(model.eval())
    return models


def predict_proxy(models,d,rows):
    out = []
    aa,bb = np.asarray(d.pairs).T
    with torch.no_grad():
        for model in models:
            scores = np.concatenate([model(d,part,d.indices(part)).numpy()
                                     for part in np.array_split(rows,max(1,int(np.ceil(len(rows)/192))))])
            out.append(scores[:,bb]-scores[:,aa])
    return np.stack(out)


def prior_inputs(d,rows,prior):
    k = len(d.dec)
    old = .5*(prior[:,:2]+prior[:,2:4])
    old = np.column_stack([np.zeros(len(rows)),old])
    full = np.zeros((len(rows),k))
    full[:,:3] = old
    w = d.windows.iloc[rows]
    for j in range(3,k):
        proximity = np.column_stack([.5*(w[f"agree_{q}_{j}"]+w[f"agree_{j}_{q}"]).to_numpy() for q in range(3)])
        affinity = 1/(.025+1-proximity)**2
        full[:,j] = (affinity*old).sum(1)/affinity.sum(1)
    aa,bb = np.asarray(d.pairs).T
    scale = d.scale[rows]
    delta = np.clip((full[:,bb]-full[:,aa])/scale,-1.5,1.5)
    anchor = prior[:,4].astype(int)
    incumbent = (aa[None,:]==anchor[:,None])|(bb[None,:]==anchor[:,None])
    diff0 = np.abs(prior[:,:2]-prior[:,2:4])
    fields = [delta,incumbent,aa[None,:]==anchor[:,None],bb[None,:]==anchor[:,None],
              full[:,aa]/np.maximum(scale,.035),full[:,bb]/np.maximum(scale,.035)]
    for col in [*old.T[1:],*diff0.T,prior[:,5]]:
        fields.append(np.broadcast_to(col[:,None],delta.shape))
    x = np.concatenate([d.x[rows],np.stack(fields,axis=2).astype(np.float32)],axis=2)
    return x.reshape(-1,x.shape[-1]),delta.astype(np.float32),incumbent


def fit_residual(d,rows,y,prior):
    x,old,anchor = prior_inputs(d,rows,prior)
    s = d.scale[rows]
    target = np.clip(pair_margins(y[rows],d.pairs)/s,-2.,2.)
    w = d.windows.iloc[rows]
    weight = (well_weights(w)*mode_weights(w))[:,None]*np.sqrt(s)*(1+.55*anchor)
    train = lgb.Dataset(x,label=target.ravel(),weight=(weight/weight.mean()).ravel(),
                        params={"max_bin":63,"feature_pre_filter":False})
    models = []
    for seed,leaves,nleaf,it,r6,geom in ((7583,16,145,260,.75,.25),(7589,26,185,230,.5,.22),
                                         (7591,11,130,290,1.,.32)):
        train.set_label((target-r6*old-geom*d.offset[rows]).ravel())
        params = dict(objective="regression",num_leaves=leaves,min_data_in_leaf=nleaf,max_bin=63,learning_rate=.045,
                      lambda_l2=8.,feature_fraction=.72,bagging_fraction=.88,bagging_freq=4,num_threads=4,
                      verbosity=-1,deterministic=True,force_col_wise=True,histogram_pool_size=96,seed=seed,
                      feature_pre_filter=False)
        models.append((lgb.train(params,train,num_boost_round=it),r6,geom))
    return models


def predict_residual(models,d,rows,prior):
    x,old,_ = prior_inputs(d,rows,prior)
    s = d.scale[rows]
    return np.stack([(model.predict(x,num_threads=4).reshape(s.shape)+r*old+g*d.offset[rows])*s for model,r,g in models])


def summarize_well(p,s,dec):
    k = len(dec)
    if not len(s):
        return pd.DataFrame()
    if not len(p):
        p = empty_pieces(k)
    y = s.ya.to_numpy()
    loc = pd.Index(y).get_indexer(p.ya)
    counts = s[[f"active_{j}" for j in range(k)]].to_numpy(np.float32)
    majority = np.maximum(1.,np.median(counts,axis=1))
    source = p.source.to_numpy()
    result = []
    for i in range(k):
        r = np.flatnonzero(source==i)
        g = loc[r]
        def total(v):
            return np.bincount(g,weights=v,minlength=len(s)).astype(np.float32)/majority
        f = {"size":counts[:,i]/majority,"density":np.log1p(majority),
             "rowmass":s[f"rowmass_{i}"].to_numpy()/majority}
        active = p.height.to_numpy()[r]
        for name in ("height","full","short","rough","steady","seam","remnant","duplicate","covered",
                     "track_height","adjacent","internal_ends","motion_8","well_edge"):
            f[name] = total(p[name].to_numpy()[r])
        support = []
        for name,mask in (("pipe",~dec),("decode",dec)):
            who = [j for j in range(k) if mask[j] and j!=i]
            def maximum(field):
                if not who:
                    return np.full(len(r),.5,np.float32)
                return np.max([p[f"{field}_{j}"].to_numpy()[r] for j in who],axis=0)
            agree = maximum("assigned")
            track,near,bridge = maximum("track"),maximum("near"),maximum("bridge")
            support.append(agree)
            absent = 1-np.where(agree>=.5,agree,0)
            f[name+"_loss"] = total(absent)
            f[name+"_unsupported_height"] = total(absent*active)
            f[name+"_unsupported_long"] = total(absent*p.track_height.to_numpy()[r])
            f[name+"_elsewhere"] = total(absent*track)
            f[name+"_near"] = total(absent*near)
            f[name+"_bridge"] = total(absent*bridge)
        f["exclusive"] = total((1-support[0])*(1-support[1]))
        f["confirmed"] = total(np.minimum(*support)*active)
        for j in range(k):
            if i==j:
                score = np.ones(len(s),np.float32)
            else:
                a,b=sorted((i,j))
                score = s[f"pq_{a}_{b}"].to_numpy()
            f[f"pq{j}"] = score
            assigned = p[f"assigned_{j}"].to_numpy()[r]
            f[f"lost{j}"] = total((1-np.where(assigned>=.5,assigned,0))*active)
        result.append(pd.DataFrame(f,index=y))
    # Physical neighbors come from the raw archives, independent of which
    # blocks have a score row. Empty regions do not join disjoint active runs.
    valid = counts.max(axis=1)>0
    frames = []
    for i,x in enumerate(result):
        cols = ["size","rowmass","full","short","rough","seam","duplicate","track_height","adjacent","motion_8",
                "pipe_loss","decode_loss","pipe_unsupported_height","decode_unsupported_height","pipe_elsewhere",
                "decode_elsewhere","pipe_bridge","decode_bridge","exclusive","confirmed"]
        cols += [f"pq{j}" for j in range(k)]
        v = x[cols].to_numpy(np.float32)
        more = {}
        for radius, prefix in ((2,"near"),(7,"wide")):
            total = np.zeros_like(v)
            count = np.zeros(len(y),np.float32)
            for off in range(-radius,radius+1):
                if not off:
                    continue
                nbr = x.index.get_indexer(y+off*WIDTH)
                ok = nbr>=0
                ok[ok] &= valid[nbr[ok]]
                weight = (radius+1-abs(off))/(radius+1)
                total[ok] += weight*v[nbr[ok]]
                count[ok] += weight
            avg = np.divide(total,count[:,None],out=v.copy(),where=count[:,None]>0)
            for j,col in enumerate(cols):
                more[prefix+"_"+col] = avg[:,j]
        for col in cols:
            here = x[col].to_numpy()[valid]
            more["well_"+col] = np.mean(here) if len(here) else 0.
        z = pd.concat([x,pd.DataFrame(more,index=y)],axis=1).astype(np.float32)
        z.insert(0,"source",np.int8(i))
        frames.append(z.rename_axis("ya").reset_index())
    return pd.concat(frames,ignore_index=True)


class PhysicalData:
    def __init__(self,w,p,dec):
        self.windows,self.dec=w,dec
        self.pairs=list(itertools.combinations(range(len(dec)),2))
        keys=pd.concat([p[KEY].drop_duplicates(),w[KEY]],ignore_index=True).drop_duplicates(KEY)
        keys=keys.sort_values(KEY,ignore_index=True).merge(w[["id","mode"]].drop_duplicates(),on="id",validate="many_to_one")
        self.keys=keys
        self.requested=pd.MultiIndex.from_frame(keys[KEY]).get_indexer(pd.MultiIndex.from_frame(w[KEY]))
        cols=[c for c in p if c not in KEY+["source"]]
        by=[]
        for j in range(len(dec)):
            by.append(keys[KEY].merge(p.loc[p.source==j,KEY+cols],on=KEY,how="left",
                                        validate="one_to_one")[cols].fillna(0.))
        self.active=np.column_stack([np.rint(q["size"]*np.expm1(q.density)) for q in by])
        self.scale=np.empty((len(keys),len(self.pairs)),np.float32)
        self.exact0=np.column_stack([np.ones(len(keys))]+[by[0][f"pq{j}"] for j in range(1,len(dec))])
        self.groups=keys.groupby("id",sort=False).indices
        self.names=list(self.groups)
        self.gid=pd.Index(self.names).get_indexer(keys.id)
        self.x=self.wx=None
        for e,(i,j) in enumerate(self.pairs):
            a,b=by[i],by[j]
            d=1-a[f"pq{j}"].to_numpy()
            self.scale[:,e]=np.clip(.018+d,.018,1.)
            f={"first":i,"second":j,"decoder_i":dec[i],"decoder_j":dec[j],"distance":d}
            for mode in MODES:
                f["mode_"+mode]=(keys["mode"]==mode).to_numpy()
            for col in cols:
                f["diff_"+col]=b[col].to_numpy()-a[col].to_numpy()
                if not col.startswith(("well_","wide_")):
                    f["a_"+col]=a[col].to_numpy()
            if self.x is None:
                self.columns=sorted(f)
                self.x=np.empty((len(keys),len(self.pairs),len(f)),np.float32)
            for q,name in enumerate(self.columns):
                self.x[:,e,q]=f[name]
        # Independent well-level features come exclusively from actual active
        # geometry, including unscored parts of training scans.
        selected=[i for i,n in enumerate(self.columns) if n.startswith(("diff_well_","diff_decode_","diff_pipe_"))
                  or n in ("first","second","distance","diff_size","diff_rowmass","diff_exclusive","diff_confirmed",
                           "diff_track_height","diff_duplicate") or n.startswith("mode_")]
        z=self.x[:,:,selected]
        self.wx=np.empty((len(self.names),len(self.pairs),3*len(selected)),np.float32)
        for h,ix in enumerate(self.groups.values()):
            good=ix[self.active[ix].max(axis=1)>0]
            v=z[good] if len(good) else np.zeros_like(z[ix[:1]])
            self.wx[h]=np.concatenate([v.mean(0),np.quantile(v,.15,axis=0),np.quantile(v,.85,axis=0)],axis=1)


def fit_physical(d,rows,y):
    agg=d.requested[rows]
    w=d.windows.iloc[rows]
    well=d.gid[agg]; uniq,local=np.unique(well,return_inverse=True)
    s=d.scale[agg]
    target=np.clip(pair_margins(y[rows],d.pairs)/s,-2,2)
    well_mean=np.zeros((len(uniq),len(d.pairs)))
    for idx in range(len(uniq)):
        use=local==idx
        weight=np.sqrt(s[use])
        well_mean[idx]=(target[use]*weight).sum(0)/weight.sum(0)
    params=dict(objective="regression",learning_rate=.045,max_bin=63,lambda_l2=8.,feature_fraction=.76,
                bagging_fraction=.9,bagging_freq=3,deterministic=True,force_col_wise=True,num_threads=4,
                verbosity=-1,histogram_pool_size=72,seed=7723,feature_pre_filter=False)
    xx=d.wx[uniq].reshape(-1,d.wx.shape[-1])
    wm=lgb.train(dict(params,num_leaves=8,min_data_in_leaf=50),lgb.Dataset(xx,label=well_mean.ravel()),num_boost_round=160)
    wt=(well_weights(w)*mode_weights(w))[:,None]*np.sqrt(s)
    ds=lgb.Dataset(d.x[agg].reshape(-1,d.x.shape[-1]),label=target.ravel(),weight=(wt/wt.mean()).ravel(),
                   params={"max_bin":63,"feature_pre_filter":False})
    normal=lgb.train(dict(params,num_leaves=19,min_data_in_leaf=170),ds,num_boost_round=240)
    ds.set_label((target-well_mean[local]).ravel())
    local_model=lgb.train(dict(params,num_leaves=16,min_data_in_leaf=150,seed=7741),ds,num_boost_round=235)
    return wm,normal,local_model


def predict_physical(models,d,ix):
    wm,normal,local=models
    s=d.scale[ix]
    x=d.x[ix].reshape(-1,d.x.shape[-1])
    ids,map_back=np.unique(d.gid[ix],return_inverse=True)
    gp=wm.predict(d.wx[ids].reshape(-1,d.wx.shape[-1]),num_threads=4).reshape(len(ids),-1)[map_back]
    local_pred=local.predict(x,num_threads=4).reshape(s.shape)
    return np.stack([normal.predict(x,num_threads=4).reshape(s.shape)*s,(gp+local_pred)*s]),local_pred*s


def risk_allocation(d,utility,local,budget,relative=False):
    n,k=utility.shape
    eligible=np.zeros((n,k),bool)
    for ix in d.groups.values():
        live=d.active[ix].max(1)>0
        cost=np.maximum(0.,1-d.exact0[ix])
        cap=float(budget[ix[0]])*.13*live.sum()
        # The risk allowance uses the number of nonempty physical blocks, with
        # the same rule on both sides. Rank the proposed exceptions before
        # looking at any detailed scoring-window features.
        considered=(cost>budget[ix,None]) & (cost<=.53)&(d.active[ix]>0)&live[:,None]
        value=.7*utility[ix]+.3*local[ix]
        if relative:
            valid=(cost<=budget[ix,None])&(d.active[ix]>0)
            safe=np.argmax(np.where(valid,utility[ix],-np.inf),axis=1)
            value=value-value[np.arange(len(ix)),safe,None]
            inventory=np.abs(d.active[ix]-d.active[ix,:1])/np.maximum(1.,d.active[ix]+d.active[ix,:1])
            cost=inventory+.5*np.maximum(0.,cost-inventory)
        priority=value/(.04+cost)
        rr,cc=np.nonzero(considered & (priority>0))
        ordering=np.argsort(-priority[rr,cc],kind="stable")
        charged=np.zeros(len(ix))
        for h in ordering:
            row,col=rr[h],cc[h]
            extra=max(0.,cost[row,col]-charged[row])
            if extra<=cap+1e-12:
                eligible[ix[row],col]=True
                cap-=extra
                charged[row]+=extra
    return eligible


def choose_budget(d,sets,budget,base,allowed):
    n,k=len(base),len(d.dec)
    r=np.arange(n)
    diffs=np.stack([adjusted(v-v[:,r,base][:,:,None]) for v in sets])
    dist=np.maximum(0.,1-d.exact0)
    score=diffs.mean(0)-.40*diffs.std(0)-.0007-.010*dist
    outside=dist>budget[:,None]
    score[outside]=(diffs.mean(0)-.7*diffs.std(0)-.0015-.022*dist)[outside]
    score[outside&~allowed&(d.active[:,:1]>0)]=-np.inf
    score[d.active<=0]=-np.inf
    rescue=(d.active[r,base]<=0)&(d.active.max(axis=1)>0)
    active_best=np.argmax(np.where(d.active>0,diffs.mean(0),-np.inf),axis=1)
    score[r,base]=0.
    choice=np.where(score.max(1)>0,score.argmax(1),base)
    return np.where(rescue,active_best,choice).astype(np.int8)


def with_id(frame,wid):
    frame=frame.copy(deep=False)
    frame.insert(0,"id",wid)
    return frame


def well_tables(raw,wid,requested,dec):
    p,s=geometry_one(raw,[],full=True)
    kk=len(dec)
    if not len(p):
        p=empty_pieces(kk)
    full=s.set_index("ya")
    block=full.reindex(requested)
    for col in block:
        block[col]=block[col].fillna(1. if "pq_" in col else 0.)
    if len(full):
        inv=inventory_context(full,kk)
    else:
        cols=[f"active_{i}" for i in range(kk)]+[f"rowmass_{i}" for i in range(kk)]
        inv=inventory_context(pd.DataFrame(np.zeros((1,2*kk)),index=[0],columns=cols),kk).iloc[:0]
    inv=inv.reindex(requested).fillna(0.).rename_axis("ya").reset_index()
    anchor=track_anchors(p,kk,dec)
    if len(anchor):
        anchor=anchor[anchor.ya.isin(requested)]
    physical=summarize_well(p,s,dec)
    old,events=r6_geometry_for_well(raw[:3],requested)
    tables={"pieces":p[p.ya.isin(requested)],"summary":block.rename_axis("ya").reset_index(),
            "inventory":inv,"anchors":anchor,"physical":physical,"old":old,"old_events":events}
    return {name:with_id(tab,wid) for name,tab in tables.items()}


def collect(root,w,scratch,dec):
    wanted={wid:df.ya.tolist() for wid,df in w.groupby("id",sort=False)}
    writers={}
    try:
        for n,(wid,raw) in enumerate(aligned_records(root,set(wanted),scratch,len(dec)),1):
            tables=well_tables(raw,wid,wanted[wid],dec)
            for name,tab in tables.items():
                if not len(tab):
                    continue
                arr=pa.Table.from_pandas(tab,preserve_index=False)
                if name not in writers:
                    writers[name]=pq.ParquetWriter(scratch/(name+".parquet"),arr.schema,compression="zstd")
                writers[name].write_table(arr)
            if n%50==0:
                print(f"Prepared {n}/{len(wanted)} wells",flush=True)
    finally:
        for writer in writers.values():
            writer.close()


def folds_for(w,rows,seed):
    fold=GroupKFold(5,shuffle=True,random_state=seed)
    return [(rows[a],rows[b]) for a,b in fold.split(rows,groups=w.id.iloc[rows])]


def inner_priors(old,y,rows,seed):
    prior=np.empty((len(old.windows),6))
    for tr,va in folds_for(old.windows,rows,seed+1009):
        model=r6_fit_policy(old,tr,y)
        prior[va]=r6_soft(model,old,va)
    return prior[rows]


def read_frame(scratch,name):
    path=scratch/(name+".parquet")
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def fit_all(root,scratch,seed,apply):
    dec=families(root)
    if chain_count(root)<3:
        raise ValueError("the deployed prior requires its three original chain recipes")
    w=read_windows(root,len(dec))
    if w.empty:
        raise ValueError("empty training extract")
    collect(root,w,scratch,dec)
    y=read_targets(root,w,len(dec))
    rows=np.arange(len(w))
    use_folds=[(rows,None)] if apply else folds_for(w,rows,seed)
    old=r6_Features(w,read_frame(scratch,"old"),read_frame(scratch,"old_events"))
    old_train=[]
    old_test=np.zeros((len(w),6))
    fitted={}
    for tr,va in use_folds:
        model=r6_fit_policy(old,tr,y)
        if apply:
            fitted["old"]=model
        else:
            old_test[va]=r6_soft(model,old,va)
        old_train.append(inner_priors(old,y,tr,seed))
    del old,model
    gc.collect()
    p=read_frame(scratch,"pieces")
    if not len(p):
        if apply:
            return {"empty":True},dec
        return w[KEY].assign(chain=np.zeros(len(w),np.int8)),dec
    pair=PairData(w,p,read_frame(scratch,"summary"),dec)
    rich=RichData(w,p,pair,read_frame(scratch,"inventory"))
    utilities=[]
    for kind in ("residual","anchors","proxy"):
        if kind=="residual":
            data=rich
        elif kind=="anchors":
            data=AnchorData(w,p,read_frame(scratch,"anchors"),rich)
        else:
            data=ProxyData(w,p,pair)
        taken=None
        for fold,(tr,va) in enumerate(use_folds):
            if kind=="residual":
                models=fit_residual(data,tr,y,old_train[fold])
            elif kind=="anchors":
                models=fit_rich(data,tr,y)
            else:
                models=fit_proxy(data,tr,y)
            if apply:
                fitted[kind]=models
            else:
                if kind=="residual":
                    margins=predict_residual(models,data,va,old_test[va])
                elif kind=="anchors":
                    margins=predict_rich(models,data,va)
                else:
                    margins=predict_proxy(models,data,va)
                us=projected(margins,pair,va)
                if taken is None:
                    taken=np.zeros((len(us),len(w),len(dec)))
                taken[:,va]=us
            print(f"{kind}, fit {fold+1}/{len(use_folds)}",flush=True)
        if taken is not None:
            utilities.append(taken)
        del data,models
        gc.collect()
    del rich,p,old_train
    physical=PhysicalData(w,read_frame(scratch,"physical"),dec)
    if apply:
        fitted["physical"]=fit_physical(physical,rows,y)
        return fitted,dec
    samples=np.empty((2,len(physical.keys),len(pair.pairs)))
    trend=np.empty(samples.shape[1:])
    budgets=np.zeros(len(physical.keys))
    for tr,va in use_folds:
        ix=np.flatnonzero(physical.keys.id.isin(w.id.iloc[va]))
        models=fit_physical(physical,tr,y)
        samples[:,ix],trend[ix]=predict_physical(models,physical,ix)
        budgets[ix]=support_budget(w.iloc[tr],physical.keys.iloc[ix])
    u=adjusted(np.stack([reconcile(s,physical.scale,physical.pairs,len(dec)) for s in samples]))
    local=reconcile(trend,physical.scale,physical.pairs,len(dec))
    allowed=risk_allocation(physical,u,local,budgets)[physical.requested]
    out=choose_budget(pair,utilities,old_test[:,5],old_test[:,4].astype(int),allowed)
    return w[KEY].assign(chain=out),dec


def apply_one(w,tables,dec,fitted):
    p=tables["pieces"]
    if not len(p) or fitted.get("empty",False):
        return np.zeros(len(w),np.int8)
    rows=np.arange(len(w))
    old=r6_Features(w,tables["old"],tables["old_events"])
    prior=r6_soft(fitted["old"],old,rows)
    pair=PairData(w,p,tables["summary"],dec)
    rich=RichData(w,p,pair,tables["inventory"])
    u1=projected(predict_residual(fitted["residual"],rich,rows,prior),pair,rows)
    anchored=AnchorData(w,p,tables["anchors"],rich)
    u2=projected(predict_rich(fitted["anchors"],anchored,rows),pair,rows)
    del rich,anchored,old
    proxy=ProxyData(w,p,pair)
    u3=projected(predict_proxy(fitted["proxy"],proxy,rows),pair,rows)
    physical=PhysicalData(w,tables["physical"],dec)
    physrows=np.arange(len(physical.keys))
    samples,trend=predict_physical(fitted["physical"],physical,physrows)
    u=adjusted(np.stack([reconcile(s,physical.scale,physical.pairs,len(dec)) for s in samples]))
    local=reconcile(trend,physical.scale,physical.pairs,len(dec))
    budget=np.full(len(physrows),prior[0,5])
    allowed=risk_allocation(physical,u,local,budget)[physical.requested]
    return choose_budget(pair,[u1,u2,u3],prior[:,5],prior[:,4].astype(int),allowed)


def apply_to(root,scratch,trained,dec):
    if chain_count(root)!=len(dec) or not np.array_equal(families(root),dec):
        raise ValueError("training and application recipes differ")
    w=read_windows(root,len(dec))
    out=w[KEY].assign(chain=np.zeros(len(w),np.int8))
    positions=w.groupby("id",sort=False).indices
    for n,(wid,raw) in enumerate(aligned_records(root,set(positions),scratch,len(dec)),1):
        rr=positions[wid]
        part=w.iloc[rr].reset_index(drop=True)
        tables=well_tables(raw,wid,part.ya.tolist(),dec)
        out.loc[rr,"chain"]=apply_one(part,tables,dec,trained)
        if n%50==0:
            print(f"Applied to {n}/{len(positions)} wells",flush=True)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",type=Path,required=True)
    parser.add_argument("--apply",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=73)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out,prefix="chooser-") as tmp:
        scratch=Path(tmp)
        result,dec=fit_all(args.train,scratch,args.seed,args.apply is not None)
        if args.apply is not None:
            result=apply_to(args.apply,scratch,result,dec)
        # Create the final inode beside the destination. Scratch directories
        # can have a private ACL on Windows.
        pending=args.out/("choice-"+uuid.uuid4().hex+".pending")
        try:
            result.sort_values(KEY,ignore_index=True).to_parquet(pending,index=False)
            if os.name!="nt":
                pending.chmod(0o644)
            os.replace(pending,args.out/"choice.parquet")
        finally:
            if pending.exists():
                pending.unlink()
    print(f"Wrote {len(result)} window choices",flush=True)


if __name__=="__main__":
    main()
