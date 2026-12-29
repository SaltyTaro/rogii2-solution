"""Round 8 curve additions and paired replacements.

python port.py --train EXTRACT --out OUT [--seed 191]
python port.py --train EXTRACT --apply TARGET_FREE_EXTRACT --out OUT
"""
import os
import sys
sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "ARROW_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["OMP_NUM_THREADS"] = "3"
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


BINS = WIDTH // STEP


TAU = 4.0


KEY = ["id", "ya", "src", "c"]


def aligned_records(root, needed, scratch, k):
    """Zip files commonly use the same order. Spool mismatched records by well when needed."""
    csv.field_size_limit(2**31 - 1)
    pending = defaultdict(dict)
    seen = [set() for _ in range(k)]
    with ExitStack() as stack:
        readers = []
        for c in range(k):
            z = stack.enter_context(zipfile.ZipFile(root / f"src{c}.csv.zip"))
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
    def __init__(self, curve, sample=False):
        self.curve = curve
        self.sample = np.full(BINS,np.nan,np.float32) if sample else None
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
        if self.sample is not None:
            grid_mid = grid[:-1]+.5*STEP
            valid = (grid_mid>=lo)&(grid_mid<=hi)
            ii = np.arange(first,last+1)[valid]
            self.sample[ii] = np.interp(grid_mid[valid],y,x)
        edge = np.interp(grid, y, x)
        low, high = np.minimum(edge[:-1], edge[1:]), np.maximum(edge[:-1], edge[1:])
        start = np.r_[0, np.flatnonzero(np.diff(bins)) + 1]
        occupied = bins[start] - first
        low[occupied] = np.minimum(low[occupied], np.minimum.reduceat(x, start))
        high[occupied] = np.maximum(high[occupied], np.maximum.reduceat(x, start))
        sl = slice(first, last + 1)
        np.minimum(self.lo[sl], low, out=self.lo[sl])
        np.maximum(self.hi[sl], high, out=self.hi[sl])


def clip_part(blocks, c, xy, sample=False):
    """Clip a monotone polyline run to closed scoring windows (including both seam rows)."""
    x, y = xy.T
    if (np.diff(y) < 0).any():
        # The supplied curves run downwards. Preserve the geometry of reverse
        # stretches as separate monotone parts for compatible external inputs.
        turns = np.flatnonzero(np.diff(np.sign(np.diff(y))) != 0) + 1
        for a, b in zip(np.r_[0, turns], np.r_[turns, len(y) - 1]):
            if b > a:
                part = xy[a:b + 1]
                clip_part(blocks, c, part[::-1] if part[-1, 1] < part[0, 1] else part,sample)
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
            pieces[c] = Piece(c,sample)
        pieces[c].add(xx, yy - ya, full_height)


def chain_blocks(raw,sample=False,count=None):
    blocks = defaultdict(dict)
    for c, curve in enumerate(iter_curves(raw)):
        if count is not None:
            count[0]=c+1
        for present, points in itertools.groupby(curve, key=lambda v: v is not None):
            if present:
                part = np.asarray(list(points), dtype=np.float64)
                if len(part) >= 2:
                    clip_part(blocks, c, part,sample)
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


def physical_block(source, ya, extended=False, profiles=None):
    pieces, chain = [], []
    for j, blocks in enumerate(source):
        for p in blocks.pop(ya, {}).values():
            if p.arc >= 49 and np.isfinite(p.lo).any():
                pieces.append(p)
                chain.append(j)
    if not pieces:
        return None
    a = CurvesInBlock(dict(enumerate(pieces)))
    src = np.asarray(chain, np.int8)
    arc = a.props["arc"]
    d = {f"g_{k}": v for k, v in a.props.items()
         if k not in ("arc", "width", "xstd", "center", "rough", "top", "bottom", "short", "full")}
    d.update(ya=np.full(len(src), ya, np.int32), src=src, c=a.curve, g_arc=arc)
    both = a.present[:, 1:] & a.present[:, :-1]
    mid = np.zeros_like(a.lo)
    np.add(a.lo, a.hi, out=mid, where=a.present)
    mid *= .5
    if profiles is not None:
        profile=np.array([piece.sample for piece in pieces],np.float32)
        profiles[ya]=(src,a.curve,profile)
    if extended:
        first = np.argmax(a.present,axis=1)
        last = BINS-1-np.argmax(a.present[:,::-1],axis=1)
        ix = np.arange(len(src))
        for name, cols in (("start",first),("end",last)):
            d["g_"+name+"_x"] = mid[ix,cols]
            d["g_"+name+"_width"] = a.span[ix,cols]
        d["g_physical_x"] = a.props["center"]
        d["g_top"],d["g_bottom"] = a.props["top"],a.props["bottom"]
    for lag in (1, 4, 16):
        valid = a.present[:, lag:] & a.present[:, :-lag]
        inc = np.abs(mid[:, lag:] - mid[:, :-lag])
        den = np.maximum(1, valid.sum(axis=1))
        d[f"g_motion{lag}"] = (valid * np.minimum(150, inc)).sum(axis=1) / den
    d["g_thickness"] = ((a.span - 1) * a.present).sum(axis=1) / np.maximum(1, a.present.sum(axis=1))
    ab, _ = coverage(a, a, same=True)
    np.fill_diagonal(ab, 1)
    sim = 2 * ab * ab.T / np.maximum(1e-10, ab + ab.T)
    close = np.zeros_like(sim)
    rr, cc = np.nonzero(np.triu(sim > .002, 1))
    for i in range(0, len(rr), 96):
        row, col = rr[i:i+96], cc[i:i+96]
        valid = a.present[row] & a.present[col]
        distance = np.abs(mid[row] - mid[col])
        numerator = np.sum(valid / (1 + .25 * distance), axis=1)
        close[row, col] = numerator / np.maximum(1, (a.present[row] | a.present[col]).sum(axis=1))
    close += close.T
    np.fill_diagonal(close, 1)
    # A witness is an individual curve. Two fragments supported by different
    # base curves cannot collectively provide a single good instance match.
    all_ix = np.arange(len(src))
    base = all_ix[src == 6]
    geo_peer = np.full(len(src), -1, np.int32)
    for j in range(7):
        ix = all_ix[src == j]
        sub = sim[:, ix].copy()
        sub[ix, np.arange(len(ix))] = 0
        best = sub.max(axis=1, initial=0)
        ok = best > .005
        peer = np.full(len(src), -1, np.int32)
        pf = np.zeros((len(src), 4), np.float32)
        coverage_elsewhere = np.zeros(len(src), np.float32)
        if len(ix):
            best_ix = ix[sub.argmax(axis=1)]
            peer[ok] = a.curve[best_ix[ok]]
            pf[:, 0] = ab[all_ix, best_ix] * ok
            pf[:, 1] = ab[best_ix, all_ix] * ok
            pf[:, 2] = close[all_ix, best_ix] * ok
            sub[all_ix, sub.argmax(axis=1)] = 0
            pf[:, 3] = sub.max(axis=1)
            if len(base):
                # Extra support for the witness beyond the best existing base
                # representation. A missing instance and a better duplicate
                # have different values even at identical best similarity.
                coverage_elsewhere = (best - sim[np.ix_(all_ix, base)].max(axis=1)[best_ix]) * ok
        d[f"g_f{j}"], d[f"g_peer{j}"] = best, peer
        for n, vec in zip(("prec", "rec", "close", "second"), pf.T):
            d[f"g_{n}{j}"] = vec
        d[f"g_extra{j}"] = coverage_elsewhere
        if j == 6:
            geo_peer = peer
    # Exact Hungarian surrogate scores when each of the six observable
    # sources in turn acts as a reference. Replacements get the *difference*
    # for the same witness, including a possible change of assignment.
    # Use the cheaper one-to-one assignment first, then compare each candidate
    # with the best unoccupied witness or the witness occupied by its peer.
    for j in range(6):
        witness = all_ix[src == j]
        owner = np.full(len(witness), -1, np.int32)
        occupied = np.zeros(len(witness), np.float32)
        if len(base) and len(witness):
            ii, jj = linear_sum_assignment(sim[np.ix_(base, witness)], maximize=True)
            good = sim[base[ii], witness[jj]] >= .5
            owner[jj[good]] = a.curve[base[ii[good]]]
            occupied[jj[good]] = sim[base[ii[good]], witness[jj[good]]]
        agree = sim[:, witness]
        effective = np.where(agree >= .5, agree, 0)
        free_gain = (effective - occupied).max(axis=1, initial=0)
        old = np.where(geo_peer[:, None] == owner, occupied, 0).max(axis=1, initial=0)
        gain = (effective - np.where(geo_peer[:, None] == owner, 0, occupied)).max(axis=1, initial=0) - old
        d[f"g_new{j}"] = free_gain
        d[f"g_swap{j}"] = gain
        d[f"g_owned{j}"] = np.where(a.curve[:, None] == owner, occupied, 0).max(axis=1, initial=0) * (src == 6)
    return {k: np.asarray(value, np.int32 if k in ("ya", "src", "c") or k.startswith("g_peer")
                          else np.float32) for k, value in d.items()}


def physical_context(p):
    p = p.sort_values(["src", "c", "ya"], ignore_index=True)
    n = len(p)
    src, curve, ya = (p[k].to_numpy() for k in ("src", "c", "ya"))
    group = np.cumsum(np.r_[True, (src[1:] != src[:-1]) | (curve[1:] != curve[:-1])]) - 1
    mass = np.maximum(.03, p.g_height.to_numpy())
    track_mass = np.bincount(group, mass)[group]
    feats = {"g_track": np.log1p(track_mass)}
    local = np.arange(n)
    prev = np.maximum(local-1, 0)
    nxt = np.minimum(local+1, n-1)
    before = (group == group[prev]) & (ya == ya[prev]+WIDTH)
    after = (group == group[nxt]) & (ya == ya[nxt]-WIDTH)
    feats["g_adjacent"] = before.astype(np.float32) + after
    for j in (0, 2, 3, 4, 5, 6):
        f = p[f"g_f{j}"].to_numpy()
        num = np.bincount(group, mass*f)[group] - mass*f
        feats[f"g_else{j}"] = np.where(track_mass > mass+.015, num/np.maximum(.015, track_mass-mass), np.nan)
        near = before*mass[prev] + after*mass[nxt]
        feats[f"g_adj{j}"] = np.where(near > 0, (before*mass[prev]*f[prev] + after*mass[nxt]*f[nxt]) /
                                      np.maximum(.01, near), np.nan)
    out = pd.concat([p, pd.DataFrame(feats, dtype=np.float32)], axis=1)
    # Borrow context from a longer matching chain when the assembled base
    # has new curve IDs at cut boundaries.
    idx = pd.MultiIndex.from_frame(out[["ya", "src", "c"]])
    extra = {}
    for j in (0, 3, 4, 5):
        q = idx.get_indexer(pd.MultiIndex.from_arrays([ya, np.full(n,j), out[f"g_peer{j}"]]))
        ok = (q >= 0) & (out[f"g_f{j}"].to_numpy() > .30)
        for col in ("g_adj6", "g_else6", "g_track"):
            extra[f"{col}_via{j}"] = np.where(ok, out[col].to_numpy()[np.maximum(q,0)], np.nan)
    return pd.concat([out, pd.DataFrame(extra, dtype=np.float32)], axis=1)


def linked_context(p):
    """Follow a track across a boundary even if the assembler changed its ID.
    All windows here come from raw polylines, including unscored blocks."""
    ya,src,curve = (p[c].to_numpy() for c in ("ya","src","c"))
    n = len(p)
    groups = p.groupby("ya",sort=True).indices
    before = np.full(n,-1,np.int32)
    after = before.copy()
    cross = np.full((n,2,3),np.nan,np.float32)
    other_chain = (0,4,6)
    height = p.g_height.to_numpy()
    first, last, top, bottom, sw, ew = (p["g_"+name].to_numpy() for name in
        ("start_x","end_x","top","bottom","start_width","end_width"))
    for y,left in groups.items():
        right = groups.get(y+WIDTH)
        if right is None:
            continue
        lo,hi = left[bottom[left]>.84],right[top[right]<.16]
        if not len(lo) or not len(hi):
            continue
        dx = np.abs(last[lo,None]-first[hi])
        slack = np.minimum(12.,.20*(ew[lo,None]+sw[hi]))
        # Missing rows at the seam weaken an apparent lateral connection.
        distance = np.maximum(0,dx-slack) + 50*((1-bottom[lo,None])+top[hi])
        for r,chain in enumerate(other_chain):
            a,b = src[lo]==chain,src[hi]==chain
            if b.any():
                cross[lo,1,r] = np.minimum(150,distance[:,b].min(axis=1))
            if a.any():
                cross[hi,0,r] = np.minimum(150,distance[a].min(axis=0))
        for j in range(7):
            ii,jj = np.flatnonzero(src[lo]==j),np.flatnonzero(src[hi]==j)
            if not len(ii) or not len(jj):
                continue
            dist = distance[np.ix_(ii,jj)]
            identity = curve[lo[ii],None]==curve[hi[jj]]
            cost = np.where(identity,np.minimum(1.,dist),dist+1.)
            # Invalid distant pairs carry a fixed cost so a far outlier
            # cannot displace a convincing continuation in either direction.
            a,b = linear_sum_assignment(np.minimum(cost,30.))
            good = (cost[a,b]<25.) & (identity[a,b] | (dist[a,b]<22))
            a,b = lo[ii[a[good]]],hi[jj[b[good]]]
            after[a],before[b] = b,a
    extra = {}
    for k,j in enumerate(other_chain):
        for side,name in enumerate(("above","below")):
            extra[f"g_endpoint_{name}{j}"] = cross[:,side,k]
    for direction,connection in (("up",before),("down",after)):
        path = np.arange(n)
        den = np.zeros(n)
        sums = np.zeros((n,4))
        mats = p[["g_f6","g_f4","g_f0","g_second6"]].to_numpy()
        for lag in range(1,5):
            path = np.where(path>=0,connection[np.maximum(0,path)],-1)
            q = np.maximum(0,path)
            weight = np.where(path>=0,height[q]*(.72**(lag-1)),0.)
            den += weight
            sums += weight[:,None]*mats[q]
        extra["g_path_"+direction] = den
        for col,j in enumerate(("base","decoder","pipeline","double")):
            extra[f"g_path_{direction}_{j}"] = np.where(den>.045,sums[:,col]/np.maximum(.045,den),np.nan)
    # Base inventory for nearby depth blocks and lateral tracks. Weight
    # height continuously to avoid counting tiny seam remnants as full logs.
    x = p.g_physical_x.to_numpy()
    mass = np.minimum(1.,height/.80)
    by_key = {(y,j):ix[src[ix]==j] for y,ix in groups.items() for j in (0,3,4,5,6)}
    for j in (0,4,6):
        current = np.zeros(n,np.float32)
        near = np.zeros(n,np.float32)
        lane = np.zeros(n,np.float32)
        local_lane = np.zeros(n,np.float32)
        counts = {y:mass[by_key[y,j]].sum() for y in groups}
        median = np.median(list(counts.values()))
        for y,ix in groups.items():
            def lane_mass(rows):
                return np.exp(-np.minimum(20.,np.abs(x[ix,None]-x[rows])/45.)) @ mass[rows]
            for offset,weight in ((0,1.),(-1,1.),(1,1.),(-2,.65),(2,.65),(-3,.4),(3,.4)):
                key = (y+offset*WIDTH,j)
                if key not in by_key:
                    continue
                rows = by_key[key]
                if offset==0:
                    current[ix] = counts[y]
                    local_lane[ix] = lane_mass(rows)
                else:
                    near[ix] += weight*counts[key[0]]
                    lane[ix] += weight*lane_mass(rows)
            norm = sum(w for d,w in ((-1,1.),(1,1.),(-2,.65),(2,.65),(-3,.4),(3,.4))
                       if y+d*WIDTH in groups)
            near[ix] = near[ix]/norm if norm else np.nan
            lane[ix] = lane[ix]/norm if norm else np.nan
        extra[f"g_count_residual{j}"] = (current-near)/np.maximum(1.,near)
        extra[f"g_count_well{j}"] = (current-median)/max(1.,float(median))
        extra[f"g_lane_here{j}"] = local_lane
        extra[f"g_lane_change{j}"] = local_lane-lane
    # Route neighboring base confirmation through every available long witness.
    index = pd.MultiIndex.from_frame(p[["ya","src","c"]])
    for j in (0,3,4,5):
        ix = index.get_indexer(pd.MultiIndex.from_arrays([ya,np.full(n,j),p[f"g_peer{j}"]]))
        ok = (ix>=0)&(p[f"g_f{j}"].to_numpy()>.40)
        for direction in ("up","down"):
            val = extra[f"g_path_{direction}_base"]
            extra[f"g_{direction}_base_via{j}"] = np.where(ok,val[np.maximum(0,ix)],np.nan)
    return pd.concat([p,pd.DataFrame(extra,dtype=np.float32)],axis=1)


def geometry_wells(root, ids, scratch, extended=False, with_profiles=False):
    for ix, (wid, raw) in enumerate(aligned_records(root, set(ids), scratch, 7), 1):
        original=[0]
        source = [chain_blocks(s,with_profiles,original if i==6 else None) for i,s in enumerate(raw)]
        profiles={} if with_profiles else None
        ys = sorted(set().union(*(set(blocks) for blocks in source)))
        tables = [table for y in ys if (table := physical_block(source, y, extended, profiles)) is not None]
        if tables:
            p = physical_context(pd.DataFrame({k: np.concatenate([t[k] for t in tables]) for k in tables[0]}))
            if extended:
                p = linked_context(p)
            p.insert(0, "id", wid)
        else:
            p = empty_geometry(extended)
        p.attrs["original_curves"]=original[0]
        yield (wid,p,profiles) if with_profiles else (wid,p)
        if ix % 25 == 0:
            print(f"Computed physical geometry for {ix}/{len(ids)} wells", flush=True)


def empty_geometry(extended):
    # Preserve the numeric schema for wells consisting only of tiny points.
    sources=[defaultdict(dict) for _ in range(7)]
    clip_part(sources[0],0,np.array([[0.,0.],[0.,100.]]))
    p=physical_context(pd.DataFrame(physical_block(sources,0,extended)))
    if extended:
        p=linked_context(p)
    p=p.iloc[:0].copy()
    p.insert(0,"id",pd.Series(dtype="str"))
    return p


OBSERVABLE = ["n", "x_first", "y_first", "x_last", "y_last", "x_mean", "y_mean", "x_std", "rows", "horiz",
              "e_hit", *[f"e{i}" for i in range(8)], "e_spread", "p_mean", "p_min", "p_low",
              "q_mean", "q_min", "q_low", "r", "g", "b", "ink", "dup_c", "dup_share",
              *[f"sup_{i}" for i in range(7)], "n_sup"]


MODES = ["RGB", "1", "P", "RGBA"]


ACTIONS = ("add", "drop", "swap")


META = ["id", "ya", "kind", "src", "c", "base_c", "a_row", "b_row", "wcount", "scale"]


def index_peer(p, curve, src):
    index = pd.MultiIndex.from_frame(p[["ya", "src", "c"]])
    return index.get_indexer(pd.MultiIndex.from_arrays([p.ya, np.broadcast_to(src, len(p)), curve]))


def take_missing(values, index):
    return np.where(index >= 0, values[np.maximum(index, 0)], np.nan)


def one_well_actions(p, mode, geom=None):
    # The supplied training flags refer to the hidden zone. Physical length
    # alone defines eligibility on both sides.
    p = p.loc[p.n >= 50].sort_values(["ya", "src", "c"], ignore_index=True)
    if p.empty:
        return {}
    if p.duplicated(["ya", "src", "c"]).any():
        raise ValueError("duplicate piece key")
    if geom is not None:
        geom = geom.drop(columns="id")
        p = p.merge(geom, on=["ya", "src", "c"], how="left", sort=False, validate="one_to_one")
    n = len(p)
    pos = np.arange(n)
    src = p.src.to_numpy()
    window, win = np.unique(p.ya.to_numpy(), return_inverse=True)
    nw = len(window)
    active = np.zeros((nw, 7), np.float32)
    np.add.at(active, (win, src), 1)
    count = active[win, 6]
    count_scale = np.maximum(1., count)
    v = {c: p[c].to_numpy(dtype=np.float32) for c in OBSERVABLE}
    basic_peer = index_peer(p, p.dup_c, 6)
    other_base = np.flatnonzero(src == 6)
    same = src == 6
    f = {c: v[c] for c in ("x_std", "horiz", "e_hit", "e_spread", "p_mean", "p_min",
                              "p_low", "q_mean", "q_min", "q_low", "ink", "dup_share", "n_sup")}
    f["nlog"] = np.log1p(v["n"])
    f["density"] = np.log((v["n"] + 10) / (v["rows"] + 10))
    f["rows"] = v["rows"] / WIDTH
    f["ytop"] = (p.y_first.to_numpy()-p.ya.to_numpy()) / WIDTH
    f["ybottom"] = (p.y_last.to_numpy()-p.ya.to_numpy()) / WIDTH
    f["ycenter"] = (p.y_mean.to_numpy()-p.ya.to_numpy()) / WIDTH
    f["xcenter"] = v["x_mean"]
    f["drift"] = np.abs(v["x_first"] - v["x_last"])
    f["r_minus_g"] = v["r"] - v["g"]
    f["b_minus_g"] = v["b"] - v["g"]
    f["colorfulness"] = np.ptp(np.column_stack([v[c] for c in "rgb"]), axis=1)
    f["map_difference"] = v["p_mean"] - v["q_mean"]
    f["src"] = src
    f["base_count"] = count
    f["own_inventory"] = active[win,src] / count_scale
    f["own_overlap"] = np.column_stack([v[f"sup_{j}"] for j in range(7)])[pos, src]
    support = np.column_stack([v[f"sup_{j}"] for j in range(6)])
    # Include observed support by other curves of one's own recipe separately.
    # For family votes the piece supplies one vote for itself.
    votes = support.copy()
    votes[pos[~same], src[~same]] = 1
    for j in range(6):
        f[f"vote{j}"] = votes[:,j]
        f[f"inventory{j}"] = (active[win,j] - count) / count_scale
    f["pipeline_vote"] = votes[:,:4].mean(axis=1)
    f["decoder_vote"] = votes[:,4:].mean(axis=1)
    f["base_coverage"] = v["sup_6"]
    f["distributed"] = v["sup_6"] - v["dup_share"]
    for i, m in enumerate(MODES):
        f[f"mode_{m}"] = np.full(n, mode == m)
    # Context of the active base inventory in this physical band.
    for col in ("e_spread", "p_low", "q_low", "horiz", "ink", "rows", "colorfulness", "pipeline_vote", "decoder_vote"):
        val = f[col]
        ok = same & np.isfinite(val)
        total = np.bincount(win[ok], weights=val[ok], minlength=nw)
        base_mean = total[win] / np.maximum(1, np.bincount(win[ok], minlength=nw)[win])
        f["relative_"+col] = val - base_mean
    # Match a base curve back to pieces which cite it. This approximates
    # symmetric overlap without relying on the label-specific present flag.
    length = v["n"]
    peer_length = take_missing(length, basic_peer)
    ratio = length / np.maximum(1, peer_length)
    cover = v["dup_share"]
    reverse = np.minimum(1., cover*ratio)
    sym = np.nan_to_num(2*cover*reverse / np.maximum(.0001, cover+reverse))
    f["dup_sym"] = sym
    f["dup_back"] = reverse
    for j in range(6):
        use = (src==j) & (basic_peer>=0)
        best = np.zeros(n, np.float32)
        np.maximum.at(best, basic_peer[use], sym[use])
        f[f"base_witness{j}"] = take_missing(best, np.where(same, pos, basic_peer))
    # Horizontal lanes and colour distances to a different active base curve.
    # All comparisons stay inside one band.
    near_x = np.full(n, np.nan, np.float32)
    near_e = near_x.copy()
    near_color = near_x.copy()
    relative_x = near_x.copy()
    x = v["x_mean"]
    embedding = np.column_stack([v[f"e{i}"] for i in range(8)])
    color = np.column_stack([v[c] for c in "rgb"])
    for group in p.groupby("ya", sort=False).indices.values():
        b = group[same[group]]
        if not len(b):
            continue
        xx = np.abs(x[group,None] - x[b])
        ee = np.linalg.norm(embedding[group,None,:]-embedding[b], axis=2)
        cc = np.linalg.norm(color[group,None,:]-color[b], axis=2)
        excluded = (group[:, None] == b)
        for output, arr in ((near_x,xx), (near_e,ee), (near_color,cc)):
            arr[excluded | ~np.isfinite(arr)] = np.inf
            out = arr.min(axis=1)
            output[group] = np.where(np.isfinite(out), out, np.nan)
        relative_x[group] = (x[group] - x[b].min()) / max(40., float(np.ptp(x[b])))
    f.update(near_x=near_x, near_embedding=near_e, near_color=near_color, relative_x=relative_x)
    if geom is not None:
        for col in geom:
            if col.startswith("g_") and not col.startswith("g_peer"):
                f[col] = p[col].to_numpy()
        if "g_f6" in f:
            for family, sources in (("pipeline",range(4)),("decoder",range(4,6))):
                for name in ("f","close","new","swap","owned","second"):
                    matrix = np.column_stack([f[f"g_{name}{j}"] for j in sources])
                    if name in ("f","close"):
                        for t,j in enumerate(sources):
                            matrix[src==j,t] = 1.
                    f[f"g_{family}_{name}"] = matrix.mean(axis=1)
                    # Each candidate has at least one independent family
                    # witness. The source's vote for its own proposal is tautological.
                    usable = np.stack([src!=j for j in sources],axis=1)
                    f[f"g_external_{family}_{name}"] = np.sum(np.where(usable,matrix,0),axis=1)/usable.sum(axis=1)
    for j in range(8):
        f[f"e{j}"] = v[f"e{j}"]
    def make(kind, ai, bi, scale):
        ix = bi if kind == "drop" else ai
        k = len(ix)
        if not k:
            return None
        cols = {col: np.asarray(vals[ix], np.float32) for col, vals in f.items()}
        if kind != "drop":
            # The alternative and the corresponding base piece are evaluated
            # against exactly the same physical and model witnesses.
            peer = bi if kind == "swap" else basic_peer[ix]
            other = np.maximum(0, peer)
            for col in ("nlog", "rows", "xcenter", "x_std", "ytop", "ybottom", "ycenter", "horiz",
                        "e_spread", "e_hit", "p_mean", "p_low", "q_mean", "q_low", "ink", "colorfulness",
                        "pipeline_vote", "decoder_vote", "own_overlap", "distributed", "dup_share", "density",
                        "g_adjacent", "g_track", "g_motion1", "g_thickness", "g_long_part", "g_duplicate"):
                if col in f:
                    cols["diff_"+col] = np.where(peer>=0, f[col][ix]-f[col][other], np.nan).astype(np.float32)
            for j in range(6):
                if geom is not None:
                    # Self is a perfect copy when evaluating source j as a
                    # witness. Independent support appears in the other columns.
                    for prefix in ("g_f", "g_close", "g_second"):
                        if prefix+str(j) not in f:
                            continue
                        val = f[prefix+str(j)]
                        left = np.where(src[ix]==j, 1 if prefix != "g_second" else val[ix], val[ix])
                        cols[f"diff_{prefix}{j}"] = np.where(peer>=0, left-val[other], np.nan).astype(np.float32)
            cols["peer_own_overlap"] = take_missing(f["own_overlap"],peer).astype(np.float32)
            cols["peer_coverage"] = take_missing(v["sup_6"],peer).astype(np.float32)
            cols["embedding_gap"] = np.where(peer>=0,np.linalg.norm(embedding[ix]-embedding[other],axis=1),np.nan)
            cols["endpoint_gap"] = np.where(peer>=0, np.abs(v["x_first"][ix]-v["x_first"][other]) +
                                           np.abs(v["x_last"][ix]-v["x_last"][other]), np.nan)
            if geom is not None and kind=="swap":
                changed = np.maximum(.025, np.asarray(scale))
                for col in ("p_mean","q_mean","p_low","q_low","e_spread","horiz","ink","x_std","nlog"):
                    cols["local_change_"+col] = cols["diff_"+col] / changed
                for family, sources in (("pipeline",range(4)),("decoder",range(4,6))):
                    for name in ("f","close"):
                        names = [f"diff_g_{name}{j}" for j in sources]
                        if all(c in cols for c in names):
                            diffs = np.column_stack([cols[c] for c in names])
                            use = np.column_stack([src[ix]!=j for j in sources])
                            cols[f"independent_{family}_{name}"] = np.where(use,diffs,0).sum(axis=1)/use.sum(axis=1)
        cols["dispute"] = np.asarray(scale,np.float32)
        base_c = np.full(k,-1,np.int32) if kind=="add" else p.c.to_numpy()[bi]
        rid = p["_row"].to_numpy()
        meta = pd.DataFrame(dict(id=np.full(k,p.id.iat[0]), ya=p.ya.to_numpy()[ix], kind=kind,
                                 src=src[ix], c=p.c.to_numpy()[ix], base_c=base_c,
                                 a_row=np.full(k,-1) if kind=="drop" else rid[ai],
                                 b_row=np.full(k,-1) if kind=="add" else rid[bi],
                                 wcount=count[ix], scale=scale))
        return meta, pd.DataFrame(cols, dtype=np.float32)
    chain = np.flatnonzero(~same)
    # A close unrelated base trace can coexist with the candidate. Include
    # partial coverage and length mismatches in addition to uncovered pieces.
    can_add = ((cover<.985) | (sym<.90) | (v["sup_6"]-cover>.035) | (basic_peer<0))
    if geom is not None and "g_f6" in f:
        can_add |= (f["g_f6"] < .90)
    ai = chain[can_add[chain]]
    first = basic_peer[chain]
    ok = (first>=0) & (cover[chain]>.025)
    si, bi = chain[ok], first[ok]
    if geom is not None and "g_peer6" in p:
        geo_peer = index_peer(p, p.g_peer6.fillna(-1).astype(np.int32), 6)[chain]
        ok = (geo_peer >= 0) & (geo_peer != first) & (f["g_f6"][chain] > .20)
        si, bi = np.r_[si,chain[ok]], np.r_[bi,geo_peer[ok]]
    # Identical resampled pieces are equivalent even if they came from
    # different source indices. Retain real endpoint and subpixel changes.
    different = np.zeros(len(si),bool)
    for col in ("n", "x_mean", "x_std", "rows", "horiz", "x_first", "x_last", "p_mean", "q_mean"):
        different |= v[col][si] != v[col][bi]
    si, bi = si[different], bi[different]
    change = np.maximum.reduce([1-sym[si], np.abs(f["rows"][si]-f["rows"][bi]),
                                np.minimum(1., np.abs(v["x_mean"][si]-v["x_mean"][bi]) / 24),
                                np.minimum(1., np.abs(v["x_std"][si]-v["x_std"][bi]) / 16)])
    actions = dict(add=make("add", ai, None, np.ones(len(ai))),
                   drop=make("drop", None, other_base, np.ones(len(other_base))),
                   swap=make("swap", si, bi, np.clip(change, .008, 1)))
    return {k:val for k,val in actions.items() if val is not None}


def metric_score(F, indices, ng):
    if not len(indices):
        return 0.
    sub = F[indices]
    r,c = linear_sum_assignment(sub, maximize=True)
    values = sub[r,c]
    return float(values[values>=.5].sum() / (.5*(ng+len(indices))))


def training_targets(actions, windows, source):
    # _row maps to the original parquet row, independently of group or sort
    # order. F and zone-aware presence are used only inside this routine.
    out = {}
    for kind, (meta, x) in actions.items():
        gain = np.zeros(len(meta),np.float32)
        native = np.zeros_like(gain)
        for (wid, ya), position in meta.groupby(["id","ya"],sort=False).indices.items():
            window = windows.get((wid,ya))
            if window is None:
                gain[position] = np.nan
                native[position] = np.nan
                continue
            rows = window["rows"]
            present = window["present"]
            ng = window["ng"]
            F = window["F"]
            current = (source[rows]==6) & present
            original = np.flatnonzero(current)
            base = metric_score(F, original, ng)
            lookup = {int(r): j for j,r in enumerate(rows)}
            ai = meta.a_row.to_numpy()[position]
            bi = meta.b_row.to_numpy()[position]
            for pos, a, b in zip(position,ai,bi):
                select = current.copy()
                if b >= 0:
                    select[lookup[b]] = False
                if a >= 0:
                    ia = lookup[a]
                    select[ia] = present[ia]
                ix = np.flatnonzero(select)
                delta = metric_score(F, ix, ng) - base
                native[pos] = delta
                gain[pos] = delta * max(.5, .5*(ng+len(ix)))
        out[kind] = (gain,native)
    return out


def read_wells(root):
    frame = pd.read_csv(root/"wells.csv", usecols=["id","mode"], dtype=str)
    if frame.id.duplicated().any():
        raise ValueError("duplicate well")
    return frame.set_index("id")["mode"]


def write_parts(actions, writers, directory, labels=None):
    for name, (meta, x) in actions.items():
        if labels is not None:
            meta = meta.assign(target=labels[name][0], native=labels[name][1])
        # Give the model feature describing the source its own name.
        x = x.rename(columns={"src":"recipe"})
        frame = pd.concat([meta, x], axis=1)
        table = pa.Table.from_pandas(frame, preserve_index=False)
        if name not in writers:
            writers[name] = pq.ParquetWriter(directory/f"{name}.parquet", table.schema, compression="zstd")
        writers[name].write_table(table)


def split_wells(ids, seed):
    ids = np.array(sorted(ids))
    folds = GroupKFold(5,shuffle=True,random_state=seed)
    return [(ids[tr],ids[va]) for tr,va in folds.split(ids,groups=ids)]


def features_for(cols, family):
    ignore = set(META + ["target","native"])
    result = [c for c in cols if c not in ignore]
    if family == "simple":
        result = [c for c in result if not c.startswith(("g_","diff_g_"))]
    return result


def matrix_from_parquets(sources):
    width=sum(len(cols) for path,cols in sources)
    size=pq.ParquetFile(sources[0][0]).metadata.num_rows
    matrix=np.empty((size,width),np.float32)
    first=0
    for path,cols in sources:
        file=pq.ParquetFile(path)
        if file.metadata.num_rows!=size:
            raise ValueError("feature tables differ in length")
        row=0
        for batch in file.iter_batches(batch_size=8192,columns=cols,use_threads=False):
            value=batch.to_pandas().to_numpy(dtype=np.float32)
            matrix[row:row+len(value),first:first+len(cols)]=value
            row+=len(value)
        first+=len(cols)
    return matrix


def fit_models(x, m, ix, kind, well_size, modes, family):
    y = m.target.to_numpy()[ix].astype(np.float64)
    scale = m.scale.to_numpy()[ix]
    ids = m.id.to_numpy()[ix]
    nwindow = pd.Series(ids).map(well_size).to_numpy()
    weight = np.clip(np.sqrt(32 / np.maximum(1, nwindow)),.5,3)
    # Reflect per-well, then per-window, metric weights. Damp both effects
    # so rare, sparse wells do not dominate individual tree leaves.
    weight *= np.clip((4 / np.maximum(1, m.wcount.to_numpy()[ix]))**.38,.4,1.7)
    seen = modes.reindex(np.unique(ids)).value_counts()
    mix = {"RGB":.569, "1":.192, "P":.184, "RGBA":.051}
    mode_weight = {mode: np.clip(np.sqrt(.5+.5*mix.get(mode,0)*seen.sum()/number), .7, 2.)
                   for mode,number in seen.items()}
    weight *= pd.Series(ids).map(modes).map(mode_weight).to_numpy()
    params = dict(objective="regression", max_bin=63, learning_rate=.045, lambda_l2=8.,
                  feature_fraction=.76,bagging_fraction=.87,bagging_freq=3,deterministic=True,
                  force_col_wise=True,num_threads=3,verbosity=-1,histogram_pool_size=75,
                  feature_pre_filter=False)
    models = []
    # ix is a sorted set of row indices. Full application can reuse the
    # original contiguous feature matrix when every row has a training target.
    xx = x if len(ix)==len(x) else np.ascontiguousarray(x[ix], dtype=np.float32)
    for member,(leaves,minimum,iters) in enumerate(((15,85,225),(30,135,290))):
        stabilize = .06 + .94*np.sqrt(scale) if kind=="swap" and member==1 else np.ones_like(scale)
        train_y = np.clip(y/stabilize,-2.5,2.5)
        wt = weight*np.sqrt(stabilize)
        ds = lgb.Dataset(xx, label=train_y, weight=wt/wt.mean(), params={"max_bin":63,"feature_pre_filter":False})
        model = lgb.train(dict(params,num_leaves=leaves,min_data_in_leaf=minimum,seed=1501+member*343),
                          ds,num_boost_round=iters)
        models.append(model)
        del ds
    return models


def predict_models(models, x, m, kind):
    out = []
    for member,model in enumerate(models):
        value = model.predict(x, num_threads=3)
        if kind=="swap" and member==1:
            value *= .06+.94*np.sqrt(m.scale.to_numpy())
        out.append(value.astype(np.float32))
    return np.column_stack(out)


def train_actions(scratch, root, seed, family="physical", full=False, pred_path=None, kinds=ACTIONS):
    modes = read_wells(root)
    with open(root/"windows.pkl","rb") as file:
        windows = pickle.load(file)
    well_size = pd.Series([wid for wid,_ in windows],dtype=str).value_counts()
    del windows
    ids = list(well_size.index)
    splits = split_wells(ids,seed) if not full else [(ids,[])]
    output, fitted = [], {}
    for kind in kinds:
        path = scratch/f"{kind}.parquet"
        if not path.exists():
            continue
        table = pq.ParquetFile(path)
        cols = features_for(table.schema_arrow.names,family)
        meta = pd.read_parquet(path,columns=META+["target","native"])
        x = matrix_from_parquets([(path,cols)])
        ok = np.isfinite(meta.target.to_numpy())
        preds = np.full((len(x),2),np.nan,np.float32)
        for k,(tr,va) in enumerate(splits,1):
            ix = np.flatnonzero(ok & meta.id.isin(tr).to_numpy())
            if not len(ix):
                continue
            models = fit_models(x,meta,ix,kind,well_size,modes,family)
            if full:
                fitted[kind] = (cols,models)
            else:
                jx = np.flatnonzero(meta.id.isin(va).to_numpy())
                if len(jx):
                    preds[jx] = predict_models(models, x[jx],meta.iloc[jx],kind)
            print(f"{family} {kind} fit {k}/{len(splits)} ({len(ix)} training actions)",flush=True)
        if not full:
            meta["pred0"], meta["pred1"] = preds.T
            output.append(meta.drop(columns="target"))
        del x,meta
        gc.collect()
    if full:
        return fitted
    pred = (pd.concat(output,ignore_index=True) if output else
            pd.DataFrame(columns=META+["native","pred0","pred1"]))
    if pred_path is not None:
        pred.to_parquet(pred_path,index=False,compression="zstd")
    return pred


class CurveComparison:
    def __init__(self,p,geo,mode):
        p = p.loc[p.n>=50].sort_values(["ya","src","c"],ignore_index=True)
        p = p.merge(geo.drop(columns="id"),on=["ya","src","c"],how="left",validate="one_to_one")
        self.p,self.mode = p,mode
        n=len(p)
        self.src=p.src.to_numpy()
        ix=np.arange(n)
        self.peers=np.full((n,7),-1,np.int32)
        cols={}
        for j in range(7):
            self.peers[:,j]=index_peer(p,p[f"g_peer{j}"].fillna(-1).astype(np.int32),j)
            self.peers[self.src==j,j]=ix[self.src==j]
        for name in ("horiz","x_mean","x_std","ink","e_hit","e_spread","p_mean","p_min","p_low",
                     "q_mean","q_min","q_low","x_first","x_last","g_steady","g_thickness","g_seam",
                     "g_npart","g_vertex_rate","g_long_part","g_height","g_motion1","g_motion4","g_motion16"):
            cols[name]=p[name].to_numpy(dtype=np.float32)
        for name in ("y_first","y_mean","y_last"):
            cols[name]=((p[name]-p.ya)/WIDTH).to_numpy(dtype=np.float32)
        cols["r_g"]=(p.r-p.g).to_numpy()
        cols["b_g"]=(p.b-p.g).to_numpy()
        cols["logn"]=np.log1p(p.n.to_numpy(dtype=np.float32))
        cols["row_span"]=p.rows.to_numpy()/WIDTH
        cols["density"]=np.log((p.n.to_numpy()+10)/(p.rows.to_numpy()+10))
        cols["own_overlap"]=p[[f"sup_{j}" for j in range(7)]].to_numpy()[ix,self.src]
        self.sim=p[[f"g_f{j}" for j in range(7)]].to_numpy(copy=True)
        self.close=p[[f"g_close{j}" for j in range(7)]].to_numpy(copy=True)
        self.sim[ix,self.src],self.close[ix,self.src]=1,1
        group=pd.MultiIndex.from_frame(p[["ya","n","x_mean","x_std","horiz","y_mean","p_mean","q_mean"]]).factorize()[0]
        self.group=group
        member=np.zeros((group.max(initial=-1)+1,7),np.float32)
        member[group,self.src]=1
        for j in range(7):
            cols[f"support{j}"]=self.sim[:,j]
            cols[f"close{j}"]=self.close[:,j]
            cols[f"copy{j}"]=member[group,j]
        for j in range(8):
            cols[f"e{j}"]=p[f"e{j}"].to_numpy()
        self.cols=cols
        self.index=pd.MultiIndex.from_frame(p[["ya","src","c"]])

    def pairs(self):
        n,k=self.peers.shape
        row=np.broadcast_to(np.arange(n)[:,None],(n,k))
        use=(self.peers>=0)&(self.peers!=row)&(self.sim>.12)
        a,b=row[use],self.peers[use]
        use=self.group[a]!=self.group[b]
        a,b=a[use],b[use]
        # Retain a single physical pair when several finished chains copied
        # it verbatim. Source memberships are explicit input features.
        first=self.group[a]<self.group[b]
        a,b=np.where(first,a,b),np.where(first,b,a)
        gid=self.group[a].astype(np.int64)*(n+1)+self.group[b]
        keep=np.unique(gid,return_index=True)[1]
        return a[keep],b[keep]

    def requested(self,meta):
        keys=pd.MultiIndex.from_frame(meta[["ya","src","c"]])
        a=self.index.get_indexer(keys)
        b=self.index.get_indexer(pd.MultiIndex.from_arrays([meta.ya,np.full(len(meta),6),meta.base_c]))
        if (a<0).any() or (b<0).any():
            raise ValueError("missing replacement in physical comparison")
        return a,b

    def features(self,a,b):
        features={}
        for key,val in self.cols.items():
            features["d_"+key]=val[a]-val[b]
            features["m_"+key]=.5*(val[a]+val[b])
        def directed(matrix):
            ab=self.peers[a,self.src[b]]==b
            ba=self.peers[b,self.src[a]]==a
            return np.maximum(np.where(ab,matrix[a,self.src[b]],0),np.where(ba,matrix[b,self.src[a]],0))
        f=directed(self.sim)
        close=directed(self.close)
        scale=np.maximum.reduce([1-f,.60*(1-close),np.minimum(1.,np.abs(features["d_x_mean"])/20),
                                 np.minimum(1.,np.abs(features["d_x_std"])/18),np.abs(features["d_row_span"])])
        scale=np.clip(scale,.012,1)
        features["sim"],features["close"],features["disagreement"]=f,close,scale
        for name in ("p_mean","q_mean","ink","e_spread","logn","horiz","x_std","p_low","q_low"):
            features["d_disputed_"+name]=features["d_"+name]/np.maximum(.03,scale)
        for j in MODES:
            features["mode_"+j]=np.full(len(a),self.mode==j)
        return pd.DataFrame(features,dtype=np.float32),scale

    def labels(self,a,b,windows,source):
        smooth=np.zeros(len(a),np.float32)
        exact=smooth.copy()
        y=self.p.ya.to_numpy()
        wid=self.p.id.iat[0]
        original=self.p["_row"].to_numpy()
        for ya,idx in pd.Series(y[a]).groupby(y[a],sort=False).indices.items():
            v=windows.get((wid,ya))
            if v is None:
                smooth[idx]=np.nan
                exact[idx]=np.nan
                continue
            rows,F,present,ng=v["rows"],v["F"],v["present"],v["ng"]
            lookup={r:i for i,r in enumerate(rows)}
            avail=[(source[rows]==j)&present for j in range(7)]
            totals=[metric_score(F,np.flatnonzero(k),ng)*.5*(ng+k.sum()) for k in avail]
            q=F.max(axis=1,initial=0)*present
            soft=q*(.25+.75*np.clip((q-.35)/.30,0,1))
            for i in idx:
                ia,ib=lookup[original[a[i]]],lookup[original[b[i]]]
                ja,jb=self.src[a[i]],self.src[b[i]]
                smooth[i]=soft[ia]-soft[ib]
                deltas=[]
                for j,remove,add,sign in ((ja,ia,ib,-1),(jb,ib,ia,1)):
                    mask=avail[j].copy()
                    mask[remove],mask[add]=False,present[add]
                    selected=np.flatnonzero(mask)
                    total=metric_score(F,selected,ng)*.5*(ng+len(selected))
                    change=total-totals[j]
                    # If the zone only counts one member, retain the
                    # denominator cost that the exact replacement entails.
                    if present[ia]!=present[ib]:
                        change-=.5*(len(selected)-avail[j].sum())*totals[j]/max(.5,.5*(ng+avail[j].sum()))
                    deltas.append(sign*change)
                exact[i]=np.mean(deltas)
        return smooth,exact


def append_comparison(writer,name,d,x,folder):
    frame=pd.concat([d.reset_index(drop=True),x.reset_index(drop=True)],axis=1)
    table=pa.Table.from_pandas(frame,preserve_index=False)
    if name not in writer:
        writer[name]=pq.ParquetWriter(folder/(name+".parquet"),table.schema,compression="zstd")
    writer[name].write_table(table)


def predict_comparison(models,x,cols):
    signed=np.array([c.startswith("d_") for c in cols])
    reverse=x.copy()
    reverse[:,signed]*=-1
    scale=x[:,cols.index("disagreement")]
    out=[]
    for i,model in enumerate(models):
        prediction=.5*(model.predict(x,num_threads=3)-model.predict(reverse,num_threads=3))
        factor=.05+.95*np.sqrt(scale) if i==0 else .14+.86*np.sqrt(scale)
        out.append(prediction*factor)
    return np.column_stack(out).astype(np.float32)


def fit_comparison(folder,ids,seed,full=False,profile_folder=None):
    path=folder/"comparison_train.parquet"
    cols=[c for c in pq.ParquetFile(path).schema_arrow.names if c not in ("id","ya","smooth","exact")]
    meta=pd.read_parquet(path,columns=["id","ya","smooth","exact"])
    sources=[(path,cols)]
    extra=[]
    if profile_folder is not None:
        profile_path=profile_folder/"profile_train.parquet"
        check=pd.read_parquet(profile_path,columns=["id","ya"])
        if not meta[["id","ya"]].equals(check):
            raise ValueError("misaligned training profiles")
        extra=[c for c in pq.ParquetFile(profile_path).schema_arrow.names if c not in ("id","ya")]
        sources.append((profile_path,extra))
    x=matrix_from_parquets(sources)
    cols=cols+extra
    # Deterministic balanced orientation. Prediction takes the antisymmetric
    # component by evaluating both orientations.
    rng=np.random.default_rng(5119)
    sign=rng.choice(np.array([-1.,1.],np.float32),len(x))
    for j,k in enumerate(cols):
        if k.startswith("d_"):
            x[:,j]*=sign
    splits=[(ids,[])] if full else split_wells(ids,seed)
    if not full:
        req=folder/"comparison_swaps.parquet"
        key=pd.read_parquet(req,columns=KEY+["base_c"])
        sources=[(req,[c for c in cols if c not in extra])]
        if profile_folder is not None:
            profile_req=profile_folder/"profile_swaps.parquet"
            if not key.equals(pd.read_parquet(profile_req,columns=KEY+["base_c"])):
                raise ValueError("misaligned replacement profiles")
            sources.append((profile_req,extra))
        requested=matrix_from_parquets(sources)
        preds=np.full((len(key),2),np.nan,np.float32)
    nwin=meta[["id","ya"]].drop_duplicates().groupby("id").size()
    weights=np.clip(np.sqrt(30/meta.id.map(nwin).to_numpy()),.5,3)
    scale=x[:,cols.index("disagreement")]
    smooth,exact=meta.smooth.to_numpy(),meta.exact.to_numpy()
    for k,(tr,va) in enumerate(splits,1):
        ix=np.flatnonzero(meta.id.isin(tr).to_numpy()&np.isfinite(smooth))
        xx=x if len(ix)==len(x) else np.ascontiguousarray(x[ix])
        models=[]
        for i,(leaves,iters,min_leaf) in enumerate(((18,260,90),(31,300,120))):
            y=smooth[ix] if i==0 else (.25*smooth[ix]+.75*exact[ix])
            factor=.05+.95*np.sqrt(scale[ix]) if i==0 else .14+.86*np.sqrt(scale[ix])
            wt=weights[ix]*np.sqrt(factor)
            ds=lgb.Dataset(xx,label=np.clip(sign[ix]*y/factor,-2.75,2.75),weight=wt/wt.mean(),
                           params={"max_bin":63})
            model=lgb.train(dict(objective="regression",max_bin=63,learning_rate=.043,
                                 num_leaves=leaves,min_data_in_leaf=min_leaf,lambda_l2=7.,
                                 feature_fraction=.76,bagging_fraction=.90,bagging_freq=3,seed=821+i,
                                 num_threads=3,verbosity=-1,deterministic=True,force_col_wise=True,histogram_pool_size=75),
                            ds,num_boost_round=iters)
            models.append(model)
            del ds
        if full:
            return cols,models
        jx=np.flatnonzero(key.id.isin(va))
        preds[jx]=predict_comparison(models,requested[jx],cols)
        print(f"Finished curve comparison fold {k} ({len(ix)} distinct training pairs)",flush=True)
        del xx,model,models
        gc.collect()
    key["quality0"],key["quality1"]=preds.T
    return key


def proximity(x,y):
    """Distance to each of the two incident interpolated witness segments."""
    dx=x-y
    d2=dx*dx
    step=np.diff(y,axis=1)
    norm=STEP**2+step*step
    for sl,delta in ((slice(None,-1),step),(slice(1,None),-step)):
        off=dx[:,sl]
        alpha=np.clip(off*delta/norm,0,1)
        cost=(off-alpha*delta)**2+(alpha*STEP)**2
        d2[:,sl]=np.fmin(d2[:,sl],cost)
    return np.nan_to_num(1/(1+d2/9),nan=0.)


class BandProfiles:
    def __init__(self,comp,indices,data):
        n=len(indices)
        self.x=np.full((n+1,BINS),np.nan,np.float32)
        if data is not None:
            src,c,mat=data
            ix=pd.MultiIndex.from_arrays([src,c]).get_indexer(pd.MultiIndex.from_frame(comp.p.iloc[indices][["src","c"]]))
            ok=np.flatnonzero(ix>=0)
            self.x[ok]=mat[ix[ok]]
        local=np.full(len(comp.p),n,np.int32)
        local[indices]=np.arange(n)
        mapped=comp.peers[indices]
        self.peer=np.where(mapped>=0,local[np.maximum(0,mapped)],n)
        self.evidence=np.zeros((n,7,BINS),np.float32)
        for j in range(7):
            self.evidence[:,j]=proximity(self.x[:n],self.x[self.peer[:,j]])
        self.valid=np.isfinite(self.x)
        dx=np.abs(np.diff(self.x,axis=1,prepend=self.x[:,:1]))
        self.mass=self.valid*(1+np.minimum(10.,np.nan_to_num(dx,nan=0)/STEP))
        self.shape={}
        for lag in (1,4):
            left=np.roll(self.x,lag,axis=1)
            right=np.roll(self.x,-lag,axis=1)
            left[:,:lag]=np.nan
            right[:,-lag:]=np.nan
            self.shape["speed"+str(lag)]=np.nan_to_num(np.minimum(80,np.abs(right-left)/(2*lag)),nan=0.)
            self.shape["bend"+str(lag)]=np.nan_to_num(np.minimum(90,np.abs(2*self.x-left-right)/lag),nan=0.)

    def compare(self,a,b):
        sa=proximity(self.x[a],self.x[b])
        sb=proximity(self.x[b],self.x[a])
        wa=self.mass[a]*(1-sa)
        wb=self.mass[b]*(1-sb)
        dena=np.maximum(1e-5,wa.sum(axis=1))
        denb=np.maximum(1e-5,wb.sum(axis=1))
        share_a=wa.sum(axis=1)/np.maximum(1,self.mass[a].sum(axis=1))
        share_b=wb.sum(axis=1)/np.maximum(1,self.mass[b].sum(axis=1))
        out={}
        def pair(name,left,right):
            out["d_strip_"+name]=left-right
            out["m_strip_"+name]=.5*(left+right)
        def disputed(name,l,r):
            pair(name,(wa*l).sum(axis=1)/dena,(wb*r).sum(axis=1)/denb)
        pair("share",share_a,share_b)
        pair("extra",(wa*~self.valid[b]).sum(axis=1)/dena,(wb*~self.valid[a]).sum(axis=1)/denb)
        mass=(wa+wb).reshape(len(a),8,-1).sum(axis=2)
        out["strip_peak"]=mass.max(axis=1)/np.maximum(1e-5,mass.sum(axis=1))
        out["strip_edge"]=(mass[:,0]+mass[:,-1])/np.maximum(1e-5,mass.sum(axis=1))
        common=sa*sb
        equal=common.sum(axis=1)
        out["strip_common"]=equal/np.maximum(1,(self.valid[a]|self.valid[b]).sum(axis=1))
        for name,mat in self.shape.items():
            disputed(name,mat[a],mat[b])
        offset=np.nan_to_num(self.x[a]-self.x[b],nan=0)
        weight=(wa+wb)*self.valid[a]*self.valid[b]
        out["d_strip_offset"]=(weight*np.clip(offset,-90,90)).sum(axis=1)/np.maximum(1e-5,weight.sum(axis=1))
        for j in range(6):
            la,lb=self.evidence[a,j].copy(),self.evidence[b,j].copy()
            disputed("free"+str(j),la,lb)
            pa,pb=self.peer[a,j],self.peer[b,j]
            # The parts on which both proposals agree identify the common
            # witness. Compare its two continuations only on disputed rows.
            choose_left=((common*(la-lb)).sum(axis=1)>=0)
            same=pa==pb
            left=np.flatnonzero(~same&choose_left&(equal>1.))
            right=np.flatnonzero(~same&~choose_left&(equal>1.))
            if len(left):
                lb[left]=proximity(self.x[b[left]],self.x[pa[left]])
            if len(right):
                la[right]=proximity(self.x[a[right]],self.x[pb[right]])
            disputed("anchor"+str(j),la,lb)
            out["strip_shared"+str(j)]=same.astype(np.float32)
        return out


def profile_features(comp,profiles,a,b):
    ya=comp.p.ya.to_numpy()
    blocks=comp.p.groupby("ya",sort=False).indices
    out={}
    for y,ix in pd.Series(ya[a]).groupby(ya[a],sort=False).indices.items():
        rows=blocks[y]
        band=BandProfiles(comp,rows,profiles.get(y))
        local=np.full(len(comp.p),-1,np.int32)
        local[rows]=np.arange(len(rows))
        for j in range(0,len(ix),128):
            sub=ix[j:j+128]
            cols=band.compare(local[a[sub]],local[b[sub]])
            for name,val in cols.items():
                if name not in out:
                    out[name]=np.empty(len(a),np.float32)
                out[name][sub]=val
    return pd.DataFrame(out,dtype=np.float32)


def anchors(p, geo=None):
    small = p[KEY+["dup_c","dup_share","x_mean","x_std","y_mean","rows","x_first","x_last"]].copy()
    small["y_mean"] -= small.ya
    if geo is not None:
        gcols = [name for j in (0,4,5,6) for name in (f"g_peer{j}", f"g_f{j}")]
        if all(c in geo for c in gcols):
            small = small.merge(geo[KEY+gcols], on=KEY, how="left",validate="one_to_one")
    for j in (0,4,5,6):
        if f"g_f{j}" in small:
            same = np.where(small[f"g_f{j}"] >= .45,small[f"g_peer{j}"],-1)
        elif j == 6:
            same = np.where(small.dup_share >= .65,small.dup_c,-1)
        else:
            same = np.full(len(small),-1)
        small[f"anchor{j}"] = np.where(small.src==j, small.c, same).astype(np.int32)
    return small[KEY+["x_mean","x_std","y_mean","rows","x_first","x_last"]+[f"anchor{j}" for j in (0,4,5,6)]]


def attach_anchors(pred, p, geo=None):
    return pred.merge(anchors(p,geo),on=KEY,how="left",validate="many_to_one")


def menu_for(pred, kinds=ACTIONS, limit=3, risk=.55, count_margin=.065, swap_margin=.006):
    """Build disjoint menu slots before thresholding, so nulls can move
    the same accepted action types among eligible slots in their own well."""
    p = pred[pred.kind.isin(kinds)].copy()
    if p.empty:
        return p.assign(priority=np.empty(0),accept=np.empty(0,bool))
    v = p[["pred0","pred1"]].to_numpy()
    est = np.mean(v,axis=1) - risk*np.std(v,axis=1)
    kind = p.kind.to_numpy()
    swap = kind=="swap"
    margin = np.where(swap,swap_margin*(.40+1.6*np.sqrt(p.scale.to_numpy())),count_margin)
    count_delta = np.select([kind=="add",kind=="drop"],[.5,-.5],default=0)
    score = (est-margin) / np.maximum(1.,p.wcount.to_numpy()+count_delta)
    p["priority"] = score
    p = p.loc[np.isfinite(score)].sort_values(
        ["id","ya","priority","kind","src","c","base_c"],ascending=[True,True,False,True,True,True,True],
        kind="stable",ignore_index=True)
    if p.empty:
        return p.assign(accept=np.empty(0,bool))
    ar = p[["anchor0","anchor4","anchor5","anchor6"]].to_numpy(dtype=np.int32)
    centers = p[["x_mean","x_std","y_mean","rows","x_first","x_last"]].to_numpy(dtype=np.float32)
    b = p.base_c.to_numpy()
    source = p.src.to_numpy()
    curve = p.c.to_numpy()
    selected = []
    for ix in p.groupby(["id","ya"],sort=False).indices.values():
        wins = []
        for row in ix:
            clash = False
            for prev in wins:
                if (b[row]>=0 and b[row]==b[prev]) or (source[row]==source[prev] and curve[row]==curve[prev]):
                    clash = True
                    break
                if np.any((ar[row]>=0)&(ar[row]==ar[prev])):
                    clash = True
                    break
                dx, ds, dy, dh, dx0, dx1 = np.abs(centers[row]-centers[prev])
                if (dx<7 and ds<8 and dy<180 and dh<300 and min(dx0,dx1)<20):
                    clash = True
                    break
            if not clash:
                wins.append(row)
                if len(wins)>=limit:
                    break
        selected.extend(wins)
    p = p.iloc[selected].reset_index(drop=True)
    p["accept"] = p.priority > 0
    return p


def edits_from_menu(menu):
    selected = menu.loc[menu.accept].copy()
    selected["add_src"] = np.where(selected.kind=="drop",-1,selected.src)
    selected["add_c"] = np.where(selected.kind=="drop",-1,selected.c)
    selected["priority"] = np.round(selected.priority.to_numpy(dtype=np.float64),9)
    cols = KEY+["add_src","add_c","base_c","priority"]
    add = selected.loc[selected.kind!="drop",cols]
    drop = selected.loc[selected.kind!="add",cols].copy()
    drop["src"] = 6
    drop["c"] = drop.base_c
    edits = pd.concat([add,drop],ignore_index=True).astype(
        {"id":"str","ya":"int64","src":"int64","c":"int64","add_src":"int64","add_c":"int64",
         "base_c":"int64","priority":"float64"})
    if edits.duplicated(KEY).any():
        raise ValueError("incompatible simultaneous actions")
    return edits.sort_values(KEY,ignore_index=True)


def combine_estimates(direct,comparison=None,credit=None):
    p=direct.copy()
    if comparison is not None:
        cols=KEY+["base_c"]
        p=p.merge(comparison,on=cols,how="left",validate="many_to_one")
        ix=(p.kind=="swap") & p.quality0.notna()
        for j in (0,1):
            col="pred"+str(j)
            p.loc[ix,col]=.45*p.loc[ix,col]+.55*p.loc[ix,"quality"+str(j)]
    if credit is not None:
        p=p.merge(credit,on=KEY+["kind"],how="left",validate="many_to_one")
        ix=(p.kind!="swap") & p.credit0.notna()
        for j in (0,1):
            col="pred"+str(j)
            p.loc[ix,col]=.45*p.loc[ix,col]+.55*p.loc[ix,"credit"+str(j)]
    return p


def guarded_counts(pred,piece_table,geo,guard):
    p=pred.copy()
    drop=p.kind=="drop"
    add=p.kind=="add"
    p=p.loc[~(drop & (p.wcount<=1))].copy()
    if guard=="none":
        return p
    cols=["g_f6","g_path_up_base","g_path_down_base","g_count_residual6","g_count_well6",
          "g_lane_change6","g_up_base_via0","g_down_base_via0","g_up_base_via4","g_down_base_via4",
          "g_up_base_via5","g_down_base_via5","g_owned0","g_owned1","g_owned2","g_owned3","g_owned4","g_owned5"]
    b=geo[KEY+cols]
    f=p[KEY].merge(b,on=KEY,how="left",validate="many_to_one")
    record=piece_table[KEY+["dup_share","sup_6"]]
    f=p[KEY].merge(record,on=KEY,validate="many_to_one").join(f.drop(columns=KEY))
    add=(p.kind=="add").to_numpy()
    drop=(p.kind=="drop").to_numpy()
    # Relax for an empty base band, where a single addition is monotone.
    # Near-window continuation is computed from physical raw polylines.
    adj=np.stack([f.g_path_up_base,f.g_path_down_base],axis=1)
    bridge=np.max(np.where(np.isfinite(adj),adj,-1.),axis=1)
    deficit=f.g_count_residual6.to_numpy()<-.07
    lower=f.g_lane_change6.to_numpy()<-.20
    extra=f.g_count_residual6.to_numpy()>.07
    surplus=f.g_lane_change6.to_numpy()>.20
    routed=f[[f"g_{d}_base_via{j}" for d in ("up","down") for j in (0,4,5)]].to_numpy()
    weak=(np.isfinite(routed)&(routed<.45)).sum(axis=1)>=2
    ownership=f[[f"g_owned{j}" for j in range(6)]].to_numpy()
    unclaimed=(ownership<.45).sum(axis=1)>=3
    # Repeated whole-track annotation guesses get a larger margin than
    # temporary discrepancies in the same track or in the neighboring count.
    quiet_add=(~(deficit|lower|(bridge>.65))) & (p.wcount.to_numpy()>0)
    quiet_drop=~(extra|surplus|weak|unclaimed)
    high_cost=1./np.maximum(1.,p.wcount.to_numpy())
    penalty=np.where(add,quiet_add*.15+.08*high_cost,np.where(drop,quiet_drop*.15+.10*high_cost,0))
    for j in (0,1):
        p["pred"+str(j)]-=penalty
    return p


def physical_slots(geo, original_count, limit=3):
    if len(geo)==0:
        return {}
    blocks=np.sort(geo.ya.unique())
    room=max(0,300-int(original_count))
    if os.environ.get("ROGII_NOROOM")=="1":   # the 300-curve cap is a per-WINDOW cap (slotpack.py): no well budget
        room=limit*len(blocks)
    if room>=limit*len(blocks):
        return {y:limit for y in blocks}
    if room==0:
        return {y:0 for y in blocks}
    candidate=geo[geo.src<6].reset_index(drop=True)
    if candidate.empty:
        return {}
    s=candidate.src.to_numpy()
    raw=candidate[[f"g_swap{j}" for j in range(6)]].to_numpy()
    new=candidate[[f"g_new{j}" for j in range(6)]].to_numpy()
    independent=np.arange(6)!=s[:,None]
    swap_vote=np.sum(np.where(independent,np.clip(raw,-.15,1),0),axis=1)/5
    add_vote=np.sum(np.where(independent,new,0),axis=1)/5
    near=candidate[["g_path_up_base","g_path_down_base"]].to_numpy()
    continuity=np.max(np.where(np.isfinite(near),near,0),axis=1)
    f=candidate.g_f6.to_numpy()
    close=candidate.g_close6.to_numpy()
    swap=np.where(f>.15,np.maximum(0,swap_vote)+.020*np.sqrt(np.maximum(0,1-close)),0.)
    add=np.maximum(0,add_vote-.38)*(.25+.75*continuity)
    strength=np.maximum(swap,add)
    anchor=np.where(f>.40,candidate.g_peer6,-2-np.floor(candidate.g_physical_x/24)).astype(np.int64)
    events=pd.DataFrame(dict(ya=candidate.ya,anchor=anchor,value=strength))
    best=events.groupby(["ya","anchor"],as_index=False).value.max().sort_values(
        ["ya","value","anchor"],ascending=[True,False,True])
    best["slot"]=best.groupby("ya").cumcount()
    best=best[best.slot<limit].copy()
    active=geo[geo.src==6].groupby("ya").size()
    best["value"]=(best.value+.002) / (np.sqrt(np.maximum(1,best.ya.map(active).fillna(1))) *
                                       (1+.55*best.slot))
    ranked=best.sort_values(["value","ya","slot"],ascending=[False,True,True]).head(room)
    return ranked.groupby("ya").size().to_dict()


def trim_menu(menu,allocation):
    # With standalone count-changing withdrawals excluded, every menu slot
    # needs exactly one new curve. Each paired replacement stays atomic.
    if (menu.kind=="drop").any():
        raise ValueError("capacity allocation expects only additions and replacements")
    keep=np.zeros(len(menu),bool)
    for (wid,y),ix in menu.groupby(["id","ya"],sort=False).indices.items():
        keep[ix[:allocation.get((wid,y),0)]]=True
    return menu.loc[keep].reset_index(drop=True)


USE_PROFILES = True


ENFORCE_CAP = False


PORT_KINDS = ("add","swap")


def context_columns():
    pc=KEY+["dup_c","dup_share","sup_6","x_mean","x_std","y_mean","rows","x_first","x_last"]
    gc=KEY+[f"g_{field}{j}" for j in (0,4,5,6) for field in ("peer","f")]
    gc+=["g_path_up_base","g_path_down_base","g_count_residual6","g_count_well6","g_lane_change6",
         *[f"g_{d}_base_via{j}" for j in (0,4,5) for d in ("up","down")],
         *[f"g_owned{j}" for j in range(6)]]
    return pc,list(dict.fromkeys(gc))


def prepare_port(root,scratch,full):
    modes=read_wells(root)
    p=pd.read_parquet(root/"pieces.parquet",columns=KEY+OBSERVABLE)
    p["_row"]=np.arange(len(p))
    groups=p.groupby("id",sort=False).indices
    with open(root/"windows.pkl","rb") as file:
        wins=pickle.load(file)
    ids=sorted({wid for wid,y in wins})
    source=p.src.to_numpy()
    pc,gc=context_columns()
    contexts,geometry_context=[],[]
    allocations={}
    writers={}
    try:
        for item in geometry_wells(root,groups,scratch,extended=True,with_profiles=USE_PROFILES):
            wid,geo=item[:2]
            profiles=item[2] if USE_PROFILES else None
            obs=p.iloc[groups[wid]]
            actions=one_well_actions(obs,modes.loc[wid],geo)
            actions={k:actions[k] for k in PORT_KINDS if k in actions}
            labels=training_targets(actions,wins,source)
            write_parts(actions,writers,scratch,labels)
            if not full:
                contexts.append(obs[pc].copy())
                geometry_context.append(geo[gc].copy())
                alloc=physical_slots(geo,geo.attrs["original_curves"])
                allocations.update({(wid,y):n for y,n in alloc.items()})
            if not (obs.n>=50).any():
                continue
            comp=CurveComparison(obs,geo,modes.loc[wid])
            a,b=comp.pairs()
            if len(a):
                x,scale=comp.features(a,b)
                smooth,exact=comp.labels(a,b,wins,source)
                keys=comp.p.iloc[a][["id","ya"]].reset_index(drop=True)
                append_comparison(writers,"comparison_train",keys.assign(smooth=smooth,exact=exact),x,scratch)
            aa=bb=np.empty(0,np.int32)
            if not full and "swap" in actions:
                meta=actions["swap"][0]
                aa,bb=comp.requested(meta)
                x,_=comp.features(aa,bb)
                append_comparison(writers,"comparison_swaps",meta[KEY+["base_c"]],x,scratch)
            if USE_PROFILES and len(a)+len(aa):
                strip=profile_features(comp,profiles,np.r_[a,aa],np.r_[b,bb])
                if len(a):
                    append_comparison(writers,"profile_train",keys,strip.iloc[:len(a)],scratch)
                if len(aa):
                    append_comparison(writers,"profile_swaps",meta[KEY+["base_c"]],strip.iloc[len(a):],scratch)
    finally:
        for writer in writers.values():
            writer.close()
    if not full:
        obs=pd.concat(contexts,ignore_index=True)
        geo=pd.concat(geometry_context,ignore_index=True)
        return ids,obs,geo,allocations
    return ids,None,None,None


def make_decisions(direct,quality,obs,geo,allocation):
    p=combine_estimates(direct,quality)
    p=guarded_counts(p,obs,geo,"support")
    p=attach_anchors(p,obs,geo)
    menu=menu_for(p,PORT_KINDS,3,.55,.065,.003)
    return trim_menu(menu,allocation) if ENFORCE_CAP else menu


def partition_observations(root,scratch):
    # One parquet scan. A full test image collection may have many more
    # blocks than the cropped labelled collection. Keep only one well's
    # pieces and geometry in memory at application time.
    file=pq.ParquetFile(root/"pieces.parquet")
    shards={}
    offset=0
    for i,batch in enumerate(file.iter_batches(batch_size=24000,columns=KEY+OBSERVABLE,use_threads=False)):
        p=batch.to_pandas()
        p["_row"]=np.arange(offset,offset+len(p))
        offset+=len(p)
        for wid,part in p.groupby("id",sort=False):
            name=hashlib.sha256(wid.encode()).hexdigest()
            path=scratch/f"apply-{name}-{i}.parquet"
            part.to_parquet(path,index=False,compression="zstd")
            shards.setdefault(wid,[]).append(path)
    return shards


def empty_edits():
    frame=pd.DataFrame({k:pd.Series(dtype="str" if k=="id" else "int64") for k in KEY+["add_src","add_c","base_c"]})
    frame["priority"]=pd.Series(dtype="float64")
    return frame


def apply_port(root,scratch,direct_models,comparison):
    modes=read_wells(root)
    shards=partition_observations(root,scratch)
    output=[]
    for item in geometry_wells(root,shards,scratch,extended=True,with_profiles=USE_PROFILES):
        wid,geo=item[:2]
        obs=pd.concat([pd.read_parquet(path) for path in shards[wid]],ignore_index=True)
        actions=one_well_actions(obs,modes.loc[wid],geo)
        meta=[]
        quality=None
        for kind in PORT_KINDS:
            if kind not in actions or kind not in direct_models:
                continue
            m,x=actions[kind]
            cols,models=direct_models[kind]
            x=x.rename(columns={"src":"recipe"})[cols].to_numpy(dtype=np.float32)
            v=predict_models(models,np.ascontiguousarray(x),m,kind)
            meta.append(m.assign(pred0=v[:,0],pred1=v[:,1]))
            if kind=="swap" and comparison is not None:
                comp=CurveComparison(obs,geo,modes.loc[wid])
                a,b=comp.requested(m)
                x,_=comp.features(a,b)
                if USE_PROFILES:
                    x=pd.concat([x,profile_features(comp,item[2],a,b)],axis=1)
                cols,models=comparison
                q=predict_comparison(models,np.ascontiguousarray(x[cols].to_numpy(dtype=np.float32)),cols)
                quality=m[KEY+["base_c"]].assign(quality0=q[:,0],quality1=q[:,1])
        if meta:
            q=physical_slots(geo,geo.attrs["original_curves"])
            allocation={(wid,y):n for y,n in q.items()}
            menu=make_decisions(pd.concat(meta,ignore_index=True),quality,obs,geo,allocation)
            output.append(edits_from_menu(menu))
    edits=pd.concat(output,ignore_index=True).sort_values(KEY,ignore_index=True) if output else empty_edits()
    return edits


def write_edits(frame,path):
    schema=pa.schema([("id",pa.string()),("ya",pa.int64()),("src",pa.int64()),("c",pa.int64()),
                      ("add_src",pa.int64()),("add_c",pa.int64()),("base_c",pa.int64()),("priority",pa.float64())])
    table=pa.Table.from_pandas(frame.sort_values(KEY,ignore_index=True),schema=schema,preserve_index=False)
    pq.write_table(table.replace_schema_metadata(None),path,compression="zstd")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",type=Path,required=True)
    parser.add_argument("--apply",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=73,help="random seed for the five well-grouped OOF folds")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    full=args.apply is not None
    with tempfile.TemporaryDirectory(dir=args.out,prefix="curve-fit-") as tmp:
        scratch=Path(tmp)
        ids,obs,geo,alloc=prepare_port(args.train,scratch,full)
        direct=train_actions(scratch,args.train,args.seed,full=full)
        quality=None
        if (scratch/"comparison_train.parquet").exists() and (full or (scratch/"comparison_swaps.parquet").exists()):
            quality=fit_comparison(scratch,ids,args.seed,full=full,profile_folder=scratch if USE_PROFILES else None)
        if full:
            result=apply_port(args.apply,scratch,direct,quality)
        elif len(direct):
            menu=make_decisions(direct,quality,obs,geo,alloc)
            result=edits_from_menu(menu)
        else:
            result=empty_edits()
        # A temporary directory can have an owner-only ACL on Windows.
        # Create the final parquet under the output directory's inherited ACL.
        pending=args.out/(".edits-"+os.urandom(12).hex()+".parquet")
        try:
            write_edits(result,pending)
            if os.name!="nt":
                os.chmod(pending,0o644)
            os.replace(pending,args.out/"edits.parquet")
        finally:
            pending.unlink(missing_ok=True)
    print(f"Wrote {len(result)} edit keys",flush=True)


if __name__ == "__main__":
    main()
