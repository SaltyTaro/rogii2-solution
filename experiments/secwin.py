"""Section boundaries, second version (2026-12-15): exact rows from the boundary network, then the curves beside the
boundary are made to agree with the neighbouring window of the same section.

A scan often holds several log sections (main pass, repeat section ...). Annotated curves end at a boundary and new
ones start, so (1) our curves are cut there; (2) the 1,600-row window around a boundary was judged as ONE window by
every selection stage, so good traces of either section were dropped in it, and a cut can leave two traces of one
curve: at the window border, each final piece from next door must go on up to the boundary (ext: a pool trace that
follows it and several sources share; copy: ours runs there, but fewer times than next door) and a piece without a
partner that repeats another one goes (drop); swap: ours leaves the path the sources agree on.

  cands   NAME --net N [--set test] [--pool P] --out T     candidate boundaries (peaks of the network) + features; on b12
                                                           also the measured gain of every cut
  ops     NAME --cands T --thr x ...                       operations at the accepted boundaries + features (+ gains)
  fit / apply: experiments/secwin_fit.py

All work is local to the boundary window; every other window keeps its score.
"""
import argparse
import glob
import json
import os
import sys
import time
import zipfile
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multiplicity as MU  # noqa: E402
import sections as S  # noqa: E402
from multiplicity import DATA, MAIN, M, W, parse, read_sub  # noqa: E402

CTX = 400           # rows of the neighbouring window that must agree
R = 5.0             # px: one trace follows another
BIN = 4
BIG = 1e9


# ------------------------------------------------------------------------------------------------------ small tools
def clip_part(a, lo, hi):
    """The polyline a inside lo <= y <= hi, as polylines. Vertices are inserted where a segment crosses a limit, so a long
    straight segment without a vertex inside the range is kept (multiplicity.clip_part loses it)."""
    y = a[:, 1]
    y0, y1 = y.min(), y.max()
    if y0 >= lo and y1 <= hi:
        return [a]
    if y1 < lo or y0 > hi:
        return []
    idx, pts = [], []
    for v in (lo, hi):
        k = np.flatnonzero((y[:-1] - v) * (y[1:] - v) < 0)                # segments strictly crossing the limit
        if len(k):
            t = (v - y[k]) / (y[k + 1] - y[k])
            idx.append(k + t)
            pts.append(np.column_stack([a[k, 0] + t * (a[k + 1, 0] - a[k, 0]), np.full(len(k), v)]))
    if idx:
        o = np.argsort(np.concatenate([np.arange(len(a)), *idx]), kind="stable")
        a = np.concatenate([a, *pts])[o]
        y = a[:, 1]
    ins = (y >= lo) & (y <= hi)
    e = np.flatnonzero(np.diff(np.concatenate([[0], ins.astype(np.int8), [0]])))
    return [a[i:j] for i, j in zip(e[::2], e[1::2]) if j - i >= 2]


def clip(c, lo, hi):
    """The curve (list of parts) inside lo <= y <= hi."""
    return [q for p in c for q in clip_part(p, lo, hi)]


def sampled(parts):
    parts = [p for p in parts if len(p) > 1]
    return M._sample_curve(parts)[0] if parts else np.zeros((0, 2))


def share(p, t):
    if t is None or not len(p):
        return 0.0
    d, _ = t.query(p, distance_upper_bound=R)
    return float(np.isfinite(d).mean())


def inrows(p, a, b):
    return p[(p[:, 1] >= a) & (p[:, 1] <= b)]


def peaks(z, thr, sep):
    """Peaks of a 1-D probability sequence, at least sep bins apart: [(bin, value)]."""
    k = np.flatnonzero(z >= thr)
    out = []
    if not len(k):
        return out
    o = k[np.argsort(-z[k], kind="stable")]
    used = np.zeros(len(z), bool)
    for i in o:
        if not used[i]:
            out.append((int(i), float(z[i])))
            used[max(i - sep, 0):i + sep + 1] = True
    return sorted(out)


def net_peaks(npz, thr=.03, sep=12):
    """Boundaries of one scan from the network's output: list of dict(r = first row of the lower section, ra = last row
    of the upper one, pb, pa, wid = rows with P > half the peak)."""
    b, a = npz["b"].astype(np.float32), npz["a"].astype(np.float32)
    out = []
    for k, v in peaks(b, thr, sep):
        lo, hi = max(k - 2, 0), min(k + 3, len(b))
        w = b[lo:hi] ** 2
        r = float((w * (np.arange(lo, hi) + .5)).sum() / w.sum() * BIN)
        i0 = max(k - 300 // BIN, 0)
        s = a[i0:k + 3]
        j = int(s.argmax())
        n = 1
        while k - n >= 0 and b[k - n] > v / 2:
            n += 1
        m = 1
        while k + m < len(b) and b[k + m] > v / 2:
            m += 1
        ra = (i0 + j + .5) * BIN if s[j] > .3 * v else r - 2
        out.append(dict(r=r, ra=min(float(ra), r), pb=v, pa=float(s[j]), wid=(n + m - 1) * BIN))
    return out


# ------------------------------------------------------------------------------------------------------ the window
def split_rows(c, r, ra, reach=14):
    """Where a curve is cut at the boundary (ra .. r): (last row of the upper part, first row of the lower part). Inside
    its own gap when it has one there, else right above r."""
    ys = []
    for p in c:
        ys.append((p[:, 1].min(), p[:, 1].max()))
    ys.sort()
    g0, best = None, None
    end = -BIG
    for a, b in ys:
        if end > -BIG and a > end + 2:                           # a gap (end, a)
            if a >= ra - reach and end <= r + reach:
                if best is None or a - end > best[1] - best[0]:
                    best = (end, a)
        end = max(end, b)
    del g0
    return best if best else (np.floor(r) - 1, np.floor(r))


def window_pieces(curves, ya, bounds):
    """Pieces of the curves in the window [ya, ya + W] cut at its boundaries (dicts with r, ra, ascending): dict(slot,
    seg, a, b = row range, parts, crossed). Leftovers of a few rows beside the cut are dropped (dust = 1)."""
    out = []
    for k, c in enumerate(curves):
        w = clip(c, ya, ya + W)
        if not w:
            continue
        rng = [(-BIG, BIG)]
        for bd in bounds:
            a0, b0 = rng[-1]
            ins = [p for p in clip(w, max(a0, ya), min(b0, ya + W))]
            y = [v for p in ins for v in (p[:, 1].min(), p[:, 1].max())]
            if y and min(y) < bd["r"] - 1 and max(y) > bd["r"] + 1:
                u, d = split_rows(ins, bd["r"], bd["ra"])
            else:                                                # on one side only
                u, d = (np.floor(bd["r"]) - 1, np.floor(bd["r"])) if not y or max(y) <= bd["r"] + 1 else (min(y) - 1, min(y))
                if y and max(y) <= bd["r"] + 1:
                    u, d = max(max(y), u), max(max(y), u) + 1
            rng[-1] = (a0, u)
            rng.append((d, b0))
        segs = []
        for s, (a0, b0) in enumerate(rng):
            q = clip(w, max(a0, ya), min(b0, ya + W))
            if q:
                segs.append((s, a0, b0, q))
        for s, a0, b0, q in segs:
            y = np.concatenate([p[:, 1] for p in q])
            dust = len(segs) > 1 and any(y.min() > bd["r"] - 14 and y.max() < bd["r"] + 14 for bd in bounds)
            out.append(dict(slot=k, seg=s, a=a0, b=b0, parts=q, crossed=int(len(segs) > 1), dust=int(dust)))
    return out


def edge_of(p, edge):
    if not len(p):
        return None
    d = np.abs(p[:, 1] - edge)
    if d.min() > 10:
        return None
    return float(np.median(p[d <= d.min() + 6, 0])), p[d <= 14]


def border_match(A, B, reach=8.0):
    """One-to-one pairs (i, j) of pieces that meet at the window border."""
    if not A or not B:
        return []
    C = np.full((len(A), len(B)), 1e3)
    for i, (xi, pi) in enumerate(A):
        t = cKDTree(pi)
        for j, (xj, pj) in enumerate(B):
            d = t.query(pj, distance_upper_bound=reach)[0].min()
            if np.isfinite(d):
                C[i, j] = min(abs(xi - xj), 30.0) + d
    r, c = linear_sum_assignment(C)
    return [(int(i), int(j)) for i, j in zip(r, c) if C[i, j] < 999]


class PixelMap:
    """P of the pixel model (v19l maps) along point sets; b12 maps are cut to the zone crop (offsets in crops.csv)."""
    def __init__(self, wid, zips, off):
        self.m, self.off = None, off
        for zp in zips:
            with zipfile.ZipFile(zp) as z:
                if f"{wid}.png" in z.NameToInfo:
                    self.m = cv2.imdecode(np.frombuffer(z.read(f"{wid}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
                    break

    def mean(self, p):
        if self.m is None or not len(p):
            return -1.0
        x, y = np.rint(p[:, 0] - self.off[0]).astype(int), np.rint(p[:, 1] - self.off[1]).astype(int)
        k = (y >= 0) & (y < self.m.shape[0]) & (x >= 1) & (x < self.m.shape[1] - 1)
        if not k.any():
            return -1.0
        x, y = x[k], y[k]
        return float(np.maximum(np.maximum(self.m[y, x - 1], self.m[y, x]), self.m[y, x + 1]).mean() / 255)


def window_ops(curves, pool, ya, bounds, others, Q=None, pm=None):
    """Pieces of the boundary window and the proposed operations. curves / pool: clipped near the window already. Q:
    {(pool curve, window): (q-hat of the selector, mean P, q10 of P)}; pm: PixelMap."""
    Q = Q or {}
    none = (np.nan, np.nan, np.nan)
    P = window_pieces(curves, ya, bounds)
    P = [q for q in P if not q["dust"]]
    for q in P:
        q["pts"] = sampled(q["parts"])
    P = [q for q in P if len(q["pts"]) >= 2]
    ops = []
    rs = [bd["r"] for bd in bounds]
    poolpts = None
    for seg, side in ((0, "up"), (len(bounds), "dn")):
        if side == "up":
            a, b, edge, nb = ya, rs[0], ya, (ya - CTX, ya - 1)
        else:
            a, b, edge, nb = rs[-1], ya + W, ya + W, (ya + W + 1, ya + W + CTX)
        if any(nb[0] - 1 < o < nb[1] + 1 for o in others):
            continue
        N = []
        for k, c in enumerate(curves):
            p = sampled(clip(c, *nb))
            if len(p) >= 60:
                e = edge_of(p, edge)
                if e:
                    N.append((k, p, e, cKDTree(p)))
        mine = [i for i, q in enumerate(P) if q["seg"] == seg]
        Se = [(i, e) for i, e in ((i, edge_of(P[i]["pts"], edge)) for i in mine) if e]
        pairs = border_match([n[2] for n in N], [e for _, e in Se])
        hasN = {i for i, _ in pairs}
        mate = {Se[j][0]: i for i, j in pairs}
        tree = {i: cKDTree(P[i]["pts"]) for i in mine}
        allS = cKDTree(np.concatenate([P[i]["pts"] for i in mine])) if mine else None
        info = dict(seg=seg, side=side, rows=b - a, nN=len(N), nS=len(mine), nSe=len(Se), npair=len(pairs))
        C = []
        if b - a >= 50 and N:
            if poolpts is None:
                poolpts = [sampled(c) for c in pool]
            for i, sp in enumerate(poolpts):
                q, t = inrows(sp, a + .5, b - 1.), inrows(sp, *nb)
                if len(q) < 50 or len(t) < 60 or np.abs(q[:, 1] - edge).min() > 10:
                    continue
                tt = cKDTree(t)
                sup = np.array([min(share(t, n[3]), share(n[1], tt)) for n in N])
                if sup.max() < .6:
                    continue
                qn = Q.get((i, ya - W if side == "up" else ya + W), none)
                C.append(dict(i=i, q=q, tree=cKDTree(q), sup=sup, qn=qn[0], pn=qn[1], qs=Q.get((i, ya), none)[0]))
            for c in C:
                mt = [d for d in C if min(share(c["q"], d["tree"]), share(d["q"], c["tree"])) > .6]
                c["ns"] = len(mt)
                v = [d["qn"] for d in mt if d["qn"] == d["qn"]]
                c["qm"], c["qx"] = (float(np.median(v)), float(max(v))) if v else (np.nan, np.nan)
        best = {}
        for ni in range(len(N)):
            v = [((c["ns"], len(c["q"])), k) for k, c in enumerate(C) if c["sup"][ni] >= .6]
            if v:
                best[ni] = C[max(v)[1]]
        for ni, c in best.items():
            f = dict(pool=c["i"], a=a + .5, b=b - 1., n=len(c["q"]), sup=float(c["sup"][ni]), ns=c["ns"], ncand=sum(d["sup"][ni] >= .6 for d in C),
                     span=float(np.ptp(c["q"][:, 1])), xspan=float(np.ptp(c["q"][:, 0])), qn=c["qn"], pn=c["pn"], qs=c["qs"], qm=c["qm"],
                     qx=c["qx"], ps=pm.mean(c["q"]) if pm else np.nan, **info)
            if ni not in hasN:
                cov = share(c["q"], allS)
                ops.append(dict(op="ext" if cov < .5 else "copy", cov=cov, inv=max([share(P[i]["pts"], c["tree"]) for i in mine], default=0.0), **f))
            else:
                i = next(i for i, m in mate.items() if m == ni)
                f1, f2 = share(c["q"], tree[i]), share(P[i]["pts"], c["tree"])
                if min(f1, f2) < .8:
                    ops.append(dict(op="swap", piece=i, cov=f1, inv=f2, n0=len(P[i]["pts"]), p0=pm.mean(P[i]["pts"]) if pm else np.nan, **f))
        for i in mine:
            if i in mate:
                continue
            q = P[i]
            rest = [m for m in mine if m != i]
            y = q["pts"][:, 1]
            mt = [c for c in C if min(share(q["pts"], c["tree"]), share(c["q"], tree[i])) > .6]
            v = [c["qn"] for c in mt if c["qn"] == c["qn"]]
            ops.append(dict(op="drop", piece=i, n=len(q["pts"]), crossed=q["crossed"], reaches=int(any(m == i for m, _ in Se)),
                            qm=float(np.median(v)) if v else np.nan, qx=float(max(v)) if v else np.nan, ps=pm.mean(q["pts"]) if pm else np.nan,
                            cov=share(q["pts"], cKDTree(np.concatenate([P[m]["pts"] for m in rest]))) if rest else 0.0,
                            one=max([share(q["pts"], tree[m]) for m in rest], default=0.0),
                            part=max([share(q["pts"], tree[m]) for m in rest if m in mate], default=0.0),
                            ns=len(mt),
                            far=float(np.abs(y - edge).min()), near_b=float(np.abs(y - (b if side == "up" else a)).min()),
                            span=float(np.ptp(y)), xspan=float(np.ptp(q["pts"][:, 0])), **info))
    return P, ops


# -------------------------------------------------------------------------------------------------------- labels
class Truth:
    def __init__(self, gt, zone):
        G = M._Parts(parse(gt))
        self.w = {}
        for ya, zc in MU.zone_windows(np.asarray(json.loads(zone), float).reshape(-1, 4)):
            g = [c for _, c in MU.wcurves(G, zc)]
            if g:
                self.w[ya] = (zc, g)

    def prep(self, ya, piece_parts):
        """prepared curves per piece index (pieces the metric drops are missing)."""
        zc = self.w[ya][0]
        piece_parts = [p or [np.array([[-9e5, 0.], [-9e5, 1.]])] for p in piece_parts]       # an empty piece: far outside
        return dict(MU.wcurves(M._Parts(piece_parts), zc)) if piece_parts else {}

    def score(self, ya, P):
        G = self.w[ya][1]
        if not P:
            return 0.0
        x, y = MU.shares(P, G)
        f = MU.fscore(x, y)
        f[f < M.PAIR_F_MIN] = 0
        return MU.assign(f, len(G), len(P))[0]


# ---------------------------------------------------------------------------------------------------- candidates
def cand_feats(curves, pk, peaks_, H, old):
    """Features of one candidate boundary: the network around it, what the curves do there, how the scan looks elsewhere."""
    r, ra = pk["r"], pk["ra"]
    near = [clip(c, ra - 420, r + 420) for c in curves]
    near = [(k, c) for k, c in enumerate(near) if c]
    nc = ng = e = s = 0
    dx, rel, gl = [], [], []
    up = dn = 0
    for _, c in near:
        p = sampled(c)
        if len(p) < 20:
            continue
        a, b = p[p[:, 1] < ra - 1], p[p[:, 1] > r + 1]
        up += len(a) >= 50
        dn += len(b) >= 50
        if len(a) >= 20 and len(b) >= 20 and a[:, 1].max() > ra - 250 and b[:, 1].min() < r + 250:
            nc += 1
            u, d = split_rows(c, r, ra)
            ng += d - u > 2
            gl.append(d - u)
            xa, xb = np.median(a[a[:, 1] >= a[:, 1].max() - 6, 0]), np.median(b[b[:, 1] <= b[:, 1].min() + 6, 0])
            sc = np.percentile(p[:, 0], 75) - np.percentile(p[:, 0], 25)
            dx.append(abs(xa - xb))
            rel.append(abs(xa - xb) / (sc + 3))
        elif len(a) >= 20:
            e += a[:, 1].max() > ra - 250
        elif len(b) >= 20:
            s += b[:, 1].min() < r + 60
    o = [q["pb"] for q in peaks_ if q is not pk]
    dist = min([abs(q["r"] - r) for q in peaks_ if q is not pk and q["pb"] >= .3], default=1e5)
    po = 0.0
    if old is not None:
        m = np.abs(old["rows"] - r) <= 40
        po = float(old["p"][m].max()) if m.any() else 0.0
    q = lambda v, f, d=-1.0: float(f(v)) if len(v) else d  # noqa: E731
    return dict(r=r, ra=ra, pb=pk["pb"], pa=pk["pa"], wid=pk["wid"], gap=r - ra, ncross=nc, ngap=ng, fgap=ng / max(nc, 1), nend=e, nstart=s, up=up, dn=dn,
                dx=q(dx, np.median), dxm=q(dx, np.mean), rel=q(rel, np.median), relf=q(rel, lambda v: np.mean(np.array(v) > 1)), glen=q(gl, np.median),
                pos=r / H, below=H - r, H=H, w3=sum(v >= .3 for v in o), w5=sum(v >= .5 for v in o), w8=sum(v >= .8 for v in o), wmax=max(o, default=0.0),
                rank=sum(v > pk["pb"] for v in o), dist=min(dist, 1e5), po=po, ncurves=len(curves))


CF = ["pb", "pa", "wid", "gap", "ncross", "ngap", "fgap", "nend", "nstart", "up", "dn", "dx", "dxm", "rel", "relf", "glen", "pos", "below", "H", "w3", "w5",
      "w8", "wmax", "rank", "dist", "po", "ncurves"]


def local(curves, ya, pad=CTX + 10):
    return [clip(c, ya - pad, ya + W + pad) for c in curves]


def cands_job(item):
    wid, cell, netf, oldf, gt, zone, thr = item
    if not isinstance(cell, str) or not os.path.exists(netf):
        return []
    z = np.load(netf)
    H = int(z["H"])
    pk = net_peaks(z, thr)
    curves = parse(cell)
    if not pk or not curves:
        return []
    old = np.load(oldf) if oldf and os.path.exists(oldf) else None
    old = dict(rows=old["rows"], p=old["p"].astype(float)) if old is not None else None
    T = Truth(gt, zone) if isinstance(gt, str) else None
    if T:
        zr = np.asarray(json.loads(zone), float).reshape(-1, 4)
        zb = [(a, b) for a, b, _, _ in S.zone_bounds(zone)]
    out = []
    for p in pk:
        f = dict(id=wid, **cand_feats(curves, p, pk, H, old))
        ya = int(p["r"] // W) * W
        f["ya"], f["ry"] = ya, p["r"] - ya
        if T:
            f["inz"] = int(zr[:, 1].min() + 60 <= p["r"] <= zr[:, 3].max() - 60)
            f["y"] = int(any(a - 15 <= p["r"] <= b + 15 for a, b in zb))
            f["gain"] = 0.0
            f["nwin"] = len(T.w)
            if f["inz"] and ya in T.w and 3 < f["ry"] < W - 3:
                loc = local(curves, ya, 5)
                un = T.prep(ya, [clip(c, ya, ya + W) or [np.array([[-9e5, 0.], [-9e5, 1.]])] for c in loc])
                P = [q for q in window_pieces(loc, ya, [p]) if not q["dust"]]
                cu = T.prep(ya, [q["parts"] for q in P])
                f["s_un"], f["s_cut"] = T.score(ya, list(un.values())), T.score(ya, list(cu.values()))
                f["gain"] = (f["s_cut"] - f["s_un"]) / len(T.w)
        out.append(f)
    return out


def inputs(a):
    test = a.set == "test"
    sub = read_sub(a.name, "test" if test else "b12")
    sol = None if test else pd.read_csv(f"{DATA}/train_curves_b12.csv", dtype={"id": str}).set_index("id")
    return test, sub, sol


def cmd_cands(a):
    test, sub, sol = inputs(a)
    t = "test" if test else "b12"
    items = [(w, c, f"{MAIN}/secdet/net_{a.net}_{t}/{w}.npz", f"{MAIN}/secdet/scan_{t}2/{w}.npz", None if test else sol.curves[w], None if test else sol.zone[w], a.thr)
             for w, c in zip(sub.id, sub.curves)]
    items.sort(key=lambda q: -len(q[1]) if isinstance(q[1], str) else 0)
    with Pool(a.jobs) as p:
        D = pd.DataFrame([x for r in p.map(cands_job, items, chunksize=1) for x in r])
    os.makedirs(f"{MAIN}/secdet/win", exist_ok=True)
    D.to_parquet(f"{MAIN}/secdet/win/cands_{a.out}.parquet")
    print(f"== {a.name}: {len(D)} candidates in {D.id.nunique()} wells; P >= .5: {(D.pb >= .5).sum()} in {D[D.pb >= .5].id.nunique()}")
    if not test:
        z = D[D.inz == 1]
        n = len(sol)
        print(f"in zone {len(z)}, at annotated boundaries {int(z.y.sum())}; cut gains: > 0 {(z.gain > 1e-9).sum()} ({z.gain.clip(lower=0).sum() / n * 1e6:+.0f}e-6), "
              f"< 0 {(z.gain < -1e-9).sum()} ({z.gain.clip(upper=0).sum() / n * 1e6:+.0f}e-6)")
        for t_ in (.1, .2, .3, .5, .7, .9, .95):
            k = z[z.pb >= t_]
            print(f"   P >= {t_}: {len(k)} cuts, {k.y.mean():.2f} at boundaries, gain {k.gain.sum() / n * 1e6:+.0f}e-6 (+{(k.gain > 1e-9).sum()} / -{(k.gain < -1e-9).sum()})")


# ------------------------------------------------------------------------------------------------------ operations
def by_window(rows):
    """Accepted boundaries of one well (dicts with r, ra) -> {ya: [bounds]}, leaving out rows on a window border."""
    out = {}
    for b in sorted(rows, key=lambda q: q["r"]):
        ya = int(b["r"] // W) * W
        if 3 < b["r"] - ya < W - 3:
            out.setdefault(ya, []).append(b)
    return out


AUX = dict(zips=(), off={})


def ops_job(item):
    wid, cell, pcell, rows, gt, zone, Q = item
    curves = parse(cell)
    pool = parse(pcell) if isinstance(pcell, str) else []
    pm = PixelMap(wid, AUX["zips"], AUX["off"].get(wid, (0, 0))) if AUX["zips"] else None
    T = Truth(gt, zone) if isinstance(gt, str) else None
    out = []
    for ya, bs in by_window(rows).items():
        others = [q["r"] for q in rows if not ya <= q["r"] < ya + W]
        cl, pl = local(curves, ya), local(pool, ya)
        P, ops = window_ops(cl, pl, ya, bs, others, Q, pm)
        if T and ya in T.w:
            base = T.prep(ya, [q["parts"] for q in P])
            s0 = T.score(ya, list(base.values()))
            for o in ops:
                o["nwin"] = len(T.w)
                if o["op"] == "drop":
                    o["gain"] = (T.score(ya, [v for k, v in base.items() if k != o["piece"]]) - s0) / len(T.w) if o["piece"] in base else 0.0
                else:
                    add = T.prep(ya, [clip(pl[o["pool"]], o["a"], o["b"])])
                    keep = [v for k, v in base.items() if o["op"] != "swap" or k != o["piece"]]
                    o["gain"] = (T.score(ya, keep + list(add.values())) - s0) / len(T.w)
        elif T:
            for o in ops:
                o["gain"], o["nwin"] = 0.0, max(len(T.w), 1)
        for oi, o in enumerate(ops):
            out.append(dict(id=wid, ya=ya, oi=oi, nb=len(bs), pb=min(q["pb"] for q in bs), **o))
    return out


def accepted(c, thr, col="p"):
    """Candidates with col >= thr -> {id: [dict(r, ra, pb)]}."""
    k = c[c[col] >= thr]
    return {w: v[["r", "ra", "pb"]].to_dict("records") for w, v in k.groupby("id")}


INF = f"{MAIN}/kaggle_outputs/aws/rogii-infer-e9btlast-1129-0734"


def aux(which, B):
    """The selector's scores of the pool's pieces around the boundaries {id: {(curve, ya): (q, p_mean, p_q10)}} and, in
    AUX, the pixel maps: which = b12 (pool14m, out-of-fold q-hat) or test (pool14x)."""
    d = f"{MAIN}/eval/v4-pool14m-cnn" if which == "b12" else f"{MAIN}/subs/v4-pool14x-cnn"
    x = pd.read_parquet(f"{d}/pieces_{which}.parquet", columns=["id", "curve", "ya", "p_mean", "p_q10"])
    x["q"] = pd.read_parquet(f"{d}/selector_{'oof' if which == 'b12' else 'test_q'}.parquet", columns=["q"]).q.values
    x = x[x.id.isin(B)]
    want = {(w, y + d_) for w, r in B.items() for y in by_window(r) for d_ in (-W, 0, W)}
    x = x[[k in want for k in zip(x.id, x.ya.astype(int))]]
    Q = {w: {(int(c), int(y)): (float(q), float(p), float(p1)) for c, y, q, p, p1 in zip(v.curve, v.ya, v.q, v.p_mean, v.p_q10)} for w, v in x.groupby("id")}
    AUX["zips"] = sorted(glob.glob(f"{INF}/probs_{which}_*.zip"))
    AUX["off"] = {}
    if which == "b12":
        c = pd.read_csv(f"{MAIN}/kaggle_ds/train-zone/crops.csv", dtype={"id": str})
        AUX["off"] = dict(zip(c.id, zip(c.x0, c.y0)))
    return Q


def run_ops(sub, pool, B, sol, jobs, Q=None):
    Q = Q or {}
    items = [(w, c, pool.get(w), B[w], None if sol is None else sol.curves[w], None if sol is None else sol.zone[w], Q.get(w)) for w, c in zip(sub.id, sub.curves) if w in B]
    items.sort(key=lambda q: -len(q[2]) if isinstance(q[2], str) else 0)
    with Pool(jobs) as p:
        return pd.DataFrame([x for r in p.map(ops_job, items, chunksize=1) for x in r])


# ------------------------------------------------------------------------------------------------------ writing
def apply_job(item):
    """Cut the curves at the accepted boundaries and carry out the accepted operations (rows of the ops table)."""
    import slotpack
    wid, cell, pcell, rows, ops = item
    curves = parse(cell)
    pool = parse(pcell) if isinstance(pcell, str) and any(o["op"] != "drop" for o in ops) else []
    cut = ext = drop = 0
    extra = []
    for ya, bs in by_window(rows).items():
        mine = [o for o in ops if o["ya"] == ya]
        cl = local(curves, ya)
        P = [q for q in window_pieces(cl, ya, bs) if not q["dust"]]
        P = [q for q in P if len(sampled(q["parts"])) >= 2]              # the numbering of window_ops
        gone = {int(o["piece"]) for o in mine if o["op"] in ("drop", "swap")}
        drop += len(gone)
        slots = {}
        for i, q in enumerate(P):
            slots.setdefault(q["slot"], []).append((i, q))
        allq = {q["slot"] for q in window_pieces(cl, ya, bs)}
        for k in allq:
            qs = slots.get(k, [])
            live = [(i, q) for i, q in qs if i not in gone]
            if len(qs) == 1 and len(live) == 1 and qs[0][1]["a"] <= -BIG and qs[0][1]["b"] >= BIG:
                continue
            if len(live) == 1 and len(qs) == 1 and not qs[0][1]["crossed"]:
                continue                                                  # untouched by the cut
            c = curves[k]
            first = next((q for _, q in live if q["seg"] == 0), None)
            last = next((q for _, q in live if q["seg"] == len(bs)), None) if first is None else None
            new = clip(c, -BIG, first["b"]) if first is not None else clip(c, -BIG, ya - 1)
            new += clip(c, last["a"], BIG) if last is not None else clip(c, ya + W, BIG)
            for _, q in live:
                if q is first or q is last:
                    continue
                e = clip(c, max(q["a"], ya + 1), min(q["b"], ya + W - 1))
                if e:
                    extra.append((ya, e))
                    cut += 1
            curves[k] = new
        for o in mine:
            if o["op"] in ("ext", "copy", "swap"):
                e = clip(pool[int(o["pool"])], max(o["a"], ya + 1), min(o["b"], ya + W - 1))
                if e:
                    extra.append((ya, e))
                    ext += 1
    slots = []
    for ya, e in extra:                                                   # one new curve per window and piece: pieces of different windows share curves
        for s in slots:
            if ya not in s[0]:
                s[0].add(ya)
                s[1].extend(e)
                break
        else:
            slots.append(({ya}, list(e)))
    new = [c for c in curves if c] + [s[1] for s in slots]
    # values as they came: rounding the whole curve to integers cost 0.0002 in windows the cut never touched
    new = [[p[np.concatenate([[True], np.any(np.diff(p, axis=0) != 0, axis=1)])] for p in c] for c in new]
    new = [[p for p in c if len(p) >= 2] for c in new]
    new = [c for c in new if c]
    if len(new) > M.MAX_CURVES:
        new, _, n = slotpack.pack(new, None, 0)
        if n > M.MAX_CURVES:
            return wid, cell, 0, 0, 0
    return wid, slotpack.to_cell(new), cut, ext, drop


def write_back(sub, pool, B, ops, jobs):
    """ops: accepted rows of the ops table. Returns (DataFrame id, curves; counts)."""
    by = {w: v.to_dict("records") for w, v in ops.groupby("id")} if len(ops) else {}
    items = [(w, c, pool.get(w) if pool is not None else None, B[w], by.get(w, [])) for w, c in zip(sub.id, sub.curves) if w in B and isinstance(c, str)]
    with Pool(jobs) as p:
        res = p.map(apply_job, items, chunksize=1)
    new = {r[0]: r[1] for r in res}
    out = pd.DataFrame({"id": sub.id.values, "curves": [new.get(w, c) for w, c in zip(sub.id, sub.curves)]})
    return out, dict(cut=sum(r[2] for r in res), ext=sum(r[3] for r in res), drop=sum(r[4] for r in res), wells=len(res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cands"])
    ap.add_argument("name")
    ap.add_argument("--net", default="v1")
    ap.add_argument("--set", default="b12")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=.03)
    ap.add_argument("--jobs", type=int, default=60)
    a = ap.parse_args()
    t0 = time.time()
    {"cands": cmd_cands}[a.cmd](a)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
