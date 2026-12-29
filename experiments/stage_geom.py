"""Geometry extract for search round 3 (segment cuts on the final curves), and the tool that applies cuts.
Run on the VM.

  python experiments/stage_geom.py extract NAME OUT --pool POOL --emb DIR --probs DIR [--split b12|test]
         [--fixed FIXED] [--wells WELLS.csv] [--jobs 32]
  python experiments/stage_geom.py subset OUT_ALL OUT LOCKBOX.txt      # the search's copy: lock-box wells removed
  python experiments/stage_geom.py apply NAME CUTS.parquet NEW [--split b12|test]   # eval|subs/NAME -> eval|subs/NEW
  python experiments/stage_geom.py check OUT NAME CUTS.parquet NEW     # b12: metric of the applied cuts vs the scorer
  python experiments/stage_geom.py curves NAME OUT --pool POOL [--split]  # + final / pool curves, pool_src.parquet
  python experiments/stage_geom.py oracle OUT CUTS.parquet             # label oracle: every single-gain segment cut
  python experiments/stage_geom.py verify OUT_ALL LOCKBOX.txt CUTS.parquet [--name N]   # all / search / lock-box

NAME = the incumbent's final curves (eval/NAME for b12, subs/NAME for test); POOL = its candidate pool (eval|subs/POOL
with pieces_<split>.parquet: the source `src` of every pool curve); FIXED = the incumbent's fixed part (the curves
before the added ones; merge_parts.py puts them first), for the `extra` flag. The extract OUT:
  segs.parquet  one row per SEGMENT, the decision unit, keyed (id, ya, c, s). Every final curve is resampled exactly as
                the metric does (1 px along each part); its points go to scoring windows by row (ya = 1600 *
                floor(y / 1600)); each block of consecutive points (same window, same part) is cut every 32 rows of
                vertical progress (pieces over 256 points split evenly, pieces under 6 points joined to a neighbour). c = the curve's index in the submission's list, s = running number within (curve,
                window) in point order. Features (b12 and test alike): see FEATURES below. GT-derived TARGETS (b12
                only, never features): t_in (share of the points the metric scores: inside the zone, in runs >= 50
                px), t_any / t_own (share of the scored points within 4 px of the GT curve nearest to the segment /
                of the GT curve its curve is paired with in the uncut window, NaN if unpaired), t_gain (exact window-score change when only
                this segment is removed).
  nb.parquet    overlaps between final curves: (id, ya, c, s, j, share) = share of segment (c, s)'s points within 4 px
                of curve j's points (those within 16 rows of the window); only share > 0.
  windows.pkl   (b12) the exact scorer's data per scored window (stage_geom_score.py).
  wells.csv     (b12) id, mode, n_gt, bucket, half (from a stage_extract.py extract).
"""
import argparse
import glob
import json
import os
import pickle
import shutil
import sys
import zipfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

DATA = os.environ.get("ROGII_DATA", "/data/rogii")
sys.path.insert(0, DATA)
import metric as M  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "pipeline"))
import stage_geom_score as GS  # noqa: E402
import embfeat as EF  # noqa: E402
from link import rdp_mask  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
W = M.WINDOW
TAU = M.TAU + 1e-9
SEG_ROWS, SEG_MAX, SEG_MIN = 32, 256, 6
TRAIN = f"{DATA}/kaggle_ds/train-zone"
FEATURES = ["n", "x_first", "y_first", "x_last", "y_last", "x_mean", "y_mean", "x_std", "rows", "horiz",
            "e0", "e1", "e2", "e3", "e4", "e5", "e6", "e7", "e_hit", "e_spread", "p_mean", "p_min", "p_low",
            "r", "g", "b", "ink", "sup0", "sup1", "sup2", "sup3", "sup4", "sup5", "sup6", "sup7", "n_sup",
            "extra", "c_n", "c_k", "c_len", "c_win"]
JOB = {}


def parse(cell):
    """A curves cell -> one entry per curve of the JSON list (indices kept): list of (n, 2) parts with >= 2 points."""
    out = []
    for c in (json.loads(cell) if isinstance(cell, str) else []):
        parts, cur = [], []
        for p in c + [None]:
            if p is None:
                if len(cur) >= 2:
                    parts.append(np.asarray(cur, float))
                cur = []
            else:
                cur.append(p)
        out.append(parts)
    return out


def segment(parts):
    """The metric's resampling of one curve cut into segments: pts (m, 2), part (m,), seg (m,) = segment of every point
    (0..k-1 in point order), keys (k, 2) = (ya, s) of every segment. A block of consecutive points (same window, same
    part) is cut every SEG_ROWS rows of vertical progress (cumulative |dy|), pieces of more than SEG_MAX points are
    split evenly and pieces of fewer than SEG_MIN points join a neighbour."""
    pts, part = M._sample_curve(parts)
    m = len(pts)
    wy = np.floor(pts[:, 1] / W).astype(np.int64)
    brk = np.flatnonzero((np.diff(wy) != 0) | (np.diff(part) != 0)) + 1
    seg = np.empty(m, np.int64)
    keys, cnt, g = [], {}, 0
    for a, b in zip(np.r_[0, brk], np.r_[brk, m]):
        ya = int(wy[a]) * W
        cdy = np.r_[0.0, np.cumsum(np.abs(np.diff(pts[a:b, 1])))]
        band = np.floor(cdy / SEG_ROWS).astype(np.int64)
        edges = np.r_[0, np.flatnonzero(np.diff(band)) + 1, b - a]
        bounds = []
        for e0, e1 in zip(edges[:-1], edges[1:]):
            k = int(np.ceil((e1 - e0) / SEG_MAX))
            bounds += np.linspace(e0, e1, k + 1).round().astype(np.int64)[1:].tolist()
        ends, start = [], 0
        for e in bounds:
            if e - start < SEG_MIN and ends:
                ends[-1] = e
            else:
                ends.append(e)
            start = e
        if len(ends) > 1 and ends[0] < SEG_MIN:
            ends.pop(0)
        start = 0
        for e in ends:
            s = cnt.get(ya, 0)
            cnt[ya] = s + 1
            seg[a + start:a + e] = g
            keys.append((ya, s))
            g += 1
            start = e
    return pts, part, seg, np.asarray(keys, np.int64).reshape(-1, 2)


def sample_img(arr, xi, yi, fill):
    out = np.full((len(xi),) + arr.shape[2:], fill, np.float32)
    ok = (xi >= 0) & (xi < arr.shape[1]) & (yi >= 0) & (yi < arr.shape[0])
    out[ok] = arr[yi[ok], xi[ok]]
    return out


def seg_feats(pts, seg, nseg, x0, y0, tab, prob, img, sup):
    """Per-segment features of one curve (dict of arrays of length nseg)."""
    st = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
    en = np.r_[st[1:], len(seg)]
    n = (en - st).astype(np.float64)
    f = dict(n=n, x_first=pts[st, 0], y_first=pts[st, 1], x_last=pts[en - 1, 0], y_last=pts[en - 1, 1])
    f["x_mean"] = np.add.reduceat(pts[:, 0], st) / n
    f["y_mean"] = np.add.reduceat(pts[:, 1], st) / n
    f["x_std"] = np.sqrt(np.maximum(np.add.reduceat(pts[:, 0] ** 2, st) / n - f["x_mean"] ** 2, 0))
    f["rows"] = np.maximum.reduceat(pts[:, 1], st) - np.minimum.reduceat(pts[:, 1], st)
    d = np.abs(np.diff(pts, axis=0))
    h = d[:, 0] / (d.sum(1) + 1e-9)
    same = seg[1:] == seg[:-1]
    f["horiz"] = (np.bincount(seg[:-1][same], weights=h[same], minlength=nseg)
                  / np.maximum(np.bincount(seg[:-1][same], minlength=nseg), 1))
    xi = np.rint(pts[:, 0] - x0).astype(np.int64)
    yi = np.rint(pts[:, 1] - y0).astype(np.int64)
    E = np.full((len(pts), 8), np.nan, np.float32)
    if tab is not None:
        k = EF.lookup(tab, np.maximum(xi, 0), np.maximum(yi, 0))
        E[k >= 0] = tab[3][k[k >= 0], :8]
    hit = ~np.isnan(E[:, 0])
    nh = np.add.reduceat(hit.astype(np.float64), st)
    Ez = np.where(hit[:, None], E, 0.0)
    em = np.add.reduceat(Ez, st, axis=0) / np.maximum(nh, 1)[:, None]
    ev = np.add.reduceat(Ez ** 2, st, axis=0) / np.maximum(nh, 1)[:, None] - em ** 2
    em[nh == 0] = np.nan
    for j in range(8):
        f[f"e{j}"] = em[:, j]
    f["e_hit"] = nh / n
    f["e_spread"] = np.where(nh > 0, np.sqrt(np.maximum(ev, 0).sum(1)), np.nan)
    p = sample_img(prob, xi, yi, 0) if prob is not None else np.zeros(len(pts), np.float32)
    f["p_mean"] = np.add.reduceat(p, st) / n
    f["p_min"] = np.minimum.reduceat(p, st)
    f["p_low"] = np.add.reduceat((p < 128).astype(np.float64), st) / n
    rgb = sample_img(img, xi, yi, 255) if img is not None else np.full((len(pts), 3), 255, np.float32)
    for j, ch in enumerate("rgb"):
        f[ch] = np.add.reduceat(rgb[:, j], st) / n
    f["ink"] = np.add.reduceat(rgb.min(1), st) / n
    for j in range(8):
        f[f"sup{j}"] = (np.add.reduceat(sup[:, j].astype(np.float64), st) / n) if sup is not None else np.full(nseg, np.nan)
    f["n_sup"] = sum(np.nan_to_num(f[f"sup{j}"]) >= 0.5 for j in range(8)).astype(np.float64)
    return f


def pool_trees(pool_cell, src):
    """One KD-tree per source over the pool's curves (every second resampled point)."""
    by = {}
    for i, parts in enumerate(parse(pool_cell)):
        if parts and i in src:
            by.setdefault(int(src[i]), []).append(M._sample_curve(parts)[0][::2])
    return {k: cKDTree(np.concatenate(v)) for k, v in by.items()}


def nb_rows(wid, ya, cur, out):
    """Overlap shares of every segment in window ya with the other final curves (cur: curve -> (pts, seg, keys))."""
    idx = {c: np.flatnonzero(np.floor(v[0][:, 1] / W) == ya // W) for c, v in cur.items()}
    idx = {c: ix for c, ix in idx.items() if len(ix)}
    if len(idx) < 2:
        return
    near = {c: v[0][(v[0][:, 1] >= ya - 16) & (v[0][:, 1] <= ya + W + 16)] for c, v in cur.items() if c in idx}
    labs = np.concatenate([np.full(len(p), c) for c, p in near.items()])
    T = cKDTree(np.concatenate(list(near.values())))
    for c, ix in idx.items():
        pts, seg, keys = cur[c]
        m = cKDTree(pts[ix]).sparse_distance_matrix(T, TAU, output_type="ndarray")
        j = labs[m["j"]]
        a = m["i"][j != c]
        j = j[j != c]
        if not len(a):
            continue
        u = np.unique(a * 1000 + j)
        a, j = u // 1000, u % 1000
        sg = seg[ix[a]]
        nseg = np.bincount(seg[ix], minlength=len(keys))
        v = np.unique(sg * 1000 + j, return_counts=True)
        for code, k in zip(*v):
            s_, j_ = int(code // 1000), int(code % 1000)
            out.append((wid, ya, c, int(keys[s_, 1]), j_, k / nseg[s_]))


def window_data(G, cur, zc):
    """The scorer's data for one scored window (cur: curve -> (pts, part, seg, keys)). Recall bookkeeping is per GT
    POINT over all curves: a signature = the set of sub-segments (of any curve) with a point within 4 px of it, so
    the scorer stays exact when segments are cut, moved to another curve or split off as a new curve."""
    ng = len(G)
    gn = np.array([len(g.pts) for g in G], np.float64)
    C, S, RUN, N, NEAR, PTS, SUB = [], [], [], [], [], [], []
    ya = int(zc[:, 1].min() // W * W)
    nsub = 0
    for c in sorted(cur):
        pts, part, seg, keys = cur[c]
        ix = np.flatnonzero((pts[:, 1] >= ya) & (pts[:, 1] <= ya + W))   # the metric's rows: both ends included
        if len(ix) < 50:
            continue
        p = pts[ix]
        inside = np.zeros(len(ix), bool)
        for x0, y0, x1, y1 in zc:
            inside |= (p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)
        contig = np.r_[False, (np.diff(ix) == 1) & (part[ix][1:] == part[ix][:-1])]
        start = inside & ~(np.r_[False, inside[:-1]] & contig)
        run = np.cumsum(start)
        cnt = np.bincount(run[inside], minlength=run[-1] + 1)
        keep = inside & (cnt[run] >= 50)
        if keep.sum() < 50:
            continue
        sg = seg[ix[keep]]
        K, kr, ks = p[keep], run[keep], GS.seg_key(c, keys[sg, 0], keys[sg, 1])
        ch = np.r_[True, (kr[1:] != kr[:-1]) | (ks[1:] != ks[:-1])]
        sub = np.cumsum(ch) - 1
        m = int(sub[-1] + 1)
        first = np.flatnonzero(ch)
        C.append(np.full(m, c))
        S.append(ks[first])
        RUN.append(kr[first])
        N.append(np.bincount(sub, minlength=m))
        nr = np.zeros((m, ng), np.uint16)
        for gi, g in enumerate(G):
            d, _ = g.tree.query(K, distance_upper_bound=TAU)
            ok = np.isfinite(d)
            if ok.any():
                nr[:, gi] = np.bincount(sub[ok], minlength=m)
        NEAR.append(nr)
        PTS.append(K)
        SUB.append(sub + nsub)
        nsub += m
    w = dict(ng=ng, gn=gn)
    if nsub == 0:
        w.update(nc=0, c=np.zeros(0, np.int32), sk=np.zeros(0, np.int64), run=np.zeros(0, np.int32),
                 n=np.zeros(0, np.float64), near=np.zeros((0, ng), np.uint16), sig_ptr=np.zeros(1, np.int64),
                 sig_sub=np.zeros(0, np.int64), sig_g=np.zeros(0, np.int64), sig_cnt=np.zeros(0, np.float64))
        return w
    sig = Counter()
    tk = cKDTree(np.concatenate(PTS))
    sub_all = np.concatenate(SUB)
    for gi, g in enumerate(G):
        mm = tk.sparse_distance_matrix(g.tree, TAU, output_type="ndarray")
        if not len(mm):
            continue
        u = np.unique(mm["j"].astype(np.int64) * nsub + sub_all[mm["i"]])
        gp, sb = u // nsub, u % nsub
        brk = np.flatnonzero(np.diff(gp)) + 1
        size = np.diff(np.r_[0, brk, len(sb)])
        one = np.repeat(size == 1, size)
        for x, k in zip(*np.unique(sb[one], return_counts=True)):   # most GT points: one sub-segment
            sig[(gi, (int(x),))] += int(k)
        if (~one).any():
            for grp in np.split(sb, brk):
                if len(grp) > 1:
                    sig[(gi, tuple(grp.tolist()))] += 1
    keys_ = list(sig)
    lens = np.array([len(k[1]) for k in keys_], np.int64)
    w.update(nc=int(max(cur) + 1), c=np.concatenate(C).astype(np.int32), sk=np.concatenate(S).astype(np.int64),
             run=np.concatenate(RUN).astype(np.int32), n=np.concatenate(N).astype(np.float64),
             near=np.vstack(NEAR), sig_ptr=np.r_[0, np.cumsum(lens)].astype(np.int64),
             sig_sub=np.array([x for k in keys_ for x in k[1]], np.int64),
             sig_g=np.array([k[0] for k in keys_], np.int64), sig_cnt=np.array([sig[k] for k in keys_], np.float64))
    return w


def pairing(w):
    """GT curve paired with each curve slot in the uncut window (-1 if none)."""
    out = np.full(w["nc"], -1)
    if not len(w["n"]):
        return out
    ng, nc, c = w["ng"], w["nc"], w["c"]
    tot = np.bincount(c, weights=w["n"], minlength=nc)
    P = np.zeros((nc, ng))
    np.add.at(P, c, w["near"])
    P /= np.maximum(tot, 1.0)[:, None]
    cov = GS.coverage(w, np.ones(len(c), bool), c.astype(np.int64), nc)
    R = cov / w["gn"][None, :]
    t = P + R
    F = np.where(t > 0, 2 * P * R / np.where(t > 0, t, 1.0), 0.0)
    F[F < 0.5] = 0.0
    pres = np.flatnonzero(tot >= 50)
    r, k = linear_sum_assignment(-F[pres])
    ok = F[pres][r, k] > 0
    out[pres[r[ok]]] = k[ok]
    return out


def work(task):
    wid, cell, gt_cell, zone_cell, x0, y0, img_path, pool_cell, n_fixed = task
    curves = parse(cell)
    if JOB.get("windows_only"):
        return windows_only(wid, cell, curves, gt_cell, zone_cell)
    tab = EF.read_table(wid)
    prob = None
    for zp in JOB["probs"]:
        with zipfile.ZipFile(zp) as z:
            if f"{wid}.png" in z.NameToInfo:
                prob = cv2.imdecode(np.frombuffer(z.read(f"{wid}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
                break
    img = np.asarray(Image.open(img_path).convert("RGB")) if img_path and os.path.exists(img_path) else None
    trees = pool_trees(pool_cell, JOB["src"].get(wid, {})) if isinstance(pool_cell, str) else {}
    cur, rows = {}, []
    for c, parts in enumerate(curves):
        if not parts:
            continue
        pts, part, seg, keys = segment(parts)
        cur[c] = (pts, part, seg, keys)
        sup = np.zeros((len(pts), 8), bool) if trees else None
        for k, t in trees.items():
            if k < 8:
                sup[:, k] = np.isfinite(t.query(pts, distance_upper_bound=TAU)[0])
        f = seg_feats(pts, seg, len(keys), x0, y0, tab, prob, img, sup)
        win_n = pd.Series(f["n"]).groupby(keys[:, 0]).agg(["sum", "size"])
        f.update(id=np.full(len(keys), wid), ya=keys[:, 0], c=np.full(len(keys), c), s=keys[:, 1],
                 extra=np.full(len(keys), float(n_fixed >= 0 and c >= n_fixed)),
                 c_n=win_n["sum"].reindex(keys[:, 0]).to_numpy(), c_k=win_n["size"].reindex(keys[:, 0]).to_numpy(),
                 c_len=np.full(len(keys), float(len(pts))), c_win=np.full(len(keys), float(len(win_n))))
        rows.append(pd.DataFrame(f))
    segs = pd.concat(rows, ignore_index=True) if rows else None
    nb = []
    trip = {c: (v[0], v[2], v[3]) for c, v in cur.items()}
    for ya in sorted({int(ya) for v in cur.values() for ya in np.unique(v[3][:, 0])}):
        nb_rows(wid, ya, trip, nb)
    wins = {}
    if gt_cell is not None and segs is not None:
        G_all = M._Parts(M._parse_curves(gt_cell, ValueError, "solution"))
        P_all = M._Parts(M._parse_curves(cell, ValueError, "submission")) if curves else None
        zone = np.asarray(json.loads(zone_cell), float).reshape(-1, 4)
        tgt = {}
        for ya in np.arange(np.floor(zone[:, 1].min() / W) * W, zone[:, 3].max(), W):
            zc = zone.copy()
            zc[:, 1] = np.maximum(zc[:, 1], ya)
            zc[:, 3] = np.minimum(zc[:, 3], ya + W)
            zc = zc[zc[:, 3] > zc[:, 1]]
            if len(zc) == 0:
                continue
            G = G_all.window(zc)
            if not G:
                continue
            w = window_data(G, cur, zc)
            w["base"] = GS.window_score(w)
            w["metric"] = float(M._match(G, P_all.window(zc))[0]) if P_all is not None else 0.0
            wins[(wid, int(ya))] = GS.compact(w)
            if not len(w["n"]):
                continue
            pair = pairing(w)
            for k in np.unique(w["sk"]):
                m = w["sk"] == k
                c_, nn = int(k >> 40), w["n"][m].sum()
                t = tgt.setdefault(int(k), [0.0, np.nan, np.nan, 0.0])
                t[0] += nn
                if ((int(k) >> 20) & (GS.KEY - 1)) == int(ya) // W and nn:   # the segment's own window
                    t[1] = w["near"][m].sum(0).max() / nn
                    t[2] = w["near"][m][:, pair[c_]].sum() / nn if pair[c_] >= 0 else np.nan
                t[3] += GS.window_score(w, m) - w["base"]
        if tgt:
            t = pd.DataFrame([(k, *v) for k, v in tgt.items()], columns=["key", "t_npts", "t_any", "t_own", "t_gain"])
            segs["key"] = GS.seg_key(segs.c.to_numpy(), segs.ya.to_numpy(), segs.s.to_numpy())
            segs = segs.merge(t, on="key", how="left").drop(columns="key")
            segs["t_in"] = segs.pop("t_npts").fillna(0) / segs["n"]
        else:
            segs = segs.assign(t_any=np.nan, t_own=np.nan, t_gain=np.nan, t_in=0.0)
    return wid, segs, nb, wins


def windows_only(wid, cell, curves, gt_cell, zone_cell):
    """Only the scorer's windows (no features, overlaps or targets): for refreshing windows.pkl."""
    cur = {c: segment(parts) for c, parts in enumerate(curves) if parts}
    wins = {}
    if gt_cell is None or not cur:
        return wid, None, [], wins
    G_all = M._Parts(M._parse_curves(gt_cell, ValueError, "solution"))
    P_all = M._Parts(M._parse_curves(cell, ValueError, "submission"))
    zone = np.asarray(json.loads(zone_cell), float).reshape(-1, 4)
    for ya in np.arange(np.floor(zone[:, 1].min() / W) * W, zone[:, 3].max(), W):
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], ya)
        zc[:, 3] = np.minimum(zc[:, 3], ya + W)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        G = G_all.window(zc)
        if not G:
            continue
        w = window_data(G, cur, zc)
        w["base"] = GS.window_score(w)
        w["metric"] = float(M._match(G, P_all.window(zc))[0])
        wins[(wid, int(ya))] = GS.compact(w)
    return wid, None, [], wins


def cmd_extract(a):
    test = a.split == "test"
    kind = "subs" if test else "eval"
    sub = pd.read_csv(f"{DATA}/{kind}/{a.name}/submission.csv.zip", dtype={"id": str}).set_index("id").curves
    pool = pd.read_csv(f"{DATA}/{kind}/{a.pool}/submission.csv.zip", dtype={"id": str}).set_index("id").curves
    pc = pd.read_parquet(f"{DATA}/{kind}/{a.pool}/pieces_{a.split}.parquet", columns=["id", "curve", "src"])
    pc = pc.drop_duplicates(["id", "curve"])
    JOB["src"] = {w: dict(zip(g.curve.astype(int), g.src.astype(int))) for w, g in pc.groupby("id")}
    JOB["windows_only"] = a.windows_only
    JOB["probs"] = sorted(glob.glob(f"{a.probs}/probs_{a.split}_*.zip"))
    EF.JOB.update(zips=sorted(glob.glob(f"{a.emb}/emb_{a.split}_*.zip")), open={}, q=a.emb_q)
    assert EF.JOB["zips"] and JOB["probs"], (a.emb, a.probs)
    fixed = (pd.read_csv(f"{DATA}/{kind}/{a.fixed}/submission.csv.zip", dtype={"id": str}).set_index("id").curves
             if a.fixed else None)
    nfix = {w: len(json.loads(c)) for w, c in fixed.items()} if fixed is not None else {}
    if test:
        paths = {os.path.basename(p)[:-4]: p for p in glob.glob(f"{DATA}/test_images_0*/*.tif")}
        tasks = [(w, c, None, None, 0, 0, paths.get(w), pool.get(w), nfix.get(w, -1)) for w, c in sub.items()]
    else:
        sol = pd.read_csv(f"{DATA}/train_curves_b12.csv", dtype={"id": str}).set_index("id")
        crops = pd.read_csv(f"{TRAIN}/crops.csv", dtype={"id": str}).set_index("id")
        tasks = [(w, sub.get(w, "[]"), sol.loc[w, "curves"], sol.loc[w, "zone"], int(crops.loc[w, "x0"]),
                  int(crops.loc[w, "y0"]), f"{TRAIN}/train_images_b12/{w}.tif", pool.get(w), nfix.get(w, -1))
                 for w in sol.index]
    if a.sample:
        tasks = [tasks[i] for i in np.random.default_rng(0).choice(len(tasks), a.sample, replace=False)]
    tasks.sort(key=lambda t: -len(t[1]) if isinstance(t[1], str) else 0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    segs, nbs, wins = [], [], {}
    with Pool(a.jobs) as pool_:
        for k, (wid, sg, nb, wn) in enumerate(pool_.imap_unordered(work, tasks, chunksize=1)):
            if sg is not None:
                segs.append(sg)
            nbs += nb
            wins.update(wn)
            if (k + 1) % 100 == 0:
                print(f"  {k + 1}/{len(tasks)} wells", flush=True)
    if a.windows_only:
        with (out / "windows.pkl").open("wb") as f:
            pickle.dump(wins, f, protocol=pickle.HIGHEST_PROTOCOL)
        base = pd.DataFrame([(k[0], v["base"], v["metric"]) for k, v in wins.items()], columns=["id", "base", "metric"])
        per = base.groupby("id")[["base", "metric"]].mean()
        print(f"windows only: {len(wins)} windows; scorer b12 {per.base.mean():.6f} vs official metric per window "
              f"{per.metric.mean():.6f} (max well |diff| {(per.base - per.metric).abs().max():.6f})")
        return
    segs = pd.concat(segs, ignore_index=True)
    for col in segs.columns:
        if segs[col].dtype == np.float64:
            segs[col] = segs[col].astype(np.float32)
    segs.to_parquet(out / "segs.parquet", index=False)
    nb = pd.DataFrame(nbs, columns=["id", "ya", "c", "s", "j", "share"]).astype({"share": np.float32})
    nb.to_parquet(out / "nb.parquet", index=False)
    print(f"{a.name} {a.split}: segments {len(segs)} ({segs.id.nunique()} wells), overlaps {len(nb)}")
    if not test:
        with (out / "windows.pkl").open("wb") as f:
            pickle.dump(wins, f, protocol=pickle.HIGHEST_PROTOCOL)
        if a.wells:
            shutil.copy(a.wells, out / "wells.csv")
        base = pd.DataFrame([(k[0], v["base"], v["metric"]) for k, v in wins.items()], columns=["id", "base", "metric"])
        per = base.groupby("id")[["base", "metric"]].mean()
        print(f"windows {len(wins)}: scorer b12 {per.base.mean():.6f} vs official metric per window "
              f"{per.metric.mean():.6f} (max well |diff| {(per.base - per.metric).abs().max():.6f})")
        print(f"targets: scored share {segs.t_in.gt(0).mean():.3f}, gain>0 {segs.t_gain.gt(1e-9).mean():.4f}, "
              f"sum of positive single gains / wells {segs.t_gain.clip(lower=0).sum() / segs.id.nunique():.4f}")


def cmd_subset(a):
    lock = set(Path(a.lockbox).read_text().split())
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in ("segs.parquet", "nb.parquet", "pool_src.parquet"):
        if (src / f).exists():
            d = pd.read_parquet(src / f)
            d[~d.id.isin(lock)].to_parquet(out / f, index=False)
    with (src / "windows.pkl").open("rb") as f:
        wins = pickle.load(f)
    with (out / "windows.pkl").open("wb") as f:
        pickle.dump({k: v for k, v in wins.items() if k[0] not in lock}, f, protocol=pickle.HIGHEST_PROTOCOL)
    w = pd.read_csv(src / "wells.csv", dtype={"id": str})
    w[~w.id.isin(lock)].to_csv(out / "wells.csv", index=False)
    for f in ("final_curves.csv.zip", "pool_curves.csv.zip"):
        if (src / f).exists():
            d = pd.read_csv(src / f, dtype={"id": str})
            d[~d.id.isin(lock)].to_csv(out / f, index=False, compression={"method": "zip", "archive_name": f[:-4]})
    print(f"subset {out}: {(~w.id.isin(lock)).sum()} wells (lock-box {len(lock)} removed)")


def cmd_curves(a):
    """OUT/final_curves.csv.zip (the incumbent NAME) and OUT/pool_curves.csv.zip (POOL) for the extract's wells."""
    kind = "subs" if a.split == "test" else "eval"
    out = Path(a.out)
    ids = set(pd.read_parquet(out / "segs.parquet", columns=["id"]).id.unique())
    for nm, f in ((a.name, "final_curves.csv.zip"), (a.pool, "pool_curves.csv.zip")):
        d = pd.read_csv(f"{DATA}/{kind}/{nm}/submission.csv.zip", dtype={"id": str})
        d[d.id.isin(ids)][["id", "curves"]].to_csv(out / f, index=False,
                                                    compression={"method": "zip", "archive_name": f[:-4]})
        print(f"{out / f}: {d.id.isin(ids).sum()} wells from {kind}/{nm}")
    pc = pd.read_parquet(f"{DATA}/{kind}/{a.pool}/pieces_{a.split}.parquet", columns=["id", "curve", "src"])
    pc = pc[pc.id.isin(ids)].drop_duplicates(["id", "curve"]).astype({"curve": np.int32, "src": np.int8})
    pc.to_parquet(out / "pool_src.parquet", index=False)


def cmd_oracle(a):
    """A reference cut set from the labels: every segment whose removal alone raises its window (t_gain > 0)."""
    d = pd.read_parquet(Path(a.out) / "segs.parquet", columns=["id", "ya", "c", "s", "t_gain"])
    d[d.t_gain > 1e-9][["id", "ya", "c", "s"]].to_parquet(a.cuts, index=False)
    print(f"oracle cuts: {int((d.t_gain > 1e-9).sum())} of {len(d)} segments -> {a.cuts}")


def cmd_verify(a):
    """A cut set scored on an all-wells extract: all / search / lock-box wells separately (as stage_verify.py)."""
    s = GS.Scorer(a.out)
    cand = s.evaluate(pd.read_parquet(a.cuts) if a.cuts else None, pd.read_parquet(a.moves) if a.moves else None)
    lock = set(Path(a.lockbox).read_text().split())
    pc, pk = cand.groupby("id").score.mean(), s.control.groupby("id").score.mean()
    mix = GS.MIX
    print(f"{a.name}: windows changed {cand.attrs['cut_windows']}, sub-segments removed {cand.attrs['cut_subs']}, "
          f"moved {cand.attrs['moved_subs']}")
    for label, ids in (("all", pc.index), ("search", [w for w in pc.index if w not in lock]),
                       ("lock-box", [w for w in pc.index if w in lock])):
        c, k = pc.reindex(ids), pk.reindex(ids)
        mode = s.wells["mode"].reindex(ids)
        cm, km = c.groupby(mode).mean(), k.groupby(mode).mean()
        wt = mix.reindex(cm.index).fillna(0)
        tc, tk = float((cm * wt).sum() / wt.sum()), float((km * wt).sum() / wt.sum())
        d = c - k
        half = d.groupby(s.wells["half"].reindex(ids)).mean()
        print(f"  {label:8s} wells {len(ids):3d}: b12 {c.mean():.6f} vs control {k.mean():.6f} ({d.mean():+.6f}), "
              f"test-mix {tc:.6f} vs {tk:.6f} ({tc - tk:+.6f}); better {int((d > 1e-9).sum())}, worse "
              f"{int((d < -1e-9).sum())}")
        print(f"           by mode {(cm - km).round(5).to_dict()}, by half {half.round(5).to_dict()}")


def _parts(pts, part, idx):
    """The runs of the point indices idx (consecutive, same part) as simplified polylines (lists of [x, y])."""
    out = []
    if len(idx) < 2:
        return out
    brk = np.flatnonzero((np.diff(idx) > 1) | (np.diff(part[idx]) != 0)) + 1
    for r in np.split(idx, brk):
        if len(r) < 2:
            continue
        q = pts[r]
        k = rdp_mask(q[:, 0].copy(), q[:, 1].copy(), 0.3)
        out.append(np.round(q[k], 2).tolist())
    return out


def _join(parts):
    cell = []
    for q in parts:
        if cell:
            cell.append(None)
        cell += q
    return cell


def edit_cell(cell, cuts, moves=None, cap=300):
    """A curves cell with segments cut ({curve: set((ya, s))}, null gaps) and moved ({curve: {(ya, s): to}}): to
    another curve of the well (its points become extra null-separated parts of that curve) or to a new curve
    (to >= NEW; new curves are appended while the well stays within `cap` curves, otherwise the segment stays where
    it is). Emptied curves are dropped. Returns (cell, new curves written, moves skipped for the cap)."""
    curves = json.loads(cell)
    parsed = parse(cell)
    moves = moves or {}
    labels = sorted({t for mv in moves.values() for t in mv.values() if t >= GS.NEW})
    allowed = set(labels[:max(0, cap - len(curves))])
    own, extra, skipped = {}, {}, 0
    for c in set(cuts) | set(moves):
        if c >= len(curves) or not parsed[c]:
            continue
        cc, mv = cuts.get(c, set()), moves.get(c, {})
        pts, part, seg, keys = segment(parsed[c])
        kt = [(int(y), int(s_)) for y, s_ in keys]
        drop = np.array([k in cc for k in kt])
        dest = np.array([-1 if k in cc else mv.get(k, -1) for k in kt], np.int64)
        bad = ((dest >= len(curves)) & (dest < GS.NEW)) | (dest == c) | ((dest >= GS.NEW) & ~np.isin(dest, list(allowed)))
        skipped += int(((dest >= GS.NEW) & ~np.isin(dest, list(allowed))).sum())
        dest[bad] = -1
        own[c] = _parts(pts, part, np.flatnonzero(~drop[seg] & (dest[seg] < 0)))
        for t in np.unique(dest[dest >= 0]):
            extra.setdefault(int(t), []).extend(_parts(pts, part, np.flatnonzero(dest[seg] == t)))
    out = []
    for c, cv in enumerate(curves):
        if c in own:
            body = own[c]
        else:
            body = None
        add = extra.get(c, [])
        if body is None:
            cell_c = cv + ([None] + _join(add) if add else [])
        else:
            cell_c = _join(body + add)
        if cell_c:
            out.append(cell_c)
    n_new = 0
    for t in labels:
        if t in extra and extra[t]:
            out.append(_join(extra[t]))
            n_new += 1
    return json.dumps(out, separators=(",", ":")), n_new, skipped


def cut_cell(cell, cuts):
    """A curves cell with the segments in cuts {curve: set((ya, s))} removed (null gaps; emptied curves dropped)."""
    return edit_cell(cell, cuts)[0]


def read_edits(cuts_path, moves_path):
    """{well: {curve: set((ya, s))}} cuts and {well: {curve: {(ya, s): to}}} moves from parquet files (or None)."""
    by_c, by_m = {}, {}
    if cuts_path:
        d = pd.read_parquet(cuts_path)
        for w, ya, c, s_ in zip(d["id"].astype(str), d["ya"].astype(int), d["c"].astype(int), d["s"].astype(int)):
            by_c.setdefault(w, {}).setdefault(c, set()).add((ya, s_))
    if moves_path:
        d = pd.read_parquet(moves_path)
        for w, ya, c, s_, t in zip(d["id"].astype(str), d["ya"].astype(int), d["c"].astype(int), d["s"].astype(int),
                                    d["to"].astype(np.int64)):
            by_m.setdefault(w, {}).setdefault(c, {})[(ya, s_)] = int(t)
    return by_c, by_m


def cmd_apply(a):
    kind = "subs" if a.split == "test" else "eval"
    sub = pd.read_csv(f"{DATA}/{kind}/{a.name}/submission.csv.zip", dtype={"id": str})
    by_c, by_m = read_edits(a.cuts, a.moves)
    cells, n_new, n_skip = [], 0, 0
    for w, cell in zip(sub.id, sub.curves):
        if w in by_c or w in by_m:
            cell, k, sk = edit_cell(cell, by_c.get(w, {}), by_m.get(w, {}))
            n_new += k
            n_skip += sk
        cells.append(cell)
    sub["curves"] = cells
    d = Path(f"{DATA}/{kind}/{a.new}")
    d.mkdir(parents=True, exist_ok=True)
    sub.to_csv(d / "submission.csv.zip", index=False, compression={"method": "zip", "archive_name": "submission.csv"})
    print(f"{kind}/{a.new}: cuts in {len(by_c)} wells, moves in {len(by_m)} wells; new curves {n_new}, moved segments "
          f"skipped for the 300-curve cap {n_skip}")
    if kind == "eval":
        sol = pd.read_csv(f"{DATA}/train_curves_b12.csv", dtype={"id": str})
        sol["Usage"] = "Public"
        print(f"{a.new}: b12 {M.score(sol, sub, 'id'):.6f}")


def cmd_check(a):
    """The applied edits (eval/NEW) scored by the metric vs the fast scorer's prediction, on the extract's wells."""
    s = GS.Scorer(a.out)
    fast = s.evaluate(pd.read_parquet(a.cuts) if a.cuts else None,
                      pd.read_parquet(a.moves) if a.moves else None).groupby("id").score.mean()
    base = s.base.groupby("id").score.mean()
    sol = pd.read_csv(f"{DATA}/train_curves_b12.csv", dtype={"id": str})
    sol = sol[sol.id.isin(base.index)]
    sol["Usage"] = "Public"
    res = {}
    for nm, ref in ((a.name, base), (a.new, fast)):
        sub = pd.read_csv(f"{DATA}/eval/{nm}/submission.csv.zip", dtype={"id": str})
        per = pd.Series(M.score_per_well(sol, sub[sub.id.isin(base.index)], "id")).dropna().reindex(ref.index)
        d = per - ref
        res[nm] = per
        print(f"{nm}: {len(ref)} wells, metric b12 {per.mean():.6f}, fast scorer {ref.mean():.6f} (mean diff "
              f"{d.mean():+.6f}, mean |diff| {d.abs().mean():.6f}, max |diff| {d.abs().max():.6f})")
    print(f"gain: metric {res[a.new].mean() - res[a.name].mean():+.6f} vs fast {fast.mean() - base.mean():+.6f}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract")
    e.add_argument("name")
    e.add_argument("out")
    e.add_argument("--pool", required=True)
    e.add_argument("--emb", required=True)
    e.add_argument("--emb-q", type=float, default=24.0)
    e.add_argument("--probs", required=True)
    e.add_argument("--split", default="b12", choices=["b12", "test"])
    e.add_argument("--fixed")
    e.add_argument("--wells")
    e.add_argument("--jobs", type=int, default=32)
    e.add_argument("--sample", type=int, default=0, help="only N random wells (a test run)")
    e.add_argument("--windows-only", action="store_true", help="only rewrite windows.pkl (b12)")
    s = sp.add_parser("subset")
    s.add_argument("src")
    s.add_argument("out")
    s.add_argument("lockbox")
    p = sp.add_parser("apply")
    p.add_argument("name")
    p.add_argument("cuts", nargs="?")
    p.add_argument("new")
    p.add_argument("--moves")
    p.add_argument("--split", default="b12", choices=["b12", "test"])
    c = sp.add_parser("check")
    c.add_argument("out")
    c.add_argument("name")
    c.add_argument("cuts", nargs="?")
    c.add_argument("new")
    c.add_argument("--moves")
    k = sp.add_parser("curves")
    k.add_argument("name")
    k.add_argument("out")
    k.add_argument("--pool", required=True)
    k.add_argument("--split", default="b12", choices=["b12", "test"])
    o = sp.add_parser("oracle")
    o.add_argument("out")
    o.add_argument("cuts")
    v = sp.add_parser("verify")
    v.add_argument("out")
    v.add_argument("lockbox")
    v.add_argument("cuts", nargs="?")
    v.add_argument("--moves")
    v.add_argument("--name", default="candidate")
    a = ap.parse_args()
    {"verify": cmd_verify, "extract": cmd_extract, "subset": cmd_subset, "apply": cmd_apply, "check": cmd_check, "curves": cmd_curves,
     "oracle": cmd_oracle}[a.cmd](a)


if __name__ == "__main__":
    main()
