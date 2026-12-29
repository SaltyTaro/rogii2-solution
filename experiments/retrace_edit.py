"""Row-interval edits from the re-tracer: where a final curve and its re-traced version (retrace_apply.py) disagree,
take the re-traced path over just those rows, each interval decided on its own. VM.

  python experiments/retrace_edit.py extract RUNDIR NAME --out TAG [--tag b12|test] [--tol 3]
      eval|subs/NAME + the run's masks -> eval|subs/TAG/submission.csv.zip (every curve re-traced, as
      retrace_apply.py) and eval|subs/TAG/edits.parquet: one row per interval of rows (inside one window of one
      curve) where both versions have points and differ by more than tol px (either end of the row's x extent);
      with label-free features and, on b12, the label `gain` = the change of the piece's F against the annotated
      curve it matches when this one interval takes the re-traced path (point counts of the metric's own samples;
      other intervals unchanged; h0 / n0 / g0 / ng and dh / dn / dg = the piece's counts and the interval's changes,
      which add up over the intervals of a piece).
  python experiments/retrace_edit.py gate NAME TAG [--thr 0 0.001 0.002 0.005] [--wells FILE] [--out NEW]
                                               [--test SUB TESTTAG]
      b12: a GBM on the features decides each interval (grouped 5-fold by well; --model cls = P(gain > 0) with the
      intervals weighted by |gain| x the value of their piece in the score, cut-offs on P; reg = the gain itself,
      cut-offs on the gain); for each cut-off the intervals above it are applied and the result scored officially (all wells, and the --wells subset = the lock-box), next to the
      label oracle (every interval with gain > 0) and to "apply everything". --out: the best cut-off's file as
      eval/NEW. --test: the b12 fit and cut-off on subs/SUB with subs/TESTTAG -> subs/TESTTAG-e (--test-out NAME:
      another name; --oof NEW: the fold predictions of an earlier b12 run, when only the test side is left).
      --extra TAG ...: the labelled intervals of other b12 extractions (another final file
      re-traced) as more training rows; a fold never trains on rows of the wells it scores; --extra-only 1: on
      those rows alone (2026-12-08: the crop-frame gate scored on full-scan b12 intervals, against a gate fitted on them).

Why intervals: a window piece (the unit of retrace_gate.py) is 1,600 rows and the stack's errors there are bursts of
10-30 samples (round 10); a re-trace that repairs one burst and spoils another nets nothing as a whole piece.
An applied interval replaces the original's points by the re-traced points on the rows of the interval where the
re-traced version has any (it never deletes: the stack decided that the curve exists there), and the result is ONE
row-ordered sequence, cut only where consecutive points are more than 6 px apart: the metric drops every gap-free
run shorter than 50 px, so swapped bursts joined by nulls would vanish (first version, 6 wells: every interval
-0.068, label oracle -0.008). Only pieces with an applied interval are rewritten (from their 1-px samples, RDP
0.25 px); everything else keeps its vertices. Pieces whose samples are not ordered by row offer no intervals.
"""
import argparse
import glob
import io
import json
import os
import sys
import zipfile
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import embfeat as EF  # noqa: E402
import retrace_apply as RA  # noqa: E402

D, R, M = RA.DATA, RA.R, RA.M
W = int(M.WINDOW)
TT = M.TAU + 1e-9
A = None
Image.MAX_IMAGE_PIXELS = None
FEATS = ["rows", "n_o", "n_r", "len_ratio", "agree", "agree_min", "taken", "miss_r", "dmax", "dmean", "w_o", "w_r",
         "near_o", "near_r", "pos", "piece_rows", "piece_dis", "n_slots", "mode_id", "p_agree", "p_agree50",
         "p_taken", "p_niv", "p_slope", "p_miss", "p_width", "p_near",
         # context (feats): the neighbouring intervals of the piece, the piece's intervals as a whole, and the
         # intervals of the window's other curves on the same rows
         "prev_gap", "next_gap", "prev_rows", "next_rows", "prev_dmax", "next_dmax", "prev_agree", "next_agree",
         "prev_taken", "next_taken", "p_dmax", "p_rows_iv", "p_agree_iv", "co_iv", "w_niv",
         # identity (extract --emb DIR: a segmentation model's per-run embedding tables, as embfeat.py reads them):
         # the share of each version's points of the interval under a table run, the distance of their mean
         # embedding from the piece's own (its rows outside the intervals), between the two, and the piece's spread
         "e_cov_o", "e_cov_r", "e_d_o", "e_d_r", "e_or", "e_dd", "p_e_std",
         # an earlier round (extract --prev RUNDIR NAME: its masks traced on its own input file): how far this
         # round's path and the current curve are from that round's path on the rows of the interval
         "pv_cov", "pv_drp", "pv_drp_max", "pv_dop", "pv_dop_max",
         # a second earlier round (--prev given twice) and the file from before every re-tracer round (--base NAME:
         # the same curve indices): the same distances to that round's path / to the stack's own curve. A path that
         # returns to the stack's curve undoes an earlier edit; one that repeats an earlier round's rejected path is
         # a second model saying the same thing
         "pv2_cov", "pv2_drp", "pv2_drp_max", "pv2_dop", "pv2_dop_max",
         "bs_cov", "bs_drp", "bs_drp_max", "bs_dop", "bs_dop_max",
         # the earlier rounds' MASKS (not their traced path: a mask can light both branches at a contact): the share
         # of this round's points / of the current curve's points of the interval that lie on a run of that mask
         "pv_mr", "pv_mo", "pv2_mr", "pv2_mo"]
PIDX = []      # per earlier round: {well: the zip with its masks}
PFX = ("pv", "pv2", "pv3")
KEY = ["id", "curve", "ya"]
MODE_ID = {"RGB": 0, "RGBA": 1, "P": 2, "1": 3, "L": 0}


def rows_of(pts, ya):
    return np.clip(np.floor(pts[:, 1] + 0.5).astype(np.int64) - ya, 0, W - 1)


def row_ext(pts, ya):
    """Per row of the window: min and max x of the points (inf / -inf where there are none), and each point's row."""
    lo, hi = np.full(W, np.inf), np.full(W, -np.inf)
    r = rows_of(pts, ya)
    if len(pts):
        np.minimum.at(lo, r, pts[:, 0])
        np.maximum.at(hi, r, pts[:, 0])
    return lo, hi, r


def covered(runs, pts, pad=2.0):
    """Which points lie on a mask run (arrays y, x0, x1 inclusive, ordered by row and x0), within pad px in x."""
    ry, rx0, rx1 = runs
    if len(pts) == 0 or len(ry) == 0:
        return np.zeros(len(pts), bool)
    y = np.floor(pts[:, 1] + 0.5).astype(np.int64)
    K = 1 << 20
    j = np.searchsorted(ry * K + rx0, y * K + np.floor(pts[:, 0] + pad).astype(np.int64), "right") - 1
    jj = np.maximum(j, 0)
    return (j >= 0) & (ry[jj] == y) & (pts[:, 0] <= rx1[jj] + pad)


def intervals(dis, gap=3, pad=1):
    idx = np.flatnonzero(dis)
    if len(idx) == 0:
        return []
    brk = np.flatnonzero(np.diff(idx) > gap + 1)
    s = np.concatenate([[idx[0]], idx[brk + 1]])
    e = np.concatenate([idx[brk], [idx[-1]]])
    return [(int(max(a - pad, 0)), int(min(b + pad, W - 1))) for a, b in zip(s, e)]


def f_of(h, n, hg, ng):
    if n <= 0 or ng <= 0:
        return 0.0
    p, r = h / n, hg / ng
    return 0.0 if p + r <= 0 else 2 * p * r / (p + r)


def partners(G, P):
    """The metric's assignment inside one window: {slot: (prepared piece or None, annotated index or -1, pair F)},
    the window's denominator pairs + (missed + spurious) / 2 and its sum of pair F."""
    out = {c: (p, -1, 0.0) for c, p in P.items()}
    ids = [c for c, p in P.items() if p is not None]
    if not ids:
        return out, 0.5 * len(G), 0.0
    F = np.array([[M._pair_f(P[c], g) for g in G] for c in ids])   # 0 under the metric's minimum of 0.5
    pairs, tot = 0, 0.0
    for a, j in zip(*linear_sum_assignment(-F)):
        if F[a, j] >= M.PAIR_F_MIN:
            out[ids[a]] = (P[ids[a]], int(j), float(F[a, j]))
            pairs += 1
            tot += float(F[a, j])
    return out, pairs + 0.5 * (len(G) - pairs) + 0.5 * (len(ids) - pairs), tot


def stamp(canvas, pts, ya, xa):
    """Mark the pixels within 3 px of a piece's points (window frame)."""
    if len(pts) < 2:
        return
    q = np.rint(pts - (xa, ya)).astype(np.int32)
    brk = np.flatnonzero(np.abs(np.diff(q, axis=0)).max(1) > 3) + 1   # never draw across a gap between parts
    segs = [np.ascontiguousarray(s) for s in np.split(q, brk) if len(s) > 1]
    if segs:
        cv2.polylines(canvas, segs, False, 1, 7, cv2.LINE_8)


def extract_well(task):
    wid, cell, x0, y0, gt_cell, zone_cell, prev_cells, base_cell = task
    curves = R.parse(cell)
    zp = RA.IDX.get(wid)
    if zp is None or not curves:
        return wid, cell, [], 0, None
    with zipfile.ZipFile(zp) as z:
        meta = np.load(io.BytesIO(z.read(f"{wid}/meta.npy")))
    off = np.array([x0, y0], float)
    order = np.argsort(meta[:, 0], kind="stable")
    cuts = np.searchsorted(meta[order, 0], np.arange(len(curves) + 1))
    new, tr, nrun, rws = [], {}, {}, []
    for ci, parts in enumerate(curves):
        rows = order[cuts[ci]: cuts[ci + 1]]
        loc = [q - off for q in parts]
        rt = agree = taken = None
        y_lo = 0
        if len(rows) and loc:
            rt, agree, taken, y_lo = RA.retrace_curve(zp, wid, rows, meta, RA.A.cfg, loc)
        if not rt:   # no path at all from the model: the curve stays, and offers no edits
            new.append(parts)
            continue
        rt = [q + off for q in rt]
        new.append(rt)
        po, _ = R.dense(parts)
        pr = R.dense(rt)[0]
        tr[ci] = (po, pr, agree, taken, y_lo + y0, parts, rt)
        nrun[ci] = RA.retrace_curve.nruns
    if not tr:
        return wid, RA.to_cell(new), [], 0, None
    srcs = []     # (feature prefix, {curve: reference path}): the earlier rounds' paths of every curve (the same
    for k_, (zidx, prev_cell) in enumerate(zip(PIDX, prev_cells)):   # curve index in their input files) ...
        prev, pruns = {}, {}
        zpp = zidx.get(wid)
        if prev_cell is not None and zpp is not None:
            pc = R.parse(prev_cell)
            with zipfile.ZipFile(zpp) as z:
                mp = np.load(io.BytesIO(z.read(f"{wid}/meta.npy")))
            op = np.argsort(mp[:, 0], kind="stable")
            cp = np.searchsorted(mp[op, 0], np.arange(len(pc) + 1))
            for ci in tr:
                if ci < len(pc) and pc[ci] and cp[ci + 1] > cp[ci]:
                    rp = RA.retrace_curve(zpp, wid, op[cp[ci]: cp[ci + 1]], mp, A.cfg_prev[k_],
                                          [q - off for q in pc[ci]])[0]
                    rn = RA.retrace_curve.runs
                    if rn is not None:
                        pruns[ci] = (rn[0].astype(np.int64) + int(y0), rn[1].astype(np.int64) + int(x0),
                                     rn[2].astype(np.int64) + int(x0))
                    if rp:
                        prev[ci] = R.dense([q + off for q in rp])[0]
        srcs.append((PFX[k_], prev, pruns))
    if A.base:    # ... and the curve itself in the file from before the re-tracer rounds
        bc = R.parse(base_cell) if base_cell is not None else []
        srcs.append(("bs", {ci: R.dense(bc[ci])[0] for ci in tr if ci < len(bc) and bc[ci]}, {}))
    G_parts = zone = None
    if gt_cell is not None:
        zone = np.asarray(json.loads(zone_cell), float).reshape(-1, 4)
        zone = np.stack([np.minimum(zone[:, 0], zone[:, 2]), np.minimum(zone[:, 1], zone[:, 3]),
                         np.maximum(zone[:, 0], zone[:, 2]), np.maximum(zone[:, 1], zone[:, 3])], 1)
        G_parts = M._Parts([p for p in R.parse(gt_cell) if p])
        samp = {ci: M._Sampled(*M._sample_curve(parts)) for ci, parts in enumerate(curves) if parts}
        Gw = {}
        for ya_ in np.arange(np.floor(zone[:, 1].min() / W) * W, zone[:, 3].max(), W):
            zc = zone.copy()
            zc[:, 1], zc[:, 3] = np.maximum(zc[:, 1], ya_), np.minimum(zc[:, 3], ya_ + W)
            zc = zc[zc[:, 3] > zc[:, 1]]
            g_ = G_parts.window(zc) if len(zc) else []
            if g_:
                Gw[int(ya_)] = (g_, zc)
        n_win = len(Gw)       # the well's score is the mean over these windows
    # the window pieces of every slot (also the slots without masks: they are "other curves" for near_o / near_r)
    win = {}
    dens = {ci: (tr[ci][0] if ci in tr else R.dense(parts)[0]) for ci, parts in enumerate(curves) if parts}
    for ci, po in dens.items():
        w = np.floor(po[:, 1] / W).astype(np.int64)
        for w_ in np.unique(w):
            win.setdefault(int(w_), []).append((ci, po[w == w_]))
    out, n_skip = [], 0
    tab = EF.read_table(wid) if EF.JOB.get("zips") else None
    if tab is not None and len(tab[4]) == 0:
        tab = None
    for w_, slots in win.items():
        ya = w_ * W
        cand = [(ci, O) for ci, O in slots if ci in tr]
        if not cand:
            continue
        xs = np.concatenate([O[:, 0] for _, O in slots])
        xa, xb = int(xs.min()) - 8, int(xs.max()) + 9
        cnt = part = None
        G, denom, sum_f = None, 0.0, 0.0
        if G_parts is not None:
            G, zc = Gw.get(int(ya), ([], None))
        for ci, O in cand:
            po, pr, agree, taken, y_img, _, _ = tr[ci]
            Rr = pr[np.floor(pr[:, 1] / W).astype(np.int64) == w_] if len(pr) else pr
            loO, hiO, rO = row_ext(O, ya)
            loR, hiR, rR = row_ext(Rr, ya)
            presO, presR = np.isfinite(loO), np.isfinite(loR)
            both = presO & presR
            d = np.zeros(W)
            d[both] = np.maximum(np.abs(loO[both] - loR[both]), np.abs(hiO[both] - hiR[both]))
            dis = both & (d > A.tol)
            ivs = intervals(dis)
            if not ivs:
                continue
            if (np.diff(rO) < 0).any() or (np.diff(rR) < 0).any():   # merge_piece needs row-ordered samples
                n_skip += 1
                continue
            if cnt is None:   # how many slots pass within 3 px of each pixel of the window
                cnt = np.zeros((W, xb - xa), np.uint8)
                for _, P in slots:
                    c = np.zeros_like(cnt)
                    stamp(c, P, ya, xa)
                    cnt += c
            own = np.zeros_like(cnt)
            stamp(own, O, ya, xa)
            oth = (cnt - own) > 0
            k = np.arange(ya, ya + W) - int(y_img)       # the tracer's per-row arrays start at image row y_lo
            ok = (k >= 0) & (k < len(agree))
            ag, tk = np.zeros(W, np.float32), np.zeros(W, np.float32)
            ag[ok], tk[ok] = agree[k[ok]], taken[k[ok]]
            refs = []
            for pfx, src, runs in srcs:
                loP = hiP = presP = cR = cO = None
                if ci in src:
                    Pw = src[ci][np.floor(src[ci][:, 1] / W).astype(np.int64) == w_]
                    loP, hiP, _ = row_ext(Pw, ya)
                    presP = np.isfinite(loP)
                if ci in runs:
                    cR, cO = covered(runs[ci], Rr), covered(runs[ci], O)
                refs.append((pfx, loP, hiP, presP, cR, cO))
            lab, paired, spur = None, None, 0.0
            if G is not None and len(G):
                if part is None:   # the metric's own assignment of this window's pieces to the annotated curves
                    part, denom, sum_f = partners(G, {c_: M._prepare_sampled([samp[c_]], zc) for c_, _ in slots})
                co, gj, fo = part[ci]
                paired = int(gj >= 0)
                if co is None:
                    # a piece the metric does not count (under 50 px inside the zone). If its edited version would
                    # count, the window gets one more spurious curve: sum F / denominator -> sum F / (denominator +
                    # 0.5), written in units of a piece's F and shared among the intervals by their rows
                    sub_all = np.zeros(W, bool)
                    for a, b in ivs:
                        sub_all[a: b + 1] = presR[a: b + 1]
                    mp = merge_piece(O, rO, Rr, rR, sub_all)
                    if mp and M._prepare_sampled([M._Sampled(*M._sample_curve(mp))], zc) is not None:
                        spur = -0.5 * sum_f / (denom + 0.5) / max(int(sub_all.sum()), 1)
                pot = False
                if co is not None and not paired:
                    # an unpaired piece: the annotated curve nobody is paired with that it fits best. With edits it
                    # may reach F 0.5 and become a pair (paired = 2: the counts are against that curve)
                    used, bf = {v[1] for v in part.values() if v[1] >= 0}, 0.0
                    for j_, g_ in enumerate(G):
                        if j_ in used:
                            continue
                        hh = int(np.isfinite(g_.tree.query(co.pts, distance_upper_bound=TT)[0]).sum())
                        if hh:
                            f_ = f_of(hh, len(co.pts), int(np.isfinite(
                                co.tree.query(g_.pts, distance_upper_bound=TT)[0]).sum()), len(g_.pts))
                            if f_ > bf:
                                bf, gj = f_, j_
                    pot = bf > 0
                if paired or pot:
                    g = G[gj]
                    inz = np.zeros(len(Rr), bool)   # the re-traced samples inside the zone (no minimum run length:
                    for zx0, zy0, zx1, zy1 in zc:   # they are joined to the original's)
                        inz |= (Rr[:, 0] >= zx0) & (Rr[:, 0] <= zx1) & (Rr[:, 1] >= zy0) & (Rr[:, 1] <= zy1)
                    Rz = Rr[inz]
                    hO = np.isfinite(g.tree.query(co.pts, distance_upper_bound=TT)[0])
                    gO = np.isfinite(co.tree.query(g.pts, distance_upper_bound=TT)[0])
                    if len(Rz):
                        hR = np.isfinite(g.tree.query(Rz, distance_upper_bound=TT)[0])
                        gR = np.isfinite(cKDTree(Rz).query(g.pts, distance_upper_bound=TT)[0])
                    else:
                        hR, gR = np.zeros(0, bool), np.zeros(len(g.pts), bool)
                    lab = (hO, gO, hR, gR, rows_of(co.pts, ya), rows_of(Rz, ya), rows_of(g.pts, ya), fo)
            if tab is not None:
                kO = EF.lookup(tab, np.maximum(np.rint(O[:, 0] - x0), 0).astype(np.int64),
                               np.maximum(np.rint(O[:, 1] - y0), 0).astype(np.int64))
                kR = EF.lookup(tab, np.maximum(np.rint(Rr[:, 0] - x0), 0).astype(np.int64),
                               np.maximum(np.rint(Rr[:, 1] - y0), 0).astype(np.int64))
                EO, ER = tab[3][np.maximum(kO, 0)], tab[3][np.maximum(kR, 0)]
                ivm = np.zeros(W, bool)
                for a, b in ivs:
                    ivm[a: b + 1] = True
                rm = (kO >= 0) & ~ivm[rO]
                if rm.sum() < 5:
                    rm = kO >= 0
                e_ref = EO[rm].mean(0) if rm.any() else None
                e_std = float(np.sqrt(((EO[rm] - e_ref) ** 2).sum(1).mean())) if rm.any() else np.nan
            xo = np.clip(np.rint(O[:, 0]).astype(np.int64) - xa, 0, cnt.shape[1] - 1)
            pf = dict(p_agree=float(ag[presO].mean()), p_agree50=float((ag[presO] >= 0.5).mean()),
                      p_taken=float(tk[presR].mean()) if presR.any() else 0.0, p_niv=len(ivs),
                      p_slope=len(O) / max(int(presO.sum()), 1), p_miss=float((presO & ~presR).sum() / presO.sum()),
                      p_width=float(hiO[presO].max() - loO[presO].min()), p_near=float(oth[rO, xo].mean()))
            xr = np.clip(np.rint(Rr[:, 0]).astype(np.int64) - xa, 0, cnt.shape[1] - 1) if len(Rr) else np.zeros(0, np.int64)
            if A.rows:      # per-row arrays of the window for the dump (--rows)
                nO, nR, nr = np.zeros(W, np.uint8), np.zeros(W, np.uint8), np.zeros(W, np.uint8)
                np.maximum.at(nO, rO, oth[rO, xo].astype(np.uint8))
                if len(Rr):
                    np.maximum.at(nR, rR, oth[rR, xr].astype(np.uint8))
                nr[ok] = nrun[ci][k[ok]]
                eOr, eRr = np.full(W, np.nan, np.float32), np.full(W, np.nan, np.float32)
                if tab is not None and e_ref is not None:
                    eOr[rO[kO >= 0]] = np.linalg.norm(EO[kO >= 0] - e_ref, axis=1)
                    eRr[rR[kR >= 0]] = np.linalg.norm(ER[kR >= 0] - e_ref, axis=1)
            for a, b in ivs:
                sub = np.zeros(W, bool)          # the rows that take the re-traced points
                sub[a: b + 1] = presR[a: b + 1]
                mO, mR = sub[rO], sub[rR]
                sl = slice(a, b + 1)
                bo = both[sl]
                f = dict(id=wid, curve=ci, ya=ya, a=a, b=b, rows=b - a + 1, n_o=int(mO.sum()), n_r=int(mR.sum()),
                         agree=float(ag[sl][presO[sl]].mean()) if presO[sl].any() else 0.0,
                         agree_min=float(ag[sl][presO[sl]].min()) if presO[sl].any() else 0.0,
                         taken=float(tk[sl][presR[sl]].mean()) if presR[sl].any() else 0.0,
                         miss_r=float((presO[sl] & ~presR[sl]).mean()),
                         dmax=float(d[sl][bo].max()) if bo.any() else -1.0,
                         dmean=float(d[sl][bo].mean()) if bo.any() else -1.0,
                         w_o=float((hiO[sl] - loO[sl])[presO[sl]].mean()) if presO[sl].any() else 0.0,
                         w_r=float((hiR[sl] - loR[sl])[presR[sl]].mean()) if presR[sl].any() else 0.0,
                         near_o=float(oth[rO[mO], xo[mO]].mean()) if mO.any() else 0.0,
                         near_r=float(oth[rR[mR], xr[mR]].mean()) if mR.any() else 0.0,
                         pos=a / W, piece_rows=int(presO.sum()), piece_dis=float(dis.sum() / max(presO.sum(), 1)),
                         n_slots=len(slots), **pf)
                if A.rows:
                    s2 = slice(max(a - A.rows, 0), min(b + A.rows, W - 1) + 1)
                    xref = float(np.rint(0.5 * (loO[sl][bo] + hiO[sl][bo]).mean()))
                    X = np.stack([loO[s2], hiO[s2], loR[s2], hiR[s2]], 1) - xref
                    X[~np.isfinite(X)] = np.nan
                    f["x_ref"] = xref
                    rws.append((np.arange(s2.start, s2.stop, dtype=np.int16), X.astype(np.float16),
                                np.stack([np.rint(ag[s2] * 255), np.rint(tk[s2] * 255), nr[s2], nO[s2], nR[s2]],
                                         1).astype(np.uint8), np.stack([eOr[s2], eRr[s2]], 1).astype(np.float16)))
                for pfx, loP, hiP, presP, cR, cO in refs:
                    if cR is not None:
                        f[pfx + "_mr"] = float(cR[mR].mean()) if mR.any() else np.nan
                        f[pfx + "_mo"] = float(cO[mO].mean()) if mO.any() else np.nan
                    bp = sub & presP if presP is not None else np.zeros(W, bool)
                    f[pfx + "_cov"] = float(bp.sum() / max(int(sub.sum()), 1))
                    if bp.any():
                        drp = np.maximum(np.abs(loR[bp] - loP[bp]), np.abs(hiR[bp] - hiP[bp]))
                        f[pfx + "_drp"], f[pfx + "_drp_max"] = float(drp.mean()), float(drp.max())
                        bq = bp & presO
                        if bq.any():
                            dop = np.maximum(np.abs(loO[bq] - loP[bq]), np.abs(hiO[bq] - hiP[bq]))
                            f[pfx + "_dop"], f[pfx + "_dop_max"] = float(dop.mean()), float(dop.max())
                if tab is not None:
                    ho, hr = mO & (kO >= 0), mR & (kR >= 0)
                    eo = EO[ho].mean(0) if ho.any() else None
                    er = ER[hr].mean(0) if hr.any() else None
                    f.update(e_cov_o=float(ho.sum() / max(int(mO.sum()), 1)),
                             e_cov_r=float(hr.sum() / max(int(mR.sum()), 1)), p_e_std=e_std,
                             e_d_o=float(np.linalg.norm(eo - e_ref)) if eo is not None and e_ref is not None else np.nan,
                             e_d_r=float(np.linalg.norm(er - e_ref)) if er is not None and e_ref is not None else np.nan,
                             e_or=float(np.linalg.norm(eo - er)) if eo is not None and er is not None else np.nan)
                if paired is not None:
                    f.update(n_win=n_win, denom=denom)
                if lab is not None:
                    hO, gO, hR, gR, rcO, rcR, rG, fo = lab
                    cO, cR, cG = sub[rcO], sub[rcR], sub[rG]
                    h0, n0, g0, ng = int(hO.sum()), len(hO), int(gO.sum()), len(gO)
                    dh, dn = int(hR[cR].sum()) - int(hO[cO].sum()), int(cR.sum()) - int(cO.sum())
                    dg = int(gR[cG].sum()) - int(gO[cG].sum())
                    f0, f1 = f_of(h0, n0, g0, ng), f_of(h0 + dh, n0 + dn, g0 + dg, ng)
                    if paired:
                        f.update(gain=f1 - f0, f_o=fo, f_cnt=f0, h0=h0, n0=n0, g0=g0, ng=ng, dh=dh, dn=dn, dg=dg,
                                 paired=1)
                    else:      # counts 0 now; a pair worth F once the piece reaches 0.5
                        f.update(gain=f1 if f1 >= M.PAIR_F_MIN else 0.0, f_o=0.0, f_cnt=f0, h0=h0, n0=n0, g0=g0,
                                 ng=ng, dh=dh, dn=dn, dg=dg, paired=2)
                elif paired == 0:   # a piece the metric pairs with nothing: its geometry does not score
                    f.update(gain=spur * int(sub.sum()), paired=-1 if spur else 0)
                out.append(f)
    if rws:      # one block per well: rows per interval, then the concatenated per-row arrays
        rws = (np.array([len(r[0]) for r in rws], np.int32),) + tuple(np.concatenate([r[i] for r in rws])
                                                                     for i in range(4))
    return wid, RA.to_cell(new), out, n_skip, rws or None


def merge_piece(O, rO, Rr, rR, use, join=6.0, eps=0.25):
    """A window piece with the rows in `use` taken from the re-traced samples (Rr) and the others from the original
    (O): one row-ordered sequence (both are ordered by row), cut where consecutive points are > join px apart."""
    kO, kR = ~use[rO], use[rR]
    pts = np.concatenate([O[kO], Rr[kR]])
    pts = pts[np.argsort(np.concatenate([rO[kO], rR[kR]]), kind="stable")]
    if len(pts) < 2:
        return []
    out = []
    for q in np.split(pts, np.flatnonzero(np.hypot(*np.diff(pts, axis=0).T) > join) + 1):
        if len(q) < 2:
            continue
        out.append(q[RA.rdp_mask(np.ascontiguousarray(q[:, 0]), np.ascontiguousarray(q[:, 1]), eps)])
    return out


def apply_well(task):
    """The original curves with the chosen intervals taken from the re-traced version. sel: {curve: {ya: [(a, b)]}}"""
    wid, cell_o, cell_r, sel = task
    if not sel:
        return wid, cell_o
    co, cr = R.parse(cell_o), R.parse(cell_r)
    assert len(co) == len(cr), (wid, len(co), len(cr))
    out = []
    for i, parts in enumerate(co):
        s = sel.get(i)
        if not s:
            out.append(parts)
            continue
        po, pr = R.dense(parts)[0], R.dense(cr[i])[0]
        wo, wr = np.floor(po[:, 1] / W).astype(np.int64), np.floor(pr[:, 1] / W).astype(np.int64)
        new = R.cut(parts, set(s))
        for ya, ivs in s.items():
            mo, mr = wo == ya // W, wr == ya // W
            O, Rr = po[mo], pr[mr]
            rO, rR = rows_of(O, ya), rows_of(Rr, ya)
            use, pres = np.zeros(W, bool), np.zeros(W, bool)
            for a, b in ivs:
                use[a: b + 1] = True
            pres[rR] = True
            new += merge_piece(O, rO, Rr, rR, use & pres)
        new.sort(key=lambda q: float(q[0][1]))
        out.append(new)
    return wid, RA.to_cell(out)


def apply(sub_o, sub_r, edits, take, jobs=32):
    sel = {}
    for wid, ci, ya, a, b in edits.loc[take, ["id", "curve", "ya", "a", "b"]].itertuples(index=False):
        sel.setdefault(wid, {}).setdefault(int(ci), {}).setdefault(int(ya), []).append((int(a), int(b)))
    r = sub_r.set_index("id").curves
    tasks = [(i, c, r[i], sel.get(i)) for i, c in zip(sub_o.id, sub_o.curves)]
    with Pool(jobs) as pool:
        res = pool.map(apply_well, tasks, chunksize=2)
    return pd.DataFrame(res, columns=["id", "curves"])


def save(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False, compression=dict(method="zip", archive_name="submission.csv"))


def cmd_extract(a):
    RA.A = a
    a.cfg = json.load(open(os.path.join(a.run, "cfg.json")))
    if a.emb:
        EF.JOB.update(zips=sorted(glob.glob(f"{a.emb}/emb_{a.tag}_*.zip")), open={}, q=a.emb_q)
        assert EF.JOB["zips"], f"no emb_{a.tag}_*.zip in {a.emb}"
    for zp in sorted(glob.glob(os.path.join(a.run, f"rt_{a.mask_tag or a.tag}_*.zip"))):
        with zipfile.ZipFile(zp) as z:
            for n in z.namelist():
                if n.endswith("/meta.npy"):
                    RA.IDX[n.split("/")[0]] = zp
    test = a.tag == "test"
    root = "subs" if test else "eval"
    sub = pd.read_csv(f"{D}/{root}/{a.name}/submission.csv.zip", dtype={"id": str})
    if test:
        tasks = [(i, c, 0, 0, None, None) for i, c in zip(sub.id, sub.curves)]
    else:
        cr = pd.read_csv(f"{D}/kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")
        g = pd.read_csv(f"{D}/train_curves_{a.tag}.csv", dtype={"id": str}).set_index("id")
        tasks = [(i, c, int(cr.x0[i]), int(cr.y0[i]), g.curves[i], g.zone[i]) for i, c in zip(sub.id, sub.curves)]
    pv, a.cfg_prev = [], []
    assert len(a.prev or []) <= len(PFX), "at most three --prev"
    for run_p, name_p in a.prev or []:
        a.cfg_prev.append(json.load(open(os.path.join(run_p, "cfg.json"))))
        idx = {}
        for zp in sorted(glob.glob(os.path.join(run_p, f"rt_{a.mask_tag or a.tag}_*.zip"))):
            with zipfile.ZipFile(zp) as z:
                for n in z.namelist():
                    if n.endswith("/meta.npy"):
                        idx[n.split("/")[0]] = zp
        assert idx, f"no rt_{a.mask_tag or a.tag}_*.zip masks in {run_p}"
        PIDX.append(idx)
        pv.append(pd.read_csv(f"{D}/{root}/{name_p}/submission.csv.zip", dtype={"id": str}).set_index("id").curves.to_dict())
        print(f"earlier round ({PFX[len(pv) - 1]}_*): {len(idx)} wells in {run_p}, curves of {root}/{name_p}", flush=True)
    bs = {}
    if a.base:
        bs = pd.read_csv(f"{D}/{root}/{a.base}/submission.csv.zip", dtype={"id": str}).set_index("id").curves.to_dict()
        print(f"before the re-tracer rounds (bs_*): curves of {root}/{a.base}", flush=True)
    tasks = [t + (tuple(p.get(t[0]) for p in pv), bs.get(t[0])) for t in tasks]
    if a.limit:
        tasks = [t for t in tasks if t[0] in RA.IDX][: a.limit]
    print(f"{len(RA.IDX)} wells in {a.run} ({a.tag}); {len(tasks)} wells of {root}/{a.name}", flush=True)
    with Pool(a.jobs) as pool:
        res = pool.map(extract_well, tasks, chunksize=1)
    save(pd.DataFrame({"id": [r[0] for r in res], "curves": [r[1] for r in res]}),
         f"{D}/{root}/{a.out}/submission.csv.zip")
    e = pd.DataFrame([f for r in res for f in r[2]])
    e.to_parquet(f"{D}/{root}/{a.out}/edits.parquet")
    if a.rows:
        rw = [r[4] for r in res if r[4] is not None]
        off = np.concatenate([[0], np.cumsum(np.concatenate([r[0] for r in rw]))]).astype(np.int64)
        assert len(off) == len(e) + 1, (len(off), len(e))
        np.save(f"{D}/{root}/{a.out}/rows_off.npy", off)
        for i, nm in enumerate(("r", "x", "u8", "e"), 1):
            np.save(f"{D}/{root}/{a.out}/rows_{nm}.npy", np.concatenate([r[i] for r in rw]))
        print(f"per-row dump: {off[-1]} rows of {len(e)} intervals (+-{a.rows} rows of context)", flush=True)
    print(f"{sum(r[3] for r in res)} pieces with differences are not ordered by row (no intervals offered)")
    print(f"{len(e)} intervals in {e.groupby(['id', 'curve', 'ya']).ngroups if len(e) else 0} pieces of "
          f"{e.id.nunique() if len(e) else 0} wells; rows per interval: median {e.rows.median():.0f}, mean "
          f"{e.rows.mean():.1f}; without a re-traced path {(e.n_r == 0).mean():.3f}", flush=True)
    if "gain" in e:
        m = e.gain.notna()
        print(f"in annotated windows {int(m.sum())}, of pieces the metric pairs {int((e.paired == 1).sum())}, of "
              f"uncounted pieces that the edits would turn into spurious curves {int((e.paired == -1).sum())} "
              f"(sum of their labels {e.gain[e.paired == -1].sum():.1f}); max "
              f"|F from the counts - the metric's pair F| {(e.f_cnt - e.f_o).abs().max():.2e}", flush=True)
        print(f"labelled {int(m.sum())}: gain > 0.0005 {(e.gain[m] > 5e-4).mean():.3f}, < -0.0005 "
              f"{(e.gain[m] < -5e-4).mean():.3f}; sum of positive gains per piece-window "
              f"{e.gain[m].clip(lower=0).sum():.1f}, of all gains {e.gain[m].sum():.1f}", flush=True)


def feats(e, mode):
    e = e.reset_index(drop=True)
    e["len_ratio"] = e.n_r / e.n_o.clip(lower=1)
    e["mode_id"] = e.id.map(mode).map(MODE_ID).fillna(0)
    if "e_d_o" in e:
        e["e_dd"] = e.e_d_o - e.e_d_r
    o = e.sort_values(KEY + ["a"])
    g = o.groupby(KEY, sort=False)
    e["prev_gap"] = (o.a - g.b.shift(1)).fillna(2000)
    e["next_gap"] = (g.a.shift(-1) - o.b).fillna(2000)
    for c in ("rows", "dmax", "agree", "taken"):
        e["prev_" + c] = g[c].shift(1).fillna(-1)
        e["next_" + c] = g[c].shift(-1).fillna(-1)
    e["p_dmax"] = g.dmax.transform("max")
    e["p_rows_iv"] = g.rows.transform("sum")
    e["p_agree_iv"] = g.agree.transform("mean")
    co = np.zeros(len(e))          # how many other intervals of the window overlap this one in rows
    av, bv = e.a.values, e.b.values
    for idx in e.groupby(["id", "ya"], sort=False).indices.values():
        sa, sb = np.sort(av[idx]), np.sort(bv[idx])
        co[idx] = np.searchsorted(sa, bv[idx], "right") - np.searchsorted(sb, av[idx], "left") - 1
    e["co_iv"] = co
    e["w_niv"] = e.groupby(["id", "ya"]).a.transform("size")
    return e


def cmd_gate(a):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold

    P = dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=40, random_state=0)
    PC = dict(P, max_iter=1500, learning_rate=0.03, max_leaf_nodes=127)
    cr = pd.read_csv(f"{D}/kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")
    mode = cr["mode"]
    sol = pd.read_csv(f"{D}/train_curves_b12.csv", dtype={"id": str})
    sol["Usage"] = "Public"
    so = pd.read_csv(f"{D}/eval/{a.name}/submission.csv.zip", dtype={"id": str})
    sr = pd.read_csv(f"{D}/eval/{a.tag}/submission.csv.zip", dtype={"id": str})
    so = so[so.id.isin(sr.id)].reset_index(drop=True)   # an extract with --limit holds a few wells only
    e = feats(pd.read_parquet(f"{D}/eval/{a.tag}/edits.parquet"), mode)
    if not a.pot:      # unpaired pieces that an edit could pair (paired = 2): no label, as before 2026-12-03
        e.loc[e.paired == 2, "gain"] = 0.0
    lab = e.gain.notna()
    ex = None
    if a.extra:
        ex = pd.concat([feats(pd.read_parquet(f"{D}/eval/{t}/edits.parquet"), mode) for t in a.extra],
                       ignore_index=True)
        ex = ex[ex.gain.notna()].reset_index(drop=True)
        print(f"extra training rows: {len(ex)} labelled intervals of {', '.join(a.extra)}", flush=True)
    # without --emb at extraction there are no identity columns
    assert ex is not None or not a.extra_only, "--extra-only needs --extra"
    cols = [c for c in FEATS if c in e and (ex is None or c in ex) and not c.startswith(tuple(a.drop or ()))]
    if a.drop:
        print(f"features left out (--drop): {[c for c in FEATS if c in e and c.startswith(tuple(a.drop))]}", flush=True)
    X, y = e[cols].astype(float), e.gain
    # what one unit of a piece's F is worth in the b12 score: 1 / (wells x the well's scored windows x the window's
    # pairs + (missed + spurious) / 2); the fit is weighted by it (most intervals lie in dense wells of many windows)
    e["val"] = (1.0 / (so.id.nunique() * e.n_win * e.denom.clip(lower=0.5))).where(lab, 0.0)
    wt = (e.val / e.val[lab].mean()).values if a.weighted else np.ones(len(e))
    if ex is not None:
        XE, ye = ex[cols].astype(float), ex.gain.values
        we = np.ones(len(ex))
        if a.weighted:
            we = (1.0 / (so.id.nunique() * ex.n_win * ex.denom.clip(lower=0.5)) / e.val[lab].mean()).values

    def fit(idx, xi=None):
        """The gate from the labelled rows idx. cls: P(the gain is positive), every interval weighted by |gain| x the
        value of its piece = the cost of deciding it wrongly (b12 first-order estimates: regression of the gain
        +0.0017, this +0.0026, with the context features and the larger model +0.0029); reg: the gain itself,
        weighted by the value."""
        if a.extra_only:         # the gate as another extraction fits it, scored on this one (cross-fit)
            idx = idx[:0]
        Xt, yt, wv = X.iloc[idx], y.values[idx], wt[idx]
        if ex is not None:       # xi: the extra rows this fit may see (None = all)
            xi = np.arange(len(ex)) if xi is None else xi
            Xt, yt, wv = pd.concat([Xt, XE.iloc[xi]], ignore_index=True), np.r_[yt, ye[xi]], np.r_[wv, we[xi]]
        if a.model == "cls":
            w = np.abs(yt) * wv
            m = HistGradientBoostingClassifier(**PC).fit(Xt[w > 0], yt[w > 0] > 0, sample_weight=w[w > 0])
            return lambda x: m.predict_proba(x)[:, 1]
        return HistGradientBoostingRegressor(**P).fit(Xt, yt, sample_weight=wv).predict

    oof = pd.Series(np.nan, e.index)
    if a.oof:      # the OOF predictions of an earlier run of this gate (its --out), instead of the five fold fits
        po = pd.read_parquet(f"{D}/eval/{a.oof}/edits_oof.parquet", columns=KEY + ["a", "b", "oof"])
        assert len(po) == len(e) and all((po[c].values == e[c].values).all() for c in KEY + ["a", "b"]), a.oof
        oof[:] = po.oof.values
        print(f"OOF predictions from eval/{a.oof}", flush=True)
    else:
        for f_tr, f_te in GroupKFold(5).split(X, groups=e.id):
            xi = None if ex is None else np.flatnonzero(~ex.id.isin(set(e.id.values[f_te])).values)
            oof.iloc[f_te] = fit(f_tr[lab.values[f_tr]], xi)(X.iloc[f_te])
    yy, pp = y[lab], oof[lab]
    est = e.val * e.gain.fillna(0.0)
    print("first-order estimate of the b12 change: label oracle " + f"{est[e.gain > 0].sum():+.5f}, every interval "
          f"{est.sum():+.5f}, " + ", ".join(f"gbm > {t:g} {est[oof > t].sum():+.5f}" for t in a.thr), flush=True)
    print(f"{len(e)} intervals, {int(lab.sum())} labelled; gain > 0.0005: {(yy > 5e-4).mean():.3f}, < -0.0005: "
          f"{(yy < -5e-4).mean():.3f}; OOF corr {np.corrcoef(pp, yy)[0, 1]:.3f}; "
          + "; ".join(f"pred > {t:g}: {(pp > t).mean():.3f} of intervals, mean gain {yy[pp > t].mean():+.5f}, "
                      f"positive {(yy[pp > t] > 0).mean():.2f}" for t in a.thr), flush=True)
    subs = {a.name: so, "all re-traced": sr, "every interval": apply(so, sr, e, pd.Series(True, e.index)),
            "label oracle (gain > 0)": apply(so, sr, e, (e.gain > 0).fillna(False))}
    for t in a.thr:
        subs[f"gbm > {t:g}"] = apply(so, sr, e, (oof > t).fillna(False))
    res = RA.report(sol, mode, subs)
    if a.wells:
        ids = set(open(a.wells).read().split())
        print(f"-- subset {a.wells} ({len(ids)} wells)")
        RA.report(sol[sol.id.isin(ids)], mode, {k: v[v.id.isin(ids)] for k, v in subs.items()})
    best = max((k for k in subs if k.startswith("gbm")), key=lambda k: res[k][1])
    t_best = float(best.split(">")[1])
    print(f"best cut-off by test-mix: {best}")
    if a.out:
        save(subs[best], f"{D}/eval/{a.out}/submission.csv.zip")
        e.assign(oof=oof).to_parquet(f"{D}/eval/{a.out}/edits_oof.parquet")
    if a.test:
        to = pd.read_csv(f"{D}/subs/{a.test[0]}/submission.csv.zip", dtype={"id": str})
        trt = pd.read_csv(f"{D}/subs/{a.test[1]}/submission.csv.zip", dtype={"id": str})
        files = {os.path.splitext(os.path.basename(f))[0]: f for f in glob.glob(f"{D}/test_images_0*/*.tif")}
        tm = {}
        for w in to.id:
            with Image.open(files[w]) as t:
                tm[w] = t.mode
        te = feats(pd.read_parquet(f"{D}/subs/{a.test[1]}/edits.parquet"), pd.Series(tm))
        pred = pd.Series(fit(np.flatnonzero(lab.values))(te[cols].astype(float)), te.index)
        tout = a.test_out or a.test[1] + "-e"
        save(apply(to, trt, te, pred > t_best), f"{D}/subs/{tout}/submission.csv.zip")
        te.assign(pred=pred).to_parquet(f"{D}/subs/{tout}/edits_pred.parquet")
        print(f"test: {int((pred > t_best).sum())} of {len(te)} intervals applied (cut-off {t_best:g}; b12: "
              f"{(oof > t_best).mean():.3f} of its intervals, test {(pred > t_best).mean():.3f}) -> subs/{tout}")
        for nm, d_, p_ in (("b12", e, oof), ("test", te, pred)):
            g_ = pd.DataFrame({"mode": d_.mode_id, "take": p_ > t_best}).groupby("mode")["take"].agg(["size", "mean"])
            print(f"  {nm} by scan mode (0 RGB, 1 RGBA, 2 P, 3 1-bit): " + ", ".join(
                f"{int(k)}: {int(r['size'])} intervals, {r['mean']:.3f} applied" for k, r in g_.iterrows()))


def main():
    global A
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    x = s.add_parser("extract")
    x.add_argument("run")
    x.add_argument("name")
    x.add_argument("--out", required=True)
    x.add_argument("--tag", default="b12")
    x.add_argument("--mask-tag", help="the masks' tag in RUNDIR and every --prev run when it is not --tag "
                   "(b12full: the re-tracer on b12's full scans, scored in a full-scan root)")
    x.add_argument("--tol", type=float, default=3.0)
    x.add_argument("--thr", type=int, default=128)
    x.add_argument("--wide", type=float, default=12)
    x.add_argument("--h", type=float, default=3)
    x.add_argument("--link", type=float, default=8)
    x.add_argument("--reacq", type=float, default=6)
    x.add_argument("--jobs", type=int, default=32)
    x.add_argument("--limit", type=int, default=0)
    x.add_argument("--emb", help="directory with emb_<tag>_*.zip: identity features (embfeat.py's tables)")
    x.add_argument("--emb-q", type=float, default=24.0)
    x.add_argument("--rows", type=int, default=0,
                   help="N > 0: also dump per-row arrays of every interval with N rows of context either side "
                        "(rows_off / rows_r / rows_x / rows_u8 / rows_e.npy, in the table's order; column x_ref)")
    x.add_argument("--prev", nargs=2, metavar=("RUNDIR", "NAME"), action="append",
                   help="an earlier round: its run directory and the file it re-traced (features pv_*; a second "
                        "--prev gives pv2_*)")
    x.add_argument("--base", help="the file from before every re-tracer round, same curve indices (features bs_*)")
    g = s.add_parser("gate")
    g.add_argument("name")
    g.add_argument("tag")
    g.add_argument("--thr", type=float, nargs="+", default=[0.45, 0.5, 0.55])
    g.add_argument("--model", default="cls", choices=["cls", "reg"])
    g.add_argument("--wells")
    g.add_argument("--weighted", type=int, default=1)
    g.add_argument("--out")
    g.add_argument("--test", nargs=2)
    g.add_argument("--test-out", help="name of the test file (default TESTTAG-e)")
    g.add_argument("--pot", type=int, default=0,
                   help="1: keep the labels of unpaired pieces that one interval would pair (paired = 2)")
    g.add_argument("--oof", help="eval/NAME/edits_oof.parquet of an earlier run of the same gate: skip the fold fits")
    g.add_argument("--extra", nargs="+", help="other b12 extractions (eval/TAG/edits.parquet) as more training rows")
    g.add_argument("--extra-only", type=int, default=0,
                   help="1: fit on the --extra rows alone (never the wells scored), e.g. a crop-frame table's gate "
                        "scored on a full-scan extraction of the same wells")
    g.add_argument("--drop", nargs="+", help="leave out the features whose names start with one of these (ablation)")
    A = p.parse_args()
    (cmd_extract if A.cmd == "extract" else cmd_gate)(A)


if __name__ == "__main__":
    main()
