"""The re-tracer's masks (kernels/retrace/retrace.py: rt_<tag>_*.zip) -> re-traced curves. VM.

  python experiments/retrace_apply.py RUNDIR NAME --out NEW [--thr 128 --wide 12 --h 3 --link 8 --reacq 6]
      b12: eval/NAME -> eval/NEW = every curve re-traced where the model gives a path (a curve without one stays),
      eval/NEW/pieces.parquet = per (well, curve, window): F of the original piece against its best annotated curve,
      F of the re-traced piece against that same curve, label-free agreement features; eval/NEW-orc = the re-traced
      piece wherever it has the higher F against the original piece's curve (label oracle: what a perfect choice
      between the two versions of a matched piece is worth), and the three official scores.
  python experiments/retrace_apply.py RUNDIR NAME --out NEW --tag test
      test: subs/NAME -> subs/NEW (all re-traced) and subs/NEW/pieces.parquet (features only)

Per curve: the middle zones of its crops are averaged where they overlap (every row lies in two), cut into runs of
P >= thr per row, and followed downwards: the run nearest the previous point (within `link` px per row skipped),
else the run under the original curve (within `reacq` px: a new part), else nothing on that row. A run at least
`wide` px wide is a horizontal stroke and gives its two ends (inset h), entered from the nearer side, as refine.py
does on the probability maps. Rows more than 4 apart start a new part. Then RDP 0.8 px.
Only rows that the original curve covers are traced. A final curve is a SLOT: pieces of several physical curves,
cut at the metric's window borders, joined by nulls (slot packing), and a piece that ends at a border usually
continues in the scan: the model, anchored on the piece's last rows, draws that continuation into the next window,
where the stack had dropped it (6 wells of the smoke model: 768 of 2,049 re-traced pieces lay in windows where the
original had nothing, all re-traced 0.587 vs 0.851).
"""
import argparse
import glob
import io
import json
import os
import sys
import zipfile
from functools import lru_cache
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from numba import njit
from scipy.spatial import cKDTree

DATA = os.environ.get("ROGII_DATA", "/data/rogii")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DATA)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import metric as M  # noqa: E402
import rescore as R  # noqa: E402
from link import MAX_PART_PX, rdp_mask  # noqa: E402
from refine import densify  # noqa: E402

W = M.WINDOW
A = None
IDX = {}
BL = 4096
MIX = pd.Series({"RGB": .569, "1": .192, "P": .184, "RGBA": .051})


@njit(cache=True)
def trace(ptr, rx0, rx1, rp, gx, wide, h, link, reacq):
    """Follow the runs (row pointer ptr over rows 0..n-1; rx0, rx1 inclusive; rp mean P) downwards. gx = the original
    curve's x per row (nan where it has none). -> x, row, new-part flag of every point, P of the run under the
    original curve per row (0 where none), P of the run taken per row (0 where none)."""
    n = len(ptr) - 1
    ox = np.empty(2 * n, np.float64)
    oy = np.empty(2 * n, np.float64)
    nb = np.zeros(2 * n, np.uint8)
    agree = np.zeros(n, np.float32)
    taken = np.zeros(n, np.float32)
    m, prev, last = 0, np.nan, -100
    for r in range(n):
        a, b = ptr[r], ptr[r + 1]
        g = gx[r]
        if np.isnan(g):   # a row the original piece does not cover: never extend it (see the docstring)
            prev = np.nan
            continue
        if a == b:
            continue
        for j in range(a, b):
            if rx0[j] - 2 <= g <= rx1[j] + 2 and rp[j] > agree[r]:
                agree[r] = rp[j]
        best, bd = -1, 1e9
        if not np.isnan(prev):
            for j in range(a, b):
                d = 0.0 if rx0[j] - 1 <= prev <= rx1[j] + 1 else min(abs(prev - rx0[j]), abs(prev - rx1[j]))
                if d < bd:
                    bd, best = d, j
            if bd > link * (r - last):
                best = -1
        fresh = False
        if best < 0:
            bd = 1e9
            for j in range(a, b):
                d = 0.0 if rx0[j] <= g <= rx1[j] else min(abs(g - rx0[j]), abs(g - rx1[j]))
                if d < bd:
                    bd, best = d, j
            if bd > reacq:
                continue
            fresh, prev = True, g
        s, e = rx0[best], rx1[best]
        new = fresh or r - last > 4
        if e - s + 1 >= wide:
            p, q = s + h, e - h
            if abs(prev - p) > abs(prev - q):
                p, q = q, p
            ox[m], oy[m], nb[m] = p, r, new
            ox[m + 1], oy[m + 1] = q, r
            m += 2
            prev = q
        else:
            prev = 0.5 * (s + e)
            ox[m], oy[m], nb[m] = prev, r, new
            m += 1
        taken[r] = rp[best]
        last = r
    return ox[:m], oy[:m], nb[:m], agree, taken


@lru_cache(maxsize=6)
def mosaic(zp, name):
    with zipfile.ZipFile(zp) as z:
        return cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_UNCHANGED)


def curve_runs(zp, wid, rows, meta, cfg):
    """Runs of P >= thr of one curve from its crops (rows = indices into the well's meta): y, x0, x1, P / 255."""
    S, Wc, per = cfg["s_test"], cfg["W"], cfg["mosaic"]
    Mz = cfg["H"] - 2 * S
    top, left = meta[rows, 1] + S, meta[rows, 2]
    r0, r1, xa, xb = int(top.min()), int(top.max()) + Mz, int(left.min()), int(left.max()) + Wc
    out = []
    for b0 in range(r0, r1, BL):
        b1 = min(b0 + BL, r1)
        use = np.flatnonzero((top < b1) & (top + Mz > b0))
        if len(use) == 0:
            continue
        acc = np.zeros((b1 - b0, xb - xa), np.uint16)
        cnt = np.zeros((b1 - b0, xb - xa), np.uint8)
        for u in use:
            i = int(rows[u])
            m = mosaic(zp, f"{wid}/m_{i // per:03d}.png")[(i % per) * Mz: (i % per + 1) * Mz]
            ya, yb = max(int(top[u]), b0), min(int(top[u]) + Mz, b1)
            xo = int(left[u]) - xa
            acc[ya - b0: yb - b0, xo: xo + Wc] += m[ya - int(top[u]): yb - int(top[u])]
            cnt[ya - b0: yb - b0, xo: xo + Wc] += 1
        P = (acc // np.maximum(cnt, 1)).astype(np.uint8)
        B = P >= A.thr
        z = np.zeros((len(B), 1), np.int8)
        d = np.diff(np.concatenate([z, B.astype(np.int8), z], 1), axis=1)
        ys, s = np.nonzero(d == 1)
        _, e = np.nonzero(d == -1)
        if len(ys) == 0:
            continue
        cs = np.concatenate([np.zeros((len(P), 1), np.int64), np.cumsum(P, axis=1, dtype=np.int64)], 1)
        out.append((ys + b0, s + xa, e - 1 + xa, (cs[ys, e] - cs[ys, s]) / (e - s) / 255.0))
    if not out:
        return None
    return tuple(np.concatenate(c) for c in zip(*out))


def retrace_curve(zp, wid, rows, meta, cfg, parts):
    """parts: the original curve in the image frame -> (re-traced parts (int x, y) or None, agree, taken per row,
    first row)."""
    rr = curve_runs(zp, wid, rows, meta, cfg)
    retrace_curve.runs = rr      # the mask's runs (rows, x0, x1, P; image frame), for retrace_edit's pv_m* features
    if rr is None:
        return None, None, None, 0
    ry, rx0, rx1, rp = rr
    y_lo, y_hi = int(ry.min()), int(ry.max())
    gx = np.full(y_hi - y_lo + 1, np.nan)
    for q in parts:
        if len(q) < 2:
            continue
        xx, yy = densify(q)
        k = yy.astype(np.int64) - y_lo
        ok = (k >= 0) & (k < len(gx))
        gx[k[ok]] = xx[ok]
    ptr = np.searchsorted(ry, np.arange(y_lo, y_hi + 2)).astype(np.int64)
    retrace_curve.nruns = np.minimum(np.diff(ptr), 255).astype(np.uint8)   # mask runs per row (retrace_edit --rows)
    ox, oy, nb, agree, taken = trace(ptr, rx0.astype(np.float64), rx1.astype(np.float64), rp.astype(np.float32), gx,
                                     A.wide, A.h, A.link, A.reacq)
    if len(ox) < 2:
        return None, agree, taken, y_lo
    out = []
    for seg in np.split(np.arange(len(ox)), np.flatnonzero(nb[1:]) + 1):
        if len(seg) < 2:
            continue
        x, y = ox[seg], oy[seg] + y_lo
        keep = rdp_mask(x, y, 0.8)
        out.append(np.stack([np.rint(x[keep]), y[keep]], 1).astype(np.int64))
    return (out or None), agree, taken, y_lo


def piece_f(G, parts, zc):
    """F of a curve's piece in a window against every annotated curve of the window (0 under the metric's 0.5)."""
    if not parts or not G:
        return np.zeros(len(G))
    c = M._prepare_sampled([M._Sampled(*M._sample_curve(parts))], zc)
    if c is None:
        return np.zeros(len(G))
    return np.array([M._pair_f(c, g) for g in G])


def to_cell(curves, dx=0.0, dy=0.0):
    """Curves (lists of (n, 2) parts) -> the submission cell, coordinates to 2 decimals (the originals keep theirs),
    a null every MAX_PART_PX of length as link.to_json_curves."""
    out = []
    for parts in curves:
        c = []
        for q in parts:
            if len(q) < 2:
                continue
            if c:
                c.append(None)
            seg = np.hypot(*np.diff(q, axis=0).T)
            run = 0.0
            for i, (x, y) in enumerate(q):
                if i:
                    run += float(seg[i - 1])
                    if run > MAX_PART_PX:
                        c.append(None)
                        run = 0.0
                c.append([round(float(x) + dx, 2), round(float(y) + dy, 2)])
        if c:
            out.append(c)
    return json.dumps(out, separators=(",", ":"))


def work(task):
    wid, cell, x0, y0, gt_cell, zone_cell = task
    curves = R.parse(cell)
    zp = IDX.get(wid)
    if zp is None or not curves:
        return wid, cell, cell, []
    with zipfile.ZipFile(zp) as z:
        meta = np.load(io.BytesIO(z.read(f"{wid}/meta.npy")))
    cfg = A.cfg
    off = np.array([x0, y0], float)
    order = np.argsort(meta[:, 0], kind="stable")
    cuts = np.searchsorted(meta[order, 0], np.arange(len(curves) + 1))
    new, rows_out = [], []
    gt = zone = None
    if gt_cell is not None:
        gt = [p for p in R.parse(gt_cell) if p]
        zone = np.asarray(json.loads(zone_cell), float).reshape(-1, 4)
        zone = np.stack([np.minimum(zone[:, 0], zone[:, 2]), np.minimum(zone[:, 1], zone[:, 3]),
                         np.maximum(zone[:, 0], zone[:, 2]), np.maximum(zone[:, 1], zone[:, 3])], 1)
        G_parts = M._Parts(gt)
    orc = []
    for ci, parts in enumerate(curves):
        rows = order[cuts[ci]: cuts[ci + 1]]
        loc = [q - off for q in parts]
        rt = agree = taken = None
        y_lo = 0
        if len(rows) and loc:
            rt, agree, taken, y_lo = retrace_curve(zp, wid, rows, meta, cfg, loc)
        if rt is None:
            new.append(parts)
            orc.append(parts)
            continue
        rt = [q + off for q in rt]
        new.append(rt)
        po, _ = R.dense(parts)
        pr, _ = R.dense(rt)
        wo, wr = np.floor(po[:, 1] / W).astype(np.int64), np.floor(pr[:, 1] / W).astype(np.int64)
        drop_o, drop_r = set(), set()
        for w_ in np.union1d(np.unique(wo), np.unique(wr)):
            a, b = po[wo == w_], pr[wr == w_]
            ya = int(w_) * W
            k0, k1 = int(ya - y0) - y_lo, int(ya - y0) - y_lo + W
            ag = agree[max(k0, 0): max(k1, 0)]
            tk = taken[max(k0, 0): max(k1, 0)]
            f = dict(id=wid, curve=ci, ya=ya, n_o=len(a), n_r=len(b),
                     agree=float((ag >= 0.5).mean()) if len(ag) else np.nan,
                     agree_p=float(ag.mean()) if len(ag) else np.nan,
                     taken_p=float(tk[tk > 0].mean()) if (tk > 0).any() else np.nan,
                     rows_r=int((tk > 0).sum()))
            if len(a) and len(b):
                f["d_or"] = float((cKDTree(b).query(a, distance_upper_bound=4.0)[0] > 4).mean())
                f["d_ro"] = float((cKDTree(a).query(b, distance_upper_bound=4.0)[0] > 4).mean())
            if gt is not None:
                zc = zone.copy()
                zc[:, 1], zc[:, 3] = np.maximum(zc[:, 1], ya), np.minimum(zc[:, 3], ya + W)
                zc = zc[zc[:, 3] > zc[:, 1]]
                G = G_parts.window(zc) if len(zc) else []
                Fo, Fr = piece_f(G, parts, zc), piece_f(G, rt, zc)
                g = int(np.argmax(Fo)) if len(G) else -1
                # f_o: the original piece's best F; f_r: the re-traced piece against the SAME annotated curve (the
                # label oracle takes it only when that is higher: the matching can then only gain); f_r_any: its
                # best F against any annotated curve
                f["n_gt"], f["f_o"] = len(G), float(Fo[g]) if len(G) else np.nan
                f["f_r"], f["f_r_any"] = (float(Fr[g]), float(Fr.max())) if len(G) else (np.nan, np.nan)
                take_r = len(G) > 0 and Fo[g] > 0 and Fr[g] > Fo[g]
                (drop_o if take_r else drop_r).add(ya)
            rows_out.append(f)
        if gt is not None:
            orc.append(R.cut(parts, drop_o) + R.cut(rt, drop_r))

    return wid, to_cell(new), (to_cell(orc) if gt is not None else None), rows_out


def report(sol, mode, subs):
    res = {}
    for n, s in subs.items():
        per = pd.Series(M.score_per_well(sol[sol.id.isin(s.id)], s, "id")).dropna()
        g = per.groupby(mode.reindex(per.index).values).mean()
        tm = (g * MIX.reindex(g.index)).sum() / MIX.reindex(g.index).sum()
        res[n] = (per, tm)
        line = f"{n}: {len(per)} wells  b12 {per.mean():.6f}  test-mix {tm:.6f}  " + "  ".join(
            f"{k} {v:.4f}" for k, v in g.items())
        first = next(iter(res))
        if n != first:
            d = per - res[first][0].reindex(per.index)
            line += (f"\n  vs {first}: {d.mean():+.6f} / {tm - res[first][1]:+.6f}  better {(d > 1e-4).sum()} "
                     f"worse {(d < -1e-4).sum()}; without the 3 largest changes "
                     f"{d.drop(d.abs().nlargest(3).index).mean():+.6f}")
        print(line, flush=True)
    return res


def main():
    global A
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("name")
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="b12")
    p.add_argument("--thr", type=int, default=128)
    p.add_argument("--wide", type=float, default=12)
    p.add_argument("--h", type=float, default=3)
    p.add_argument("--link", type=float, default=8)
    p.add_argument("--reacq", type=float, default=6)
    p.add_argument("--jobs", type=int, default=32)
    p.add_argument("--limit", type=int, default=0)
    A = p.parse_args()
    A.cfg = json.load(open(os.path.join(A.run, "cfg.json")))
    for zp in sorted(glob.glob(os.path.join(A.run, f"rt_{A.tag}_*.zip"))):
        with zipfile.ZipFile(zp) as z:
            for n in z.namelist():
                if n.endswith("/meta.npy"):
                    IDX[n.split("/")[0]] = zp
    test = A.tag == "test"
    root = "subs" if test else "eval"
    sub = pd.read_csv(f"{DATA}/{root}/{A.name}/submission.csv.zip", dtype={"id": str})
    if test:
        tasks = [(i, c, 0, 0, None, None) for i, c in zip(sub.id, sub.curves)]
    else:
        cr = pd.read_csv(f"{DATA}/kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")
        sol = pd.read_csv(f"{DATA}/train_curves_{A.tag}.csv", dtype={"id": str})
        sol["Usage"] = "Public"
        g = sol.set_index("id")
        tasks = [(i, c, int(cr.x0[i]), int(cr.y0[i]), g.curves[i], g.zone[i]) for i, c in zip(sub.id, sub.curves)]
    if A.limit:
        tasks = [t for t in tasks if t[0] in IDX][: A.limit]
    print(f"{len(IDX)} wells in {A.run} ({A.tag}); {len(tasks)} wells of {root}/{A.name}", flush=True)
    with Pool(A.jobs) as pool:
        res = pool.map(work, tasks, chunksize=1)
    os.makedirs(f"{DATA}/{root}/{A.out}", exist_ok=True)
    new = pd.DataFrame({"id": [r[0] for r in res], "curves": [r[1] for r in res]})
    new.to_csv(f"{DATA}/{root}/{A.out}/submission.csv.zip", index=False,
               compression=dict(method="zip", archive_name="submission.csv"))
    pieces = pd.DataFrame([f for r in res for f in r[3]])
    pieces.to_parquet(f"{DATA}/{root}/{A.out}/pieces.parquet")
    print(f"{len(pieces)} (curve, window) pieces re-traced; changed (> 2 % of points beyond 4 px either way): "
          f"{((pieces.d_or > 0.02) | (pieces.d_ro > 0.02)).mean():.3f}", flush=True)
    if test:
        return
    orc = pd.DataFrame({"id": [r[0] for r in res], "curves": [r[2] for r in res]})
    os.makedirs(f"{DATA}/eval/{A.out}-orc", exist_ok=True)
    orc.to_csv(f"{DATA}/eval/{A.out}-orc/submission.csv.zip", index=False,
               compression=dict(method="zip", archive_name="submission.csv"))
    mode = cr["mode"]
    keep = sub[sub.id.isin(new.id)]
    report(sol, mode, {A.name: keep, A.out: new, A.out + "-orc": orc})
    d = pieces.dropna(subset=["f_o", "f_r"])
    d = d[d.n_gt > 0]
    df = d.f_r - d.f_o
    print(f"pieces with annotations in the window: {len(d)}; re-traced better {(df > 0.005).mean():.3f}, worse "
          f"{(df < -0.005).mean():.3f}; mean F {d.f_o.mean():.4f} -> {d.f_r.mean():.4f}; among changed pieces "
          f"({((d.d_or > 0.02) | (d.d_ro > 0.02)).mean():.3f}): "
          f"{d.f_o[(d.d_or > 0.02) | (d.d_ro > 0.02)].mean():.4f} -> {d.f_r[(d.d_or > 0.02) | (d.d_ro > 0.02)].mean():.4f}")


if __name__ == "__main__":
    main()
