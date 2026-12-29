"""Multiplicity: several annotated curves that follow ONE line (bundles, curves plotted on top of each other). VM.

The metric pairs predicted and annotated curves one to one inside every 1,600-row window, so k annotated curves on the
same line need k predicted curves there: one tracing pairs with one of them and the other k - 1 are missed. Our stack
supplies such curves only by accident (tracings of the same line by different pool sources that the duplicate model
lets through). This stage predicts, per window piece of a finished file, how many more annotated curves follow it and
adds that many copies of the piece (each copy = one more curve on that line; the host's AGENTS.md calls the loss
"merging: one predicted curve covering several annotated ones").

  python experiments/multiplicity.py oracle NAME                 b12 eval NAME: how often annotated curves coincide,
                                                                 how often we pair them, label oracle of copies
  python experiments/multiplicity.py extract NAME --out TAG      b12: features + labels per window piece
  python experiments/multiplicity.py extract SUB --out TAG --tag test      a test file (subs/SUB): features only
  python experiments/multiplicity.py fit NAME TAG [--thr ..]     OOF model on b12, copies added, official score
  python experiments/multiplicity.py apply NAME TAG SUB TAGT --out NEW --thr T    fit on b12, add copies to a test file

Copies live in curves of their own, clipped to the open row range of their window (ya, ya + 1600): a copy never has a
sample on a border row, so it exists in exactly one window. Wells over 300 curves are slot-packed (slotpack.py).
"""
import argparse
import json
import os
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = os.environ.get("ROGII_DATA", "/data/rogii")
MAIN = os.environ.get("ROGII_MAIN", "/data/rogii")
sys.path.insert(0, DATA)
import metric as M  # noqa: E402

W = M.WINDOW
TAU = M.TAU
MIX = pd.Series({"RGB": .569, "1": .192, "P": .184, "RGBA": .051})
JOB = {}
MAXPAIRS = 6_000_000


def parse(cell):
    out = []
    for c in json.loads(cell) if isinstance(cell, str) else []:
        parts, cur = [], []
        for p in c + [None]:
            if p is None:
                if len(cur) > 1:
                    parts.append(np.asarray(cur, float))
                cur = []
            else:
                cur.append(p)
        if parts:
            out.append(parts)
    return out


def wcurves(parts, zc):
    """(curve index, prepared curve) of every curve the metric keeps in the window zc."""
    if not parts.curves:
        return []
    cand = np.flatnonzero((parts.ymax >= zc[:, 1].min()) & (parts.ymin <= zc[:, 3].max()))
    out = []
    for i in cand:
        c = M._prepare_sampled([parts.curves[i]], zc)
        if c is not None:
            out.append((int(i), c))
    return out


def shares(A, B):
    """pa[i, j] = share of A[i]'s points within TAU of curve B[j]; pb[i, j] = share of B[j]'s points within TAU of
    A[i] (precision and recall of A[i] against B[j], counted as the metric counts them)."""
    na, nb = len(A), len(B)
    pa, pb = np.zeros((na, nb)), np.zeros((na, nb))
    if not na or not nb:
        return pa, pb
    al = np.array([len(c.pts) for c in A])
    bl = np.array([len(c.pts) for c in B])
    reach = TAU + 1e-9
    ta = cKDTree(np.concatenate([c.pts for c in A]), balanced_tree=False, compact_nodes=False)
    tb = cKDTree(np.concatenate([c.pts for c in B]), balanced_tree=False, compact_nodes=False)
    if ta.count_neighbors(tb, reach) <= MAXPAIRS:
        a_of = np.repeat(np.arange(na), al)
        b_of = np.repeat(np.arange(nb), bl)
        m = ta.sparse_distance_matrix(tb, reach, output_type="ndarray")
        i, j = m["i"].astype(np.int64), m["j"].astype(np.int64)
        u = np.unique(i * nb + b_of[j])
        pa = np.bincount(a_of[u // nb] * nb + u % nb, minlength=na * nb).reshape(na, nb) / al[:, None]
        u = np.unique(j * na + a_of[i])
        pb = (np.bincount(b_of[u // na] * na + u % na, minlength=na * nb).reshape(nb, na) / bl[:, None]).T
        return pa, pb
    ab = np.array([c.bbox for c in A])
    bb = np.array([c.bbox for c in B])
    near = ((ab[:, None, 0] <= bb[None, :, 2] + TAU) & (ab[:, None, 2] >= bb[None, :, 0] - TAU)
            & (ab[:, None, 1] <= bb[None, :, 3] + TAU) & (ab[:, None, 3] >= bb[None, :, 1] - TAU))
    for i, j in zip(*np.nonzero(near)):
        d, _ = B[j].tree.query(A[i].pts, distance_upper_bound=reach)
        pa[i, j] = np.isfinite(d).mean()
        if pa[i, j] > 0:
            d, _ = A[i].tree.query(B[j].pts, distance_upper_bound=reach)
            pb[i, j] = np.isfinite(d).mean()
    return pa, pb


def fscore(pa, pb):
    tot = pa + pb
    return np.where(tot > 0, 2 * pa * pb / np.where(tot > 0, tot, 1.0), 0.0)


def assign(F, n_g, n_p):
    """The metric's _assign with the pairs: (score, pairs, missed, spurious, rows, cols)."""
    if n_p == 0:
        return 0.0, 0, n_g, 0, np.zeros(0, int), np.zeros(0, int)
    r, c = linear_sum_assignment(-F)
    ok = F[r, c] >= M.PAIR_F_MIN
    pairs = int(ok.sum())
    return (float(F[r, c][ok].sum() / (pairs + 0.5 * (n_g - pairs) + 0.5 * (n_p - pairs))), pairs, n_g - pairs,
            n_p - pairs, r[ok], c[ok])


def zone_windows(zone):
    for ya in np.arange(np.floor(zone[:, 1].min() / W) * W, zone[:, 3].max(), W):
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], ya)
        zc[:, 3] = np.minimum(zc[:, 3], ya + W)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc):
            yield int(ya), zc


def targets(F):
    """t[p] = annotated curves of the window that stay unpaired and whose best partner (F >= 0.5) is piece p: the
    copies of p a label oracle adds. Also the pairing itself."""
    n_p, n_g = F.shape
    s0, pairs, missed, spur, rr, cc = assign(F, n_g, n_p)
    t = np.zeros(n_p, int)
    if n_p:
        free = np.setdiff1d(np.arange(n_g), cc)
        for g in free:
            p = int(np.argmax(F[:, g]))
            if F[p, g] >= M.PAIR_F_MIN:
                t[p] += 1
    return s0, pairs, missed, spur, rr, cc, t


# ----------------------------------------------------------------------------------------------------------- oracle
def well_oracle(i):
    wid, gt, pred, zone = JOB["rows"][i]
    zone = np.asarray(json.loads(zone), float).reshape(-1, 4)
    G_all, P_all = M._Parts(parse(gt)), M._Parts(parse(pred))
    wins, gts = [], []
    for ya, zc in zone_windows(zone):
        Gw = wcurves(G_all, zc)
        G = [c for _, c in Gw]
        if not G:
            continue
        Pw = wcurves(P_all, zc)
        P = [c for _, c in Pw]
        n_g, n_p = len(G), len(P)
        pa, pb = shares(P, G)
        F = fscore(pa, pb)
        F[F < M.PAIR_F_MIN] = 0.0
        s0, pairs, missed, spur, rr, cc, t = targets(F)
        s1 = assign(np.repeat(F, 1 + t, axis=0), n_g, n_p + int(t.sum()))
        ga, gb = shares(G, G)
        FG = fscore(ga, gb)
        _, lab = connected_components(coo_matrix(FG >= 0.5), directed=False)
        k = np.bincount(lab)[lab]
        m0 = np.zeros(n_g, bool)
        m0[cc] = True
        m1 = np.zeros(n_g, bool)
        m1[s1[5]] = True
        best = F.max(axis=0) if n_p else np.zeros(n_g)
        if n_p:                                   # the piece that covers each annotated piece best (recall), unthresholded
            ib = pb.argmax(axis=0)
            rb, prb = pb[ib, np.arange(n_g)], pa[ib, np.arange(n_g)]
            pl = np.array([len(c.pts) for c in P])[ib]
            pp = np.zeros(n_p, bool)
            pp[rr] = True
            ibp = pp[ib]
        else:
            rb = prb = pl = np.zeros(n_g)
            ibp = np.zeros(n_g, bool)
        wins.append(dict(id=wid, ya=ya, n_g=n_g, n_p=n_p, s0=s0, s1=s1[0], pairs=pairs, missed=missed, spur=spur,
                         copies=int(t.sum()), kmax=int(k.max()), pairs1=s1[1]))
        for g in range(n_g):
            gy = G[g].pts[:, 1]
            gts.append(dict(id=wid, ya=ya, gi=Gw[g][0], k=int(k[g]), m0=bool(m0[g]), m1=bool(m1[g]), best=float(best[g]),
                            n=len(G[g].pts), rb=float(rb[g]), prb=float(prb[g]), pl=int(pl[g]), ibp=bool(ibp[g]),
                            gy0=float(gy.min() - ya), gy1=float(gy.max() - ya), zy0=float(zc[:, 1].min() - ya),
                            zy1=float(zc[:, 3].max() - ya)))
    return wins, gts


def modes_of(ids):
    for f in (f"{DATA}/kaggle_ds/train-zone/crops.csv", f"{MAIN}/kaggle_ds/train-zone/crops.csv"):
        if os.path.exists(f):
            m = pd.read_csv(f, dtype={"id": str}).drop_duplicates("id").set_index("id")["mode"]
            return m.reindex(ids).values
    return np.array(["RGB"] * len(ids))


def mixed(per, mode):
    g = per.groupby(mode).mean()
    mix = MIX.reindex(g.index)
    return float((g * mix).sum() / mix.sum())


def cmd_oracle(a):
    sol = pd.read_csv(f"{DATA}/train_curves_b12.csv", dtype={"id": str})
    sub = pd.read_csv(f"{DATA}/eval/{a.name}/submission.csv.zip", dtype={"id": str}).set_index("id").curves
    JOB["rows"] = [(w, g, sub.get(w, "[]"), z) for w, g, z in zip(sol.id, sol.curves, sol.zone)]
    with Pool(a.jobs) as pool:
        res = pool.map(well_oracle, range(len(JOB["rows"])), chunksize=1)
    w = pd.DataFrame([x for r in res for x in r[0]])
    g = pd.DataFrame([x for r in res for x in r[1]])
    os.makedirs(f"{DATA}/eval/{a.name}", exist_ok=True)
    w.to_parquet(f"{DATA}/eval/{a.name}/mult_windows.parquet")
    g.to_parquet(f"{DATA}/eval/{a.name}/mult_gt.parquet")
    per = w.groupby("id")[["s0", "s1"]].mean()
    mode = pd.Series(modes_of(per.index), index=per.index)
    print(f"== {a.name}: {len(per)} wells, {len(w)} windows, {len(g)} annotated window pieces")
    print(f"actual {per.s0.mean():.6f} / {mixed(per.s0, mode):.6f}   with oracle copies {per.s1.mean():.6f} / "
          f"{mixed(per.s1, mode):.6f}   gain {per.s1.mean() - per.s0.mean():+.6f} / "
          f"{mixed(per.s1, mode) - mixed(per.s0, mode):+.6f}   copies {int(w.copies.sum())} in "
          f"{(w.copies > 0).sum()} windows of {(w.groupby('id').copies.sum() > 0).sum()} wells")
    d = per.s1 - per.s0
    print("wells gaining > 0.01:", int((d > 0.01).sum()), " > 0.05:", int((d > 0.05).sum()), " top:",
          d.sort_values(ascending=False).head(8).round(3).to_dict())
    print("by mode:\n", pd.concat([per.groupby(mode).size().rename("wells"), per.groupby(mode).mean().round(4)],
                                  axis=1).to_string())
    g["kb"] = np.minimum(g.k, 5)
    t = g.groupby("kb").agg(pieces=("k", "size"), matched=("m0", "mean"), with_copies=("m1", "mean"),
                            has_f50=("best", lambda x: (x >= 0.5).mean()))
    t["share"] = t.pieces / t.pieces.sum()
    print("annotated window pieces by curves sharing their line (5 = 5+):\n", t.round(3).to_string())
    print(f"all: matched {g.m0.mean():.4f}, with copies {g.m1.mean():.4f}")


# ---------------------------------------------------------------------------------------------------------- extract
def piece_feats(c, ya):
    p = c.pts
    x, y = p[:, 0], p[:, 1]
    dx, dy = np.abs(np.diff(x)), np.abs(np.diff(y))
    it, ib = int(np.argmin(y)), int(np.argmax(y))
    return dict(n=len(p), y0=float(y.min() - ya), y1=float(y.max() - ya), xm=float(x.mean()), xs=float(x.std()),
                x0=float(x.min()), x1=float(x.max()), hsh=float(dx.sum() / max(dx.sum() + dy.sum(), 1e-9)),
                xt=float(x[it]), xb=float(x[ib]))


def well_extract(i):
    wid, pred, gt, zone = JOB["rows"][i]
    P_all = M._Parts(parse(pred))
    if not P_all.curves:
        return []
    labelled = isinstance(gt, str)
    wz = {}
    if labelled:
        zone = np.asarray(json.loads(zone), float).reshape(-1, 4)
        G_all = M._Parts(parse(gt))
        wz = dict(zone_windows(zone))
        yas = sorted(set(wz) | {y - W for y in wz} | {y + W for y in wz})
    else:
        yas = list(range(int(np.floor(P_all.ymin.min() / W)) * W, int(P_all.ymax.max()) + 1, W))
    raw = {}
    for ya in yas:
        r = wcurves(P_all, np.array([[-1e7, ya, 1e7, ya + W]], float))
        if r:
            raw[ya] = r
    feats = {}
    for ya, r in raw.items():
        fs = [piece_feats(c, ya) for _, c in r]
        C = [c for _, c in r]
        pa, pb = shares(C, C)
        np.fill_diagonal(pa, 0)
        np.fill_diagonal(pb, 0)
        F = fscore(pa, pb)
        _, lab = connected_components(coo_matrix(F >= 0.5), directed=False)
        gs = np.bincount(lab)[lab]
        ns = np.array([f["n"] for f in fs])
        rank = np.zeros(len(fs), int)
        for l in np.unique(lab):
            idx = np.flatnonzero(lab == l)
            rank[idx[np.argsort(-ns[idx], kind="stable")]] = np.arange(len(idx))
        srt = -np.sort(-pa, axis=1) if len(fs) > 1 else np.zeros((len(fs), 2))
        if srt.shape[1] < 2:
            srt = np.pad(srt, ((0, 0), (0, 2 - srt.shape[1])))
        for k, f in enumerate(fs):
            f.update(slot=r[k][0], nf50=int((F[k] >= 0.5).sum()), nf80=int((F[k] >= 0.8).sum()),
                     na50=int((pa[k] >= 0.5).sum()), na80=int((pa[k] >= 0.8).sum()), na95=int((pa[k] >= 0.95).sum()),
                     nb80=int((pb[k] >= 0.8).sum()), sa=float(pa[k].sum()), sb=float(pb[k].sum()),
                     fmax=float(F[k].max()) if len(fs) > 1 else 0.0, a1=float(srt[k, 0]), a2=float(srt[k, 1]),
                     gs=int(gs[k]), grank=int(rank[k]), wn=len(fs), wg=int(lab.max() + 1), wgmax=int(gs.max()))
        feats[ya] = fs
    # lanes and continuity: the same line in the neighbouring windows and over the whole well
    xm = {ya: np.array([f["xm"] for f in fs]) for ya, fs in feats.items()}
    out = []
    for ya, fs in feats.items():
        top = np.array([(f["xt"], f["y0"]) for f in fs])
        bot = np.array([(f["xb"], f["y1"]) for f in fs])
        up, dn = feats.get(ya - W), feats.get(ya + W)
        ub = np.array([(f["xb"], f["y1"], f["nf50"], f["gs"]) for f in up]) if up else np.zeros((0, 4))
        dt = np.array([(f["xt"], f["y0"], f["nf50"], f["gs"]) for f in dn]) if dn else np.zeros((0, 4))
        ub = ub[ub[:, 1] >= W - 4] if len(ub) else ub
        dt = dt[dt[:, 1] <= 4] if len(dt) else dt
        for k, f in enumerate(fs):
            f["id"], f["ya"] = wid, ya
            rt, rb = f["y0"] <= 4, f["y1"] >= W - 4
            f["rt"], f["rb"] = int(rt), int(rb)
            for r6 in (6, 20):
                cu = ub[np.abs(ub[:, 0] - f["xt"]) <= r6] if rt and len(ub) else ub[:0]
                cd = dt[np.abs(dt[:, 0] - f["xb"]) <= r6] if rb and len(dt) else dt[:0]
                st = int(((np.abs(top[:, 0] - f["xt"]) <= r6) & (top[:, 1] <= 4)).sum()) if rt else 0
                sb = int(((np.abs(bot[:, 0] - f["xb"]) <= r6) & (bot[:, 1] >= W - 4)).sum()) if rb else 0
                f[f"cu{r6}"], f[f"cd{r6}"], f[f"st{r6}"], f[f"sb{r6}"] = len(cu), len(cd), st, sb
                f[f"du{r6}"], f[f"dd{r6}"] = len(cu) - st, len(cd) - sb
                if r6 == 6:
                    f["ugs"] = float(cu[:, 3].max()) if len(cu) else -1.0
                    f["dgs"] = float(cd[:, 3].max()) if len(cd) else -1.0
            lo, hi = f["x0"] - 10, f["x1"] + 10
            lane = {y: int(((v >= lo) & (v <= hi)).sum()) for y, v in xm.items()}
            vals = np.array([v for v in lane.values() if v > 0])
            f["ln"], f["lnu"], f["lnd"] = lane[ya], lane.get(ya - W, -1), lane.get(ya + W, -1)
            f["lmed"], f["lmax"], f["lq75"] = float(np.median(vals)), int(vals.max()), float(np.quantile(vals, .75))
            f["lwin"] = len(vals)
        if labelled:
            zc = wz.get(ya)
            for f in fs:
                f.update(inz=0, t=0, ng50=0, paired=0, fpair=0.0, gbest=0.0, wscore=np.nan, wden=np.nan, wng=0, gi=-1)
            if zc is not None:
                Gw = wcurves(G_all, zc)
                G = [c for _, c in Gw]
                Pz = wcurves(P_all, zc)
                if G:
                    pa, pb = shares([c for _, c in Pz], G)
                    F = fscore(pa, pb)
                    F[F < M.PAIR_F_MIN] = 0.0
                    s0, pairs, missed, spur, rr, cc, t = targets(F)
                    pos = {s: j for j, (s, _) in enumerate(Pz)}
                    fp = np.zeros(len(Pz))
                    fp[rr] = F[rr, cc]
                    gix = np.full(len(Pz), -1)
                    gix[rr] = [Gw[c][0] for c in cc]
                    for f in fs:
                        j = pos.get(f["slot"])
                        f["wscore"], f["wden"], f["wng"] = s0, pairs + 0.5 * missed + 0.5 * spur, len(G)
                        if j is not None:
                            f.update(inz=1, t=int(t[j]), ng50=int((F[j] >= 0.5).sum()), paired=int(fp[j] > 0),
                                     fpair=float(fp[j]), gbest=float(F[j].max()), gi=int(gix[j]))
        out.extend(fs)
    if labelled:
        nw = len(wz)
        for f in out:
            f["nwin"] = nw
    return out


def read_sub(name, tag):
    d = "subs" if tag == "test" else "eval"
    for root in (DATA, MAIN):
        f = f"{root}/{d}/{name}/submission.csv.zip"
        if os.path.exists(f):
            return pd.read_csv(f, dtype={"id": str})
    raise FileNotFoundError(name)


def cmd_extract(a):
    sub = read_sub(a.name, a.tag)
    if a.tag == "test":
        JOB["rows"] = [(w, c, None, None) for w, c in zip(sub.id, sub.curves)]
    else:
        sol = pd.read_csv(f"{DATA}/train_curves_b12.csv", dtype={"id": str}).set_index("id")
        JOB["rows"] = [(w, c, sol.curves[w], sol.zone[w]) for w, c in zip(sub.id, sub.curves) if w in sol.index]
    order = np.argsort([-len(r[1]) if isinstance(r[1], str) else 0 for r in JOB["rows"]])
    with Pool(a.jobs) as pool:
        res = pool.map(well_extract, [int(i) for i in order], chunksize=1)
    df = pd.DataFrame([x for r in res for x in r])
    d = f"{DATA}/{'subs' if a.tag == 'test' else 'eval'}/{a.out}"
    os.makedirs(d, exist_ok=True)
    df.to_parquet(f"{d}/mult.parquet")
    print(f"== {a.name} ({a.tag}): {len(df)} window pieces of {df.id.nunique()} wells -> {d}/mult.parquet")
    if a.tag != "test":
        z = df[df.inz == 1]
        print(f"in zone {len(z)}; paired {z.paired.mean():.4f}; copies wanted: pieces {(z.t > 0).sum()} "
              f"({(z.t > 0).mean():.4f}), copies {int(z.t.sum())}; t distribution "
              f"{z.t.clip(upper=8).value_counts().sort_index().to_dict()}")
        print("t > 0 share by group size (pieces of ours on the line):",
              z.groupby(z.gs.clip(upper=8)).t.agg(["size", lambda v: (v > 0).mean(), "mean"]).round(3).to_dict("index"))


# -------------------------------------------------------------------------------------------------------- copies
def clip_part(a, lo, hi):
    """The polyline a (n, 2) inside lo <= y <= hi, as a list of polylines (cut where it crosses the limits)."""
    y = a[:, 1]
    ins = (y >= lo) & (y <= hi)
    if ins.all():
        return [a]
    if not ins.any():
        return []
    e = np.flatnonzero(np.diff(np.concatenate([[0], ins.astype(np.int8), [0]])))
    out = []
    for s, t in zip(e[::2], e[1::2]):
        seg = [a[s:t]]
        if s > 0:
            q, r = a[s - 1], a[s]
            b = lo if q[1] < lo else hi
            if r[1] != q[1]:
                seg.insert(0, np.array([[q[0] + (r[0] - q[0]) * (b - q[1]) / (r[1] - q[1]), b]]))
        if t < len(a):
            q, r = a[t - 1], a[t]
            b = lo if r[1] < lo else hi
            if r[1] != q[1]:
                seg.append(np.array([[q[0] + (r[0] - q[0]) * (b - q[1]) / (r[1] - q[1]), b]]))
        s2 = np.concatenate(seg)
        if len(s2) >= 2:
            out.append(s2)
    return out


def add_copies(cell, adds, cap=M.MAX_CURVES):
    """cell: a curves cell; adds: list of (slot, ya, copies, score). Returns (new cell, copies written, dropped)."""
    import slotpack
    curves = parse(cell)                      # the extract numbers slots in this order
    by_win = {}
    for slot, ya, n, sc in adds:
        parts = [q for a in curves[slot] for q in clip_part(a, ya + 1, ya + W - 1)]
        parts = [np.rint(q) for q in parts]
        parts = [q[np.concatenate([[True], np.any(np.diff(q, axis=0) != 0, axis=1)])] for q in parts]
        parts = [q for q in parts if len(q) >= 2]
        if not parts:
            continue
        for k in range(int(n)):
            by_win.setdefault(ya, []).append((sc - 1e-6 * k, parts))
    if not by_win:
        return cell, 0, 0
    total = sum(len(v) for v in by_win.values())

    def slots(limit):
        ex = [[] for _ in range(min(limit, max(len(v) for v in by_win.values())))]
        n = 0
        for ya in sorted(by_win):
            for k, (sc, parts) in enumerate(sorted(by_win[ya], key=lambda v: -v[0])[:limit]):
                ex[k].extend(parts)
                n += 1
        return [e for e in ex if e], n

    extra, written = slots(10 ** 6)
    out = curves + extra
    if len(out) > cap:                        # curves that never share a window can share a slot
        packed, _, n = slotpack.pack(out, None, 0)
        if n <= cap:
            out = packed
        else:                                 # still too many: the original curves stay, the weakest copies go
            base, _, n0 = slotpack.pack(curves, None, 0)
            if n0 >= cap:
                return cell, 0, total
            extra, written = slots(cap - n0)
            out = base + extra
    return slotpack.to_cell(out), written, total - written


def _add_job(item):
    wid, cell, adds = item
    if not adds:
        return wid, cell, 0, 0
    c, n, d = add_copies(cell, adds)
    return wid, c, n, d


def with_copies(sub, adds, jobs=48):
    """sub: DataFrame id, curves; adds: DataFrame id, slot, ya, c, score -> (DataFrame, written, dropped)."""
    g = {k: list(zip(v.slot.astype(int), v.ya.astype(int), v.c.astype(int), v.score.astype(float)))
         for k, v in adds[adds.c > 0].groupby("id")}
    with Pool(jobs) as pool:
        res = pool.map(_add_job, [(w, c, g.get(w)) for w, c in zip(sub.id, sub.curves)], chunksize=4)
    out = pd.DataFrame({"id": [r[0] for r in res], "curves": [r[1] for r in res]})
    return out, sum(r[2] for r in res), sum(r[3] for r in res)


def write_sub(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission.csv", df.to_csv(index=False))


# ------------------------------------------------------------------------------------------------------------ fit
BASE = ["n", "y0", "y1", "xm", "xs", "x0", "x1", "hsh", "nf50", "nf80", "na50", "na80", "na95", "nb80", "sa", "sb",
        "fmax", "a1", "a2", "gs", "grank", "wn", "wg", "wgmax", "rt", "rb", "cu6", "cd6", "st6", "sb6", "du6", "dd6",
        "cu20", "cd20", "st20", "sb20", "du20", "dd20", "ugs", "dgs", "ln", "lnu", "lnd", "lmed", "lmax", "lq75",
        "lwin"]


def frame(df):
    X = df.copy()
    X["xw"] = X.x1 - X.x0
    X["lrel"] = X.ln - X.lmed
    X["lrel2"] = X.ln - X.lq75
    X["gdu"] = X.ugs - X.gs
    X["gdd"] = X.dgs - X.gs
    extra = [c for c in X.columns if c.startswith(("m_", "k_", "q_"))]
    return X[BASE + ["xw", "lrel", "lrel2", "gdu", "gdd"] + extra]


def gbm(kind, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    kw = dict(max_iter=int(os.environ.get("MULT_ITER", 400)), learning_rate=0.05, max_leaf_nodes=63,
              min_samples_leaf=40, l2_regularization=1.0, random_state=seed)
    if kind == "clf":
        return HistGradientBoostingClassifier(**kw)
    return HistGradientBoostingRegressor(loss="poisson", **kw)


def folds_of(ids, k=5, seed=0):
    u = np.array(sorted(set(ids)))
    rng = np.random.default_rng(seed)
    f = dict(zip(rng.permutation(u), np.arange(len(u)) % k))
    return np.array([f[i] for i in ids])


def fit_predict(tr, te, seed=0):
    """Models on tr (in-zone rows), predictions for te: p1 = P(t >= 1), ex = E[t | t >= 1]."""
    Xt, Xe = frame(tr), frame(te)
    w = (1.0 / tr.nwin.clip(lower=1) / tr.wden.clip(lower=0.5)).values
    w = w / w.mean()
    c = gbm("clf", seed).fit(Xt, (tr.t > 0).astype(int), sample_weight=w)
    p1 = c.predict_proba(Xe)[:, 1]
    pos = tr.t.values > 0
    if pos.sum() > 200 and (tr.t.values[pos] > 1).any():
        r = gbm("reg", seed).fit(Xt[pos], tr.t.values[pos], sample_weight=w[pos])
        ex = r.predict(Xe)
    else:
        ex = np.ones(len(te))
    return p1, ex


def decide(df, thr, cmax):
    """Copies per piece: at P(t >= 1) >= thr, round(E[t | t >= 1]) of them (at least one, at most cmax)."""
    c = np.where(df.p1 >= thr, np.clip(np.rint(df.ex), 1, cmax), 0).astype(int)
    return pd.DataFrame({"id": df.id.values, "slot": df.slot.values, "ya": df.ya.values, "c": c, "score": df.p1.values})


def score_b12(sub, wells=None):
    sol = pd.read_csv(f"{DATA}/train_curves_b12.csv", dtype={"id": str})
    if wells is not None:
        sol = sol[sol.id.isin(wells)]
    sol["Usage"] = "Public"
    return pd.Series(M.score_per_well(sol, sub[sub.id.isin(set(sol.id))], "id")).dropna()


def report(tag, per, base, mode):
    d = per - base.reindex(per.index)
    print(f"{tag}: b12 {per.mean():.6f} / {mixed(per, mode.reindex(per.index).values):.6f}   vs base "
          f"{d.mean():+.6f} / {mixed(per, mode.reindex(per.index).values) - mixed(base.reindex(per.index), mode.reindex(per.index).values):+.6f}"
          f"   better {(d > 1e-9).sum()} worse {(d < -1e-9).sum()}", flush=True)


def cmd_fit(a):
    df = pd.read_parquet(f"{DATA}/eval/{a.tag}/mult.parquet")
    sub = read_sub(a.name, "b12")
    z = df[df.inz == 1].reset_index(drop=True)
    fold = folds_of(z.id.values, 5, a.seed)
    z["p1"], z["ex"] = 0.0, 1.0
    for k in range(5):
        tr, te = z[fold != k], z[fold == k]
        p1, ex = fit_predict(tr, te, a.seed)
        z.loc[fold == k, "p1"] = p1
        z.loc[fold == k, "ex"] = ex
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = (z.t > 0).astype(int)
    print(f"== {a.tag}: {len(z)} in-zone pieces, t > 0 in {y.mean():.4f}; OOF AUC {roc_auc_score(y, z.p1):.4f}, "
          f"AP {average_precision_score(y, z.p1):.4f}; E[t|t>0] corr "
          f"{np.corrcoef(z.ex[y == 1], z.t[y == 1])[0, 1]:.3f}", flush=True)
    z[["id", "ya", "slot", "t", "p1", "ex"]].to_parquet(f"{DATA}/eval/{a.tag}/mult_oof.parquet")
    base = score_b12(sub)
    mode = pd.Series(modes_of(base.index), index=base.index)
    print(f"base {a.name}: {base.mean():.6f} / {mixed(base, mode.values):.6f}", flush=True)
    lock = None
    if a.wells and os.path.exists(a.wells):
        lock = set(open(a.wells).read().split())
    orc = z.assign(p1=(z.t > 0).astype(float), ex=z.t.clip(lower=1).astype(float))
    s, n, dr = with_copies(sub, decide(orc, 0.5, 99), a.jobs)
    report(f"label oracle ({n} copies, {dr} dropped)", score_b12(s), base, mode)
    best = None
    for cmax in a.cmax:
        for thr in a.thr:
            adds = decide(z, thr, cmax)
            s, n, dr = with_copies(sub, adds, a.jobs)
            per = score_b12(s)
            report(f"thr {thr:.2f} cmax {cmax} ({n} copies, {dr} dropped)", per, base, mode)
            if lock:
                lk = per[per.index.isin(lock)]
                report("    lock-box", lk, base[base.index.isin(lock)], mode)
            if best is None or per.mean() > best[0]:
                best = (per.mean(), thr, cmax, s)
    if a.out:
        write_sub(best[3], f"{DATA}/eval/{a.out}/submission.csv.zip")
        print(f"wrote eval/{a.out} (thr {best[1]}, cmax {best[2]})")


def cmd_apply(a):
    df = pd.read_parquet(f"{DATA}/eval/{a.tag}/mult.parquet")
    z = df[df.inz == 1].reset_index(drop=True)
    te = None
    for root in (DATA, MAIN):
        f = f"{root}/subs/{a.tagt}/mult.parquet"
        if os.path.exists(f):
            te = pd.read_parquet(f)
            break
    te["p1"], te["ex"] = fit_predict(z, te, a.seed)
    sub = read_sub(a.sub, "test")
    adds = decide(te, a.thr[0], a.cmax[0])
    s, n, dr = with_copies(sub, adds, a.jobs)
    write_sub(s, f"{MAIN}/subs/{a.out}/submission.csv.zip")
    te[["id", "ya", "slot", "p1", "ex"]].to_parquet(f"{MAIN}/subs/{a.out}/mult_pred.parquet")
    k = adds[adds.c > 0]
    print(f"== {a.sub} -> subs/{a.out}: {len(te)} pieces, copies on {len(k)} ({len(k) / len(te):.4f}), written {n}, "
          f"dropped {dr}, wells with copies {k.id.nunique()}; b12 rate at this rule: see fit")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["oracle", "extract", "fit", "apply"])
    ap.add_argument("name")
    ap.add_argument("tag", nargs="?")
    ap.add_argument("sub", nargs="?")
    ap.add_argument("tagt", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--tag", dest="kind", default="b12")
    ap.add_argument("--jobs", type=int, default=56)
    ap.add_argument("--thr", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6, 0.7])
    ap.add_argument("--cmax", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wells", default=f"{MAIN}/rounds/lockbox-v4-pool8.txt")
    a = ap.parse_args()
    if a.cmd == "extract":
        a.tag = a.kind
    {"oracle": cmd_oracle, "extract": cmd_extract, "fit": cmd_fit, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    main()
