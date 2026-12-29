"""Trace our curves across their long breaks and on from their loose ends (2026-12-16). bridge41.py closes breaks of at most 40
rows; this stage proposes a path for breaks of 41-500 rows inside a window (from end to end) and for ends inside a window (on
along the ridge of the pixel model's map until it fades), from the minimum-cost path on v19l's probabilities. Gate = measured change
of the pair's F, out of fold by well.

  python experiments/gapfill.py cands NAME [--set test] --out TAG
  python experiments/gapfill.py fit TAG [TAG ...] [--thr .5] [--score K] [--save NAME] [--on OTHER]
  python experiments/gapfill.py test TAG [TAG ...] --tcands TAG --out NEW --thr .5 [--on OTHER]
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from skimage.graph import MCP_Geometric

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import holecut as HC  # noqa: E402
import multiplicity as MU  # noqa: E402
import secwin as N  # noqa: E402
import zonecut as ZC  # noqa: E402
from multiplicity import M, MAIN, W, parse  # noqa: E402

WD = f"{MAIN}/wrapnet/gapfill"
SIDE, GMAX, EMAX = 70, 500, 600
JUMPS = False


def cost(P):
    return 1.0 / (.03 + P) ** 1.5


def thin(path, tol=.6):
    """(n, 2) integer path -> few vertices."""
    import cv2
    return cv2.approxPolyDP(path.astype(np.float32).reshape(-1, 1, 2), tol, False).reshape(-1, 2).astype(float)


def route(m, a, b, sx=SIDE, sy=6):
    """Minimum-cost path between two points on the map m (uint8, rows x cols). -> (n, 2) x, y"""
    x0, x1 = int(max(min(a[0], b[0]) - sx, 0)), int(min(max(a[0], b[0]) + sx, m.shape[1] - 1))
    y0, y1 = int(max(min(a[1], b[1]) - sy, 0)), int(min(max(a[1], b[1]) + sy, m.shape[0] - 1))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    P = m[y0:y1 + 1, x0:x1 + 1].astype(np.float32) / 255
    s = (int(np.clip(round(a[1]) - y0, 0, P.shape[0] - 1)), int(np.clip(round(a[0]) - x0, 0, P.shape[1] - 1)))
    e = (int(np.clip(round(b[1]) - y0, 0, P.shape[0] - 1)), int(np.clip(round(b[0]) - x0, 0, P.shape[1] - 1)))
    g = MCP_Geometric(cost(P))
    g.find_costs([s], [e])
    q = np.array(g.traceback(e))
    return np.column_stack([q[:, 1] + x0, q[:, 0] + y0]).astype(float)


def follow(m, a, sgn, ylim):
    """From a loose end on along the ridge, up (sgn -1) or down (1), at most to row ylim; cut where the map fades."""
    L = int(min(abs(ylim - a[1]), EMAX))
    if L < 20:
        return None
    x0, x1 = int(max(a[0] - 110, 0)), int(min(a[0] + 110, m.shape[1] - 1))
    y0, y1 = (int(a[1]), int(a[1] + L)) if sgn > 0 else (int(a[1] - L), int(a[1]))
    y0, y1 = max(y0, 0), min(y1, m.shape[0] - 1)
    if x1 - x0 < 10 or y1 - y0 < 20:
        return None
    P = m[y0:y1 + 1, x0:x1 + 1].astype(np.float32) / 255
    if sgn < 0:
        P = P[::-1]
    s = (0, int(np.clip(round(a[0]) - x0, 0, P.shape[1] - 1)))
    g = MCP_Geometric(cost(P))
    C, _ = g.find_costs([s])
    # the farthest row whose cheapest column is still reached at a mean cost of a ridge
    r = np.arange(P.shape[0])
    per = C.min(1) / np.maximum(r, 1)
    ok = np.flatnonzero((per <= cost(np.float32(.35))) & (r >= 20))
    if not len(ok):
        return None
    t = int(ok[-1])
    q = np.array(g.traceback((t, int(C[t].argmin()))))
    v = P[q[:, 0], q[:, 1]]
    # trim the tail where the map has faded
    k = np.convolve(np.pad(v, (0, 14), mode="edge"), np.ones(15) / 15, "valid")
    bad = np.flatnonzero(k < .3)
    if len(bad) and bad[0] < len(q) - 1:
        q = q[:bad[0] + 1]
    if len(q) < 20 or q[-1, 0] < 20:
        return None
    y = q[:, 0] + y0 if sgn > 0 else y1 - q[:, 0]
    return np.column_stack([q[:, 1] + x0, y]).astype(float)


def job(item):
    wid, cell, gt, zone, net, tag, zips = item
    C = parse(cell)
    T = N.Truth(gt, zone) if isinstance(gt, str) else None
    Z, pm = ZC.Zone(wid, net, tag), N.PixelMap(wid, zips, (0, 0))
    if pm.m is None:
        return []
    top = max(p[:, 1].max() for c in C for p in c)
    out = []
    for ya in (sorted(T.w) if T else range(0, int(top) + 1, W)):
        ix = [k for k, c in enumerate(C) if any(q[:, 1].max() >= ya and q[:, 1].min() <= ya + W for q in c)]
        loc = [N.clip(C[k], ya, ya + W) for k in ix]
        ix, loc = [k for k, c in zip(ix, loc) if c], [c for c in loc if c]
        pts = [N.sampled(c) for c in loc]
        J = []
        for i, c in enumerate(loc):
            if len(pts[i]) < 50:
                continue
            E = sorted([(p[0], p[-1]) if p[0, 1] <= p[-1, 1] else (p[-1], p[0]) for p in c], key=lambda q: q[0][1])
            y = [(a[1], b[1]) for a, b in E]
            for (a0, b0), (a1, b1) in zip(E[:-1], E[1:]):
                dy = a1[1] - b0[1]
                dx = abs(a1[0] - b0[0])
                if JUMPS:                                                # stage 2: ends side by side, the stroke between them is missing
                    if -6 < dy <= 40 and max(6, dy) < dx <= 400:
                        p = route(pm.m, b0, a1, 12, 14)
                        if p is not None:
                            J.append((i, "jump", b0, a1, np.vstack([b0[None], p[1:-1], a1[None]])))
                    continue
                if 40 < dy <= GMAX and abs(a1[0] - b0[0]) <= max(40, .8 * dy):
                    p = route(pm.m, b0, a1)
                    if p is not None:
                        J.append((i, "gap", b0, a1, np.vstack([b0[None], p[1:-1], a1[None]])))
            lo, hi = E[0][0], max(E, key=lambda q: q[1][1])[1]
            for e, sgn, lim in () if JUMPS else ((lo, -1, ya), (hi, 1, ya + W)):
                if abs(lim - e[1]) > 25:
                    p = follow(pm.m, e, sgn, lim)
                    if p is not None:
                        J.append((i, "up" if sgn < 0 else "down", e, p[-1], np.vstack([e[None], p[1:]])))
            del y
        if not J:
            continue
        if T is not None:
            zc, G = T.w[ya]
            PD = T.prep(ya, loc)
            keys = list(PD)
            X = [PD[k] for k in keys]
            mate, D = {}, 1.
            if X and G:
                F = MU.fscore(*MU.shares(X, G))
                F[F < M.PAIR_F_MIN] = 0
                _, pairs, miss, spur, rr, cc = MU.assign(F, len(G), len(X))
                D, mate = pairs + .5 * (miss + spur), dict(zip(rr.tolist(), cc.tolist()))
        trees, hits = {}, {}
        for i, kind, a, b, p in J:
            v = thin(p)
            s = N.sampled([v])
            xi, yi = np.clip(np.rint(s[:, 0]).astype(int), 1, pm.m.shape[1] - 2), np.clip(np.rint(s[:, 1]).astype(int), 0, pm.m.shape[0] - 1)
            q = np.maximum(np.maximum(pm.m[yi, xi - 1], pm.m[yi, xi]), pm.m[yi, xi + 1]) / 255.
            own = pts[i]
            if i not in trees:
                oth = [pts[k] for k in range(len(pts)) if k != i and len(pts[k])]
                trees[i] = (cKDTree(np.concatenate(oth)) if oth else None, pm.mean(own), Z.curve(own))
            d = trees[i][0].query(s[::3], distance_upper_bound=30)[0] if trees[i][0] is not None else np.full(1, 30.)
            near = own[np.abs(own[:, 1] - a[1]) <= 60]
            chord = np.interp(s[:, 1], [min(a[1], b[1]), max(a[1], b[1]) + 1e-6], [a[0], b[0]] if a[1] <= b[1] else [b[0], a[0]])
            f = dict(id=wid, ya=ya, slot=ix[i], kind=kind, y1=float(min(a[1], b[1])), y2=float(max(a[1], b[1])), rows=float(abs(a[1] - b[1])), dx=float(abs(a[0] - b[0])), n=len(s), np=len(loc),
                     pm=float(q.mean()), p10=float(np.quantile(q, .1)), p30=float(np.quantile(q, .3)), low=float((q < .3).mean()), pmc=trees[i][1], cm=Z.curve(s), cmc=trees[i][2],
                     dn=float(np.minimum(d, 30).mean()), dn4=float((d <= 4).mean()), dev=float(np.abs(s[:, 0] - chord).max()), ln=float(len(s) / max(abs(a[1] - b[1]), 1)), nown=len(own),
                     xs=float(near[:, 0].std()) if len(near) > 3 else 0., lim=float(min(abs(b[1] - ya), abs(ya + W - b[1]))), pz=float(Z.at(Z.section((a[1] + b[1]) / 2)[3][0], s[:, 0]).mean()),
                     path=json.dumps(np.round(v, 1).tolist()))
            if T is not None:
                f["nwin"], f["gain"], f["ok"] = len(T.w), np.nan, np.nan
                if i in PD and keys.index(i) in mate:
                    j = keys.index(i)
                    g = G[mate[j]]
                    A = X[j].pts
                    z = zc
                    t = s[((s[:, None, 0] >= z[None, :, 0]) & (s[:, None, 0] <= z[None, :, 2]) & (s[:, None, 1] >= z[None, :, 1]) & (s[:, None, 1] <= z[None, :, 3])).any(1)]
                    if len(t):
                        if j not in hits:
                            nb = X[j].tree.query(g.pts)[0] <= M.TAU
                            rest = np.flatnonzero(~nb)
                            hits[j] = (int((g.tree.query(A)[0] <= M.TAU).sum()), int(nb.sum()), cKDTree(g.pts[rest]) if len(rest) else None)
                        na, nb, rest = hits[j]
                        nt = g.tree.query(t)[0] <= M.TAU
                        new = len({q for r in rest.query_ball_point(t, M.TAU) for q in r}) if rest is not None else 0
                        a1, b1 = (na + nt.sum()) / (len(A) + len(t)), (nb + new) / len(g.pts)
                        f["gain"], f["ok"] = (2 * a1 * b1 / max(a1 + b1, 1e-9) - F[j, mate[j]]) / D / len(T.w), float(nt.mean())
                    else:
                        f["gain"] = 0.
            out.append(f)
    return out


MONO = {"pm": 1, "p10": 1, "p30": 1, "low": -1, "pmc": 0, "cm": 1, "cmc": 0, "dn": 1, "dn4": -1, "dev": 0, "ln": 0, "rows": 0, "dx": 0, "n": 0, "np": 0, "nown": 0, "xs": 0, "lim": 0, "pz": 1,
        "g": 0, "u": 0, "is1": 0, "isP": 0}


def load(tags):
    D = pd.concat([pd.read_parquet(f"{WD}/{t}.parquet").assign(tag=t) for t in tags], ignore_index=True)
    j = np.flatnonzero(D.kind.values == "jump")
    if len(j):                                             # a stroke at a window border, or on a scrap, would make a new curve there
        y = np.array([(min(q[1] for q in p), max(q[1] for q in p)) for p in map(json.loads, D.path.values[j])])
        ya = D.ya.values[j]
        bad = (y[:, 0] < ya + 2) | (y[:, 1] > ya + W - 2) | (D.nown.values[j] < 200)
        D = D.drop(index=j[bad]).reset_index(drop=True)
    D["g"], D["u"], D["is1"], D["isP"] = (D.kind == "gap").astype(int), (D.kind == "up").astype(int), (D["mode"] == "1").astype(int), (D["mode"] == "P").astype(int)
    return D


def fit_predict(tr, te, seeds=1, seed0=0, cap=.004):
    from sklearn.ensemble import HistGradientBoostingClassifier
    u = tr.gain.notna() & (tr.gain.abs() > 1e-9)
    y, w = (tr.gain[u] > 0).astype(int), np.minimum(tr.gain.abs()[u], cap)
    w, fs, p = (w / w.mean()).values, list(MONO), np.zeros(len(te))
    for s in range(seeds):
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, max_leaf_nodes=12, min_samples_leaf=60, l2_regularization=10., max_features=.6,
                                           monotonic_cst=[MONO[c] for c in fs], random_state=seed0 + s)
        p += m.fit(tr.loc[u, fs], y, sample_weight=w).predict_proba(te[fs])[:, 1] / seeds
    return p


def oof(D, parts=4):
    p = np.zeros(len(D))
    for s in range(parts):
        f = MU.folds_of(D.id.values, 5, s)
        for k in range(5):
            if (f == k).any():
                p[f == k] += fit_predict(D[f != k], D[f == k], seed0=s) / parts
    return p


def add_job(item):
    wid, cell, rows = item
    js = json.loads(cell)
    for k, path in rows:
        p = json.loads(path)
        c, best = js[k], None
        for e in (p, p[::-1]):                                       # joined to the part that ends where the path starts
            for i, v in enumerate(c):
                if v is not None and abs(v[0] - e[0][0]) + abs(v[1] - e[0][1]) < .25 and (i == len(c) - 1 or c[i + 1] is None or i == 0 or c[i - 1] is None):
                    best = (i, e)
                    break
            if best:
                break
        if best is None:
            js[k] = c + [None] + p
            continue
        i, e = best
        last = i == len(c) - 1 or c[i + 1] is None
        js[k] = c[:i + 1] + e[1:] + c[i + 1:] if last else c[:i] + e[::-1][:-1] + c[i:]
    return wid, json.dumps(js, separators=(",", ":"))


def write_back(sub, K, jobs):
    by = {w: v.sort_values("y1")[["slot", "path"]].values.tolist() for w, v in K.groupby("id")}
    with Pool(jobs) as p:
        new = dict(p.map(add_job, [(w, c, by[w]) for w, c in zip(sub.id, sub.curves) if w in by], chunksize=1))
    return sub.assign(curves=[new.get(w, c) for w, c in zip(sub.id, sub.curves)])


def main(a):
    global JUMPS
    JUMPS = a.jumps
    if a.cmd == "cands":
        test = a.set == "test"
        sub = ZC.read(a.name, a.root, test)
        sol = None if test else pd.read_csv(f"{MAIN}/train_curves_b12.csv", dtype={"id": str}).set_index("id")
        zips = sorted(glob.glob(f"{HC.TEST}/probs_test_*.zip") if test else glob.glob(f"{HC.FULL}/probs_*.zip"))
        items = [(w, c, None if test else sol.curves[w], None if test else sol.zone[w], "v1", "test" if test else "b12", zips) for w, c in zip(sub.id, sub.curves)]
        items.sort(key=lambda q: -len(q[1]))
        with Pool(a.jobs) as p:
            D = pd.DataFrame([x for r in p.imap_unordered(job, items, chunksize=1) for x in r])
        modes = pd.read_csv(f"{MAIN}/test_modes.csv", dtype={"id": str}).set_index("id").iloc[:, 0] if test else None
        D["mode"] = D.id.map(modes) if test else MU.modes_of(D.id.values)
        D["file"], D["root"] = a.name, a.root
        os.makedirs(WD, exist_ok=True)
        D.to_parquet(f"{WD}/{a.out}.parquet")
        print(f"== {a.name}: {len(D)} paths in {D.id.nunique()} wells, {D.kind.value_counts().to_dict()}")
        if not test:
            D["e"] = D.gain.fillna(0) / 415 * 1e6
            print(D.groupby("kind").e.agg([("wins", lambda v: v.clip(lower=0).sum()), ("losses", lambda v: v.clip(upper=0).sum()), ("n_win", lambda v: (v > 0).sum())]).round(0).to_string())
            for q in (.3, .5, .7, .8, .9, .95):
                m = D.pm >= q
                print(f"   mean P >= {q}: {m.sum()}, on the partner {(D.ok[m] >= .7).mean():.2f}, " + ", ".join(f"{k} {D.e[m & (D.kind == k)].sum():+.0f}" for k in ("gap", "up", "down")))
        return
    D = load(a.tags)
    if a.cmd == "test":
        T = load([a.tcands])
        T["p"] = fit_predict(D, T, seeds=6)
        k = T[T.p >= a.thr[0]]
        name = a.on or T.file.iloc[0]
        sub = ZC.read(name, T.root.iloc[0], True)
        s = write_back(sub, k, a.jobs)
        MU.write_sub(s, f"{MAIN}/subs/{a.out}/submission.csv.zip")
        T.drop(columns="path").to_parquet(f"{MAIN}/subs/{a.out}/gapfill.parquet")
        print(f"== {name} -> subs/{a.out}: {len(k)} of {len(T)} paths added in {k.id.nunique()} wells, {k.kind.value_counts().to_dict()}; by mode {k.groupby('mode').id.nunique().to_dict()}")
        return
    D["p"] = oof(D)
    D.to_parquet(f"{WD}/oof_{a.save or 'last'}.parquet")
    lock = set(open(f"{MAIN}/rounds/lockbox-v4-pool8.txt").read().split())
    for t in a.tags:
        x = D[(D.tag == t) & D.gain.notna()]
        g = x.gain / 415 * 1e6
        print(f"{t}: oracle {g.clip(lower=0).sum():+.0f}e-6 | " + " | ".join(f"p>={q}: {(x.p >= q).sum()} {g[x.p >= q].sum():+.0f}" for q in (.3, .4, .5, .6, .7, .8)))
    for t in a.tags[:a.score]:
        x = D[D.tag == t]
        sub = ZC.read(a.on or x.file.iloc[0], x.root.iloc[0], False)
        base = MU.score_b12(sub)
        mode = pd.Series(MU.modes_of(base.index), index=base.index)
        for q in a.thr:
            k = x[x.p >= q]
            s = write_back(sub, k, a.jobs)
            HC.verdict(f"{t} ({a.on or x.file.iloc[0]}): paths p >= {q}: {len(k)} in {k.id.nunique()} wells {k.kind.value_counts().to_dict()}", MU.score_b12(s), base, mode, lock)
            if a.save and t == a.tags[0] and q == a.thr[0]:
                MU.write_sub(s, f"{MAIN}/eval/{a.save}/submission.csv.zip")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cands", "fit", "test"])
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--root", default=MAIN)
    ap.add_argument("--set", default="b12")
    ap.add_argument("--out")
    ap.add_argument("--save")
    ap.add_argument("--on")
    ap.add_argument("--tcands")
    ap.add_argument("--thr", type=float, nargs="+", default=[.5])
    ap.add_argument("--score", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=48)
    ap.add_argument("--jumps", action="store_true", help="cands: only the strokes missing between two ends side by side")
    a = ap.parse_args()
    a.name = a.tags[0]
    main(a)
