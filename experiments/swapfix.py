"""Identity swaps inside bundles, repaired by ink colour (2026-12-16). Half of the geometry loss of matched pairs (0.0126 of 0.025)
sits in 125 b12 wells whose windows hold 7+ annotated curves 4-8 px apart: our path slides from one curve onto its neighbour (96 % of
the 4-8 px errors on confident ink lie on another annotated curve). The plots are digital: every curve has its colour and dash.

Between two contacts of two of our curves the stretch of rows can be exchanged, or one curve can take the other's path there.
Evidence: each curve's colour profile (mean distance, capped at 6 px, to the nearest ink of each frequent colour) from its rows
OUTSIDE the stretch, against the same distances along both paths inside it. (Whether a colour lies within 1 px says nothing: the
annotation itself is 1-2 px off the ink. By distance the right path of two annotated neighbours fits better in 83-94 % of the
stretches when their colours differ, 72-80 % when they are the same.) Gate = measured change of both pairs' F, out of fold by well.

  python experiments/swapfix.py cands NAME [--set test] --out TAG
  python experiments/swapfix.py fit TAG [TAG ...] [--thr .5] [--score K] [--save NAME] [--on OTHER]
  python experiments/swapfix.py test TAG [TAG ...] --tcands TAG --out NEW --thr .5 [--on OTHER]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import embfeat as EF  # noqa: E402
import holecut as HC  # noqa: E402
import multiplicity as MU  # noqa: E402
import secwin as N  # noqa: E402
import zonecut as ZC  # noqa: E402
from bridge41 import joined  # noqa: E402
from multiplicity import M, MAIN, W, parse  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
WD = f"{MAIN}/wrapnet/swapfix"
R = W + 1
NC = 10                                                                # ink colours kept per scan
CONTACT, REACH, MINR = 3.0, 60.0, 12


def classes(path):
    """Ink colour class of every pixel (0 = paper, 255 = rare ink) and the number of classes."""
    A = np.asarray(Image.open(path).convert("RGB"))
    H = A.shape[0]
    q, ink = np.zeros(A.shape[:2], np.uint16), np.zeros(A.shape[:2], bool)
    for y in range(0, H, 8192):
        a = A[y:y + 8192]
        mx, mn = a.max(2), a.min(2)
        q[y:y + 8192] = (a[:, :, 0].astype(np.uint16) >> 5 << 6) | (a[:, :, 1].astype(np.uint16) >> 5 << 3) | (a[:, :, 2].astype(np.uint16) >> 5)
        ink[y:y + 8192] = (mn < 110) | (mx.astype(np.int16) - mn > 80)
    c = np.bincount(q[ink], minlength=512)
    top = np.argsort(-c)[:NC]
    top = top[c[top] > .004 * max(c.sum(), 1)]
    lut = np.full(512, 255, np.uint8)
    lut[top] = np.arange(1, len(top) + 1)
    K = lut[q]
    K[~ink] = 0
    sat = [int(max((t >> 6) & 7, (t >> 3) & 7, t & 7) - min((t >> 6) & 7, (t >> 3) & 7, t & 7)) for t in top]
    return K, len(top), np.array(sat)


CAP = 5


def distances(K, x, ok, n, ya):
    """(rows, n): px to the nearest ink of each colour beside the path (CAP + 1 = none within CAP), nan where there is no path."""
    D = np.full((R, n), np.nan, np.float32)
    r = np.flatnonzero(ok)
    y, xi = np.clip(r + ya, 0, K.shape[0] - 1), np.rint(x[r]).astype(int)
    d = np.full((len(r), n), CAP + 1., np.float32)
    for o in sorted(range(-CAP, CAP + 1), key=abs, reverse=True):
        v = K[y, np.clip(xi + o, 0, K.shape[1] - 1)]
        g = (v > 0) & (v < 255)
        d[np.flatnonzero(g), v[g] - 1] = abs(o)
    D[r] = d
    return D


def job(item):
    wid, cell, gt, zone, path, zips = item
    C = parse(cell)
    T = N.Truth(gt, zone) if isinstance(gt, str) else None
    top = max(p[:, 1].max() for c in C for p in c)
    yas = sorted(T.w) if T else list(range(0, int(top) + 1, W))
    win = {}
    for ya in yas:
        ix = [k for k, c in enumerate(C) if any(q[:, 1].max() >= ya and q[:, 1].min() <= ya + W for q in c)]
        loc = [N.clip(C[k], ya, ya + W) for k in ix]
        ix, loc = [k for k, c in zip(ix, loc) if c], [c for c in loc if c]
        if len(ix) > 1:
            win[ya] = (ix, loc)
    if not win:
        return []
    K, n, sat = classes(path)
    if n < 1:
        return []
    EF.JOB.update(zips=zips, q=24.0)
    EF.JOB.setdefault("open", {})
    tab = EF.read_table(wid)
    out = []
    for ya, (ix, loc) in win.items():
        pts = [N.sampled(c) for c in loc]
        m = len(pts)
        X, V, O = np.full((m, R), np.nan), np.zeros((m, R), bool), np.zeros((m, R, n), np.float32)
        for i, p in enumerate(pts):
            r = np.clip(np.rint(p[:, 1]).astype(int) - ya, 0, R - 1)
            c = np.bincount(r, minlength=R)
            V[i] = c > 0
            X[i, V[i]] = np.bincount(r, p[:, 0], R)[V[i]] / c[V[i]]
            O[i] = np.nan_to_num(distances(K, X[i], V[i], n, ya))
        with np.errstate(invalid="ignore"):
            near = np.full((m, R), 99.)
            for i in range(m):
                d = np.abs(X - X[i])
                d[i] = np.nan
                near[i] = np.nan_to_num(np.nanmin(np.where(np.isfinite(d), d, 99.), 0), nan=99.)
        clean = V & (near > CONTACT)
        cO = np.concatenate([np.zeros((m, 1, n)), np.cumsum(O * clean[:, :, None], 1, dtype=np.float64)], 1)          # on clean rows
        cN = np.concatenate([np.zeros((m, 1)), np.cumsum(clean, 1)], 1)
        aO = np.concatenate([np.zeros((m, 1, n)), np.cumsum(O, 1, dtype=np.float64)], 1)
        aN = np.concatenate([np.zeros((m, 1)), np.cumsum(V, 1)], 1)
        # identity embeddings of v19l (its run tables) along every path
        E, eV = np.zeros((m, R, 8), np.float32), np.zeros((m, R), bool)
        if tab is not None:
            for i in range(m):
                r = np.flatnonzero(V[i])
                k = EF.lookup(tab, np.maximum(np.rint(X[i, r]), 0).astype(np.int64), (r + ya).astype(np.int64))
                h = k >= 0
                eV[i, r[h]] = True
                E[i, r[h]] = tab[3][k[h]][:, :8]
        eC = eV & clean
        ecO, ecN = np.concatenate([np.zeros((m, 1, 8)), np.cumsum(E * eC[:, :, None], 1, dtype=np.float64)], 1), np.concatenate([np.zeros((m, 1)), np.cumsum(eC, 1)], 1)
        eaO, eaN = np.concatenate([np.zeros((m, 1, 8)), np.cumsum(E * eV[:, :, None], 1, dtype=np.float64)], 1), np.concatenate([np.zeros((m, 1)), np.cumsum(eV, 1)], 1)
        G, mate, D = [], {}, 1.
        if T is not None:
            zc, G = T.w[ya]
            PD = T.prep(ya, loc)
            keys = list(PD)
            Q = [PD[k] for k in keys]
            if Q and G:
                F = MU.fscore(*MU.shares(Q, G))
                F[F < M.PAIR_F_MIN] = 0
                _, pairs, miss, spur, rr, cc = MU.assign(F, len(G), len(Q))
                D = pairs + .5 * (miss + spur)
                mate = {keys[a]: (a, int(b)) for a, b in zip(rr.tolist(), cc.tolist())}
                at = {k: a for a, k in enumerate(keys)}
            hit = {}

            def counts(i, g):
                """per row: samples of piece i near annotated curve g, samples of g near i"""
                if (i, g) not in hit:
                    if i not in at:
                        hit[i, g] = None
                    else:
                        a, b = Q[at[i]], G[g]
                        ra, rb = (np.clip(np.rint(q.pts[:, 1]).astype(int) - ya, 0, R - 1) for q in (a, b))
                        hit[i, g] = (np.bincount(ra, minlength=R), np.bincount(ra, b.tree.query(a.pts, distance_upper_bound=M.TAU + 1e-6)[0] <= M.TAU, R),
                                     np.bincount(rb, a.tree.query(b.pts, distance_upper_bound=M.TAU + 1e-6)[0] <= M.TAU, R))
                return hit[i, g]

            def change(i, j, u, v):
                """Change of piece i's pair F when it takes j's path on rows u .. v - 1."""
                if i not in mate:
                    return 0.
                g = mate[i][1]
                a, b = counts(i, g), counts(j, g)
                if b is None:
                    return 0.
                ng = len(G[g].pts)
                f = lambda n, t, r: 2 * (t / max(n, 1)) * (r / ng) / max(t / max(n, 1) + r / ng, 1e-9)  # noqa: E731
                s = [q.sum() for q in a]
                f0 = f(*s)
                f1 = f(*[s[k] - a[k][u:v].sum() + b[k][u:v].sum() for k in range(3)])
                return ((f1 if f1 >= M.PAIR_F_MIN else 0.) - f0) / D / len(T.w)
        for i in range(m):
            for j in range(i + 1, m):
                with np.errstate(invalid="ignore"):
                    d = np.abs(X[i] - X[j])
                if not (d <= CONTACT).any():
                    continue
                sep = np.isfinite(d) & (d > CONTACT)
                e = np.flatnonzero(np.diff(np.r_[0, sep.astype(int), 0]))
                for u, v in zip(e[::2].tolist(), e[1::2].tolist()):
                    if v - u < MINR or (u == 0 and v >= R - 1) or np.nanmax(d[u:v]) > REACH:
                        continue
                    P = {}
                    for a in (i, j):
                        nn = cN[a, -1] - (cN[a, v] - cN[a, u])
                        if nn >= 40:
                            f = (cO[a, -1] - (cO[a, v] - cO[a, u])) / nn
                        else:
                            nn = aN[a, -1] - (aN[a, v] - aN[a, u])
                            f = (aO[a, -1] - (aO[a, v] - aO[a, u])) / max(nn, 1)
                        P[a] = (f, nn)
                    o = {a: (aO[a, v] - aO[a, u]) / max(aN[a, v] - aN[a, u], 1) for a in (i, j)}
                    fit = {(a, b): float(np.abs(o[b] - P[a][0]).sum()) for a in (i, j) for b in (i, j)}
                    gi, gj = fit[i, i] - fit[i, j], fit[j, j] - fit[j, i]                  # > 0: the other path fits this curve's colours better
                    mu, es, ec = {}, {}, {}
                    for a in (i, j):
                        q = ecN[a, -1] - (ecN[a, v] - ecN[a, u])
                        mu[a] = (ecO[a, -1] - (ecO[a, v] - ecO[a, u])) / q if q >= 20 else None
                        q = eaN[a, v] - eaN[a, u]
                        ec[a] = q / (v - u)
                        es[a] = (eaO[a, v] - eaO[a, u]) / q if q >= 4 else None
                    dd = lambda a, b: float(np.linalg.norm(es[b] - mu[a])) if mu[a] is not None and es[b] is not None else np.nan  # noqa: E731
                    ei, ej = dd(i, i) - dd(i, j), dd(j, j) - dd(j, i)                      # > 0: the other path looks more like this curve
                    em = float(np.linalg.norm(mu[i] - mu[j])) if mu[i] is not None and mu[j] is not None else np.nan
                    if min(P[i][1], P[j][1]) < 30 or (max(gi, gj, gi + gj) < .5 and not (np.nan_to_num(ei) > .25 or np.nan_to_num(ej) > .25)):
                        continue
                    L = v - u
                    ci, cj = int(P[i][0].argmin()), int(P[j][0].argmin())
                    base = dict(id=wid, ya=ya, u=u, v=v, rows=L, d=float(np.nanmedian(d[u:v])), dmax=float(np.nanmax(d[u:v])), top=int(u == 0), bot=int(v >= R - 1), np=m, samec=int(ci == cj),
                                sd=float(np.abs(P[i][0] - P[j][0]).sum()), ncol=n)
                    for kind, a, b, g, h in (("swap", i, j, gi, gj), ("copy", i, j, gi, gj), ("copy", j, i, gj, gi)):
                        eg, eh = (ei, ej) if a == i else (ej, ei)
                        if (g + h if kind == "swap" else g) < .5 and not (np.nan_to_num(eg + eh if kind == "swap" else eg) > .25):
                            continue
                        c = ci if a == i else cj
                        f = dict(base, kind=kind, a=ix[a], b=ix[b], g=g, h=h, G=g * L ** .5, H=h * L ** .5, S=(g + h) * L ** .5, fown=float(P[a][0][c]), onew=float(o[b][c]), oold=float(o[a][c]), na=float(P[a][1]), nb=float(P[b][1]),
                                 sat=int(sat[c]), nra=float((near[a, u:v] <= 3).mean()), nrb=float((near[b, u:v] <= 3).mean()), llo=fit[a, a], lln=fit[a, b], llb=fit[b, b], lbn=fit[b, a], eg=eg, eh=eh, eo=dd(a, a), en=dd(a, b), eb=dd(b, b), em=em, eca=float(ec[a]), ecb=float(ec[b]), og=float(o[a][c] - o[b][c]), oh=float(o[b][cj if a == i else ci] - o[a][cj if a == i else ci]))
                        if T is not None:
                            f["gain"] = change(a, b, u, v) + (change(b, a, u, v) if kind == "swap" else 0.)
                        out.append(f)
    return out


FE = ["rows", "d", "dmax", "top", "bot", "np", "samec", "sd", "ncol", "isw", "g", "h", "G", "H", "S", "fown", "onew", "oold", "dif", "na", "nb", "sat", "nra", "nrb", "llo", "lln", "llb", "lbn", "og", "oh", "eg", "eh", "eo", "en", "eb", "em", "eca", "ecb", "wg", "wn", "cg", "cn"]
CST = {"g": 1, "G": 1, "og": 1, "eg": 1}


def load(tags):
    D = pd.concat([pd.read_parquet(f"{WD}/{t}.parquet").assign(tag=t) for t in tags], ignore_index=True)
    D["isw"], D["dif"] = (D.kind == "swap").astype(int), D.onew - D.oold
    g = D.groupby(["tag", "id"])
    D["wg"], D["wn"] = g.G.transform("median"), g.G.transform("size") / g.ya.transform("nunique")
    g = D.groupby(["tag", "id", "ya", "a"])
    D["cg"], D["cn"] = g.G.transform("sum") - D.G, g.G.transform("size")
    return D


def fit_predict(tr, te, seeds=1, seed0=0, cap=.002):
    from sklearn.ensemble import HistGradientBoostingClassifier
    u = tr.gain.abs() > 1e-10
    y, w = (tr.gain[u] > 0).astype(int), np.minimum(tr.gain.abs()[u], cap)
    w, p = (w / w.mean()).values, np.zeros(len(te))
    for s in range(seeds):
        m = HistGradientBoostingClassifier(max_iter=250, learning_rate=.06, max_leaf_nodes=20, min_samples_leaf=150, l2_regularization=10., max_features=.6,
                                           monotonic_cst=[CST.get(c, 0) for c in FE], random_state=seed0 + s)
        p += m.fit(tr.loc[u, FE], y, sample_weight=w).predict_proba(te[FE])[:, 1] / seeds
    return p


def choose(D, thr):
    """Best first; a curve's rows are touched once per window."""
    out, seen = [], {}
    for r in D[D.p >= thr].sort_values("p", ascending=False).itertuples():
        k = [(r.tag, r.id, r.ya, s) for s in (r.a, r.b)]
        if all(r.v <= u or r.u >= v for q in k for u, v in seen.get(q, [])):
            for q in k:
                seen.setdefault(q, []).append((r.u, r.v))
            out.append(r.Index)
    return D.loc[out]


def fix_job(item):
    wid, cell, E = item
    js, C = json.loads(cell), parse(cell)
    ch = set()
    for ya, u, v, kind, a, b in E:
        lo, hi = ya + u - .5, ya + v - .5
        pa, pb = N.clip(C[a], lo, hi), N.clip(C[b], lo, hi)
        C[a] = N.clip(C[a], -N.BIG, lo - .01) + pb + N.clip(C[a], hi + .01, N.BIG)
        ch.add(a)
        if kind == "swap":
            C[b] = N.clip(C[b], -N.BIG, lo - .01) + pa + N.clip(C[b], hi + .01, N.BIG)
            ch.add(b)
    for k in ch:
        flat = []
        for p in C[k]:
            if len(p) > 1:
                flat += ([None] if flat else []) + [[round(float(x), 2), round(float(y), 2)] for x, y in p]
        js[k] = joined(flat)[0] if flat else js[k]
    return wid, json.dumps(js, separators=(",", ":"))


def write_back(sub, K, jobs):
    by = {w: d[["ya", "u", "v", "kind", "a", "b"]].values.tolist() for w, d in K.groupby("id")}
    with Pool(jobs) as p:
        new = dict(p.map(fix_job, [(w, c, by[w]) for w, c in zip(sub.id, sub.curves) if w in by], chunksize=1))
    return sub.assign(curves=[new.get(w, c) for w, c in zip(sub.id, sub.curves)])


def main(a):
    test = a.set == "test"
    if a.cmd == "cands":
        sub = ZC.read(a.name, MAIN, test)
        assert all(len(parse(c)) == len(json.loads(c)) for c in sub.curves)
        sol = None if test else pd.read_csv(f"{MAIN}/train_curves_b12.csv", dtype={"id": str}).set_index("id")
        modes = pd.read_csv(f"{MAIN}/test_modes.csv", dtype={"id": str}).set_index("id").iloc[:, 0] if test else pd.Series(MU.modes_of(sub.id.values), index=sub.id.values)
        where = {f[:-4]: f"{MAIN}/{d}/{f}" for d in (("test_images_01", "test_images_02") if test else ("train_images_b12",)) for f in os.listdir(f"{MAIN}/{d}") if f.endswith(".tif")}
        import glob
        zips = sorted(glob.glob(f"{HC.TEST}/emb_test_*.zip") if test else glob.glob(f"{HC.FULL}/emb_*.zip"))
        items = [(w, c, None if test else sol.curves[w], None if test else sol.zone[w], where[w], zips) for w, c in zip(sub.id, sub.curves)]
        items.sort(key=lambda q: -len(q[1]))
        with Pool(a.jobs) as p:
            D = pd.DataFrame([x for r in p.imap_unordered(job, items, chunksize=1) for x in r])
        D["mode"], D["file"] = D.id.map(modes), a.name
        os.makedirs(WD, exist_ok=True)
        D.to_parquet(f"{WD}/{a.out}.parquet")
        print(f"== {a.name}: {len(D)} proposals in {D.id.nunique()} wells, {D.kind.value_counts().to_dict()}")
        if not test:
            D["e"] = D.gain / 415 * 1e6
            for q in (5, 10, 20, 40, 70, 100):
                print(f"   evidence S / G >= {q}: " + ", ".join(f"{k} {((D.kind == k) & m).sum()} good {(D.e[(D.kind == k) & m] > 0).mean():.2f} sum {D.e[(D.kind == k) & m].sum():+.0f} (wins {D.e[(D.kind == k) & m].clip(lower=0).sum():+.0f})"
                                                              for k, m in (("swap", D.S >= q), ("copy", D.G >= q))))
        return
    D = load(a.tags)
    if a.cmd == "test":
        T = load([a.tcands])
        T["p"] = fit_predict(D, T, seeds=5)
        k = choose(T, a.thr[0])
        name = a.on or T.file.iloc[0]
        sub = ZC.read(name, MAIN, True)
        MU.write_sub(write_back(sub, k, a.jobs), f"{MAIN}/subs/{a.out}/submission.csv.zip")
        print(f"== {name} -> subs/{a.out}: {len(k)} of {len(T)} proposals in {k.id.nunique()} wells, {k.kind.value_counts().to_dict()}; by mode {k.groupby('mode').id.nunique().to_dict()}")
        return
    D["p"] = 0.
    for s in range(a.parts):
        f = MU.folds_of(D.id.values, 5, s)
        for k in range(5):
            if (f == k).any():
                D.loc[f == k, "p"] += fit_predict(D[f != k], D[f == k], seed0=s) / a.parts
    D.to_parquet(f"{WD}/oof_{a.save or 'last'}.parquet")
    lock = set(open(f"{MAIN}/rounds/lockbox-v4-pool8.txt").read().split())
    for i, t in enumerate(a.tags):
        x = D[D.tag == t]
        g = x.gain / 415 * 1e6
        print(f"{t}: wins {g.clip(lower=0).sum():+.0f}e-6 | " + " | ".join(f"p>={q}: {(x.p >= q).sum()} {g[x.p >= q].sum():+.0f}" for q in (.2, .3, .4, .5, .6, .7, .8)))
        if i >= a.score:
            continue
        sub = ZC.read(a.on or x.file.iloc[0], MAIN, False)
        base = MU.score_b12(sub)
        mode = pd.Series(MU.modes_of(base.index), index=base.index)
        for q in a.thr:
            k = choose(x, q)
            s = write_back(sub, k, a.jobs)
            HC.verdict(f"{t}: p >= {q}: {len(k)} {k.kind.value_counts().to_dict()} in {k.id.nunique()} wells, expected {k.gain.sum() / 415 * 1e6:+.0f}e-6", MU.score_b12(s), base, mode, lock)
            if a.save and i == 0 and q == a.thr[0]:
                MU.write_sub(s, f"{MAIN}/eval/{a.save}/submission.csv.zip")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cands", "fit", "test"])
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--set", default="b12")
    ap.add_argument("--out")
    ap.add_argument("--save")
    ap.add_argument("--on")
    ap.add_argument("--tcands")
    ap.add_argument("--thr", type=float, nargs="+", default=[.5])
    ap.add_argument("--score", type=int, default=1)
    ap.add_argument("--parts", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=40)
    a = ap.parse_args()
    a.name = a.tags[0]
    main(a)
