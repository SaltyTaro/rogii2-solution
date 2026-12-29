"""Cut our curves where the annotation has a hole (2026-12-16): the annotation follows a curve only where its own ink is visible, a
covered stretch of more than 40 rows is a hole, and our tracer runs through it. Cutting all of them = +0.0041 / +0.0037.
Evidence: P(no annotation) per row of OUR curves from the hole network (kernels/holes/holes.py infer -> P_<file>.zip).
Gate = measured change of the pair's F, out of fold by well, as in zonecut.py / wrap.py.

  python experiments/holecut.py cands NAME --zip P_NAME.zip [--set test] --out TAG
  python experiments/holecut.py fit TAG [TAG ...] [--thr .5] [--score K] [--save NAME] [--on OTHER]     OTHER = a later file with
                                                          the same curve numbers (e.g. after wrap.py): the cuts are made there
  python experiments/holecut.py test TAG [TAG ...] --tcands TAG --out NEW --thr .5 [--on OTHER]
"""
import argparse
import glob
import io
import json
import os
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, f"{HERE}/../kernels/holes")
import holes as HN  # noqa: E402
import multiplicity as MU  # noqa: E402
import secwin as N  # noqa: E402
import zonecut as ZC  # noqa: E402
from multiplicity import M, MAIN, W, parse  # noqa: E402

WD = f"{MAIN}/wrapnet/holes/cut"
FULL = f"{MAIN}/kaggle_outputs/aws/rogii-infer-e9btlast-full-1206-0804"
TEST = f"{MAIN}/kaggle_outputs/aws/rogii-infer-e9btlast-1129-0734"
BIN = HN.BIN


def rowprob(key, P, n):
    """(tiles of one curve) -> P per bin of 4 rows; bin 0 starts at the curve's first row - 80."""
    nb = (n + 160) // BIN + 161
    v, w = np.zeros(nb), np.full(nb, 1e-9)
    j = np.arange(P.shape[1])
    hidden = (key[:, 1] == 1).any()                                  # holes.py: two phases of hidden rows; holes_own.py: one pass
    tw = np.minimum(np.minimum(j + 1, len(j) - j) / 20, 1)
    for (t, ph), p in zip(key, P):
        i = t * ((HN.T - 160) // BIN) + j
        d = (i * BIN - 80 + ph * (HN.PERIOD // 2)) % HN.PERIOD
        m = ((d <= HN.HIDE - BIN) if hidden else True) & (i < nb)
        g = ((np.minimum(d + 2, HN.HIDE - d - 2) if hidden else 1.) * tw)[m]
        v[i[m]] += g * p[m] / 255
        w[i[m]] += g
    return np.where(w > 1e-6, v / w, 0)


def stretches(p, own, thrs=(.3, .6)):
    """Runs of bins with P >= thr (gaps of one bin closed) of at least 40 rows on rows we have."""
    out = []
    for t in thrs:
        m = p >= t
        m[1:-1] |= m[:-2] & m[2:]
        m &= own
        e = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
        for a, b in zip(e[::2], e[1::2]):
            if b - a >= 10 and not any(abs(a - u) <= 2 and abs(b - v) <= 2 for u, v, _ in out):
                out.append((int(a), int(b), t))
    return out


def job(item):
    wid, cell, gt, zone, zp, net, tag, zips = item
    C = parse(cell)
    with zipfile.ZipFile(zp) as z:
        if f"{wid}.npz" not in z.NameToInfo:
            return []
        d = np.load(io.BytesIO(z.read(f"{wid}.npz")))
        key, PP = d["key"], d["P"]
    T = N.Truth(gt, zone) if isinstance(gt, str) else None
    Z, pm = ZC.Zone(wid, net, tag), N.PixelMap(wid, zips, (0, 0))
    cand, info = [], {}
    for k, parts in enumerate(C):
        m = key[:, 0] == k
        if not m.any():
            continue
        r0, lo, hi = HN.rowpath(parts)
        n = len(lo)
        t = (key[m, 1] - (r0 - 80)) // (HN.T - 160)
        p = rowprob(np.column_stack([t, key[m, 2]]), PP[m], n)
        rows = r0 - 80 + BIN * np.arange(len(p))
        have = np.isfinite(lo)
        own = np.zeros(len(p), bool)
        i = (np.arange(n) + 80) // BIN
        own[i[have]] = True
        own = own & (rows >= r0 - BIN) & (rows < r0 + n)
        S = stretches(p, own)
        q = p[own]
        info[k] = dict(cP=float(q.mean()), cS=float((q >= .5).mean()), cn=len(S), crows=int(have.sum()))
        for a, b, t_ in S:
            x = (lo + hi)[max(rows[a] - r0, 0):rows[b - 1] + BIN - r0] / 2
            x = x[np.isfinite(x)]
            if not len(x):
                continue
            v = p[a:b]
            o = np.concatenate([p[max(a - 12, 0):a], p[b:b + 12]])
            cand.append(dict(slot=k, u=int(rows[a]), v=int(rows[b - 1] + BIN - 1), t=t_, P=float(v.mean()), Pmin=float(np.quantile(v, .1)), Pmax=float(v.max()), Pout=float(o.mean()) if len(o) else 0.,
                             run=(b - a) * BIN, xs=float(x.std()), xc=float((np.abs(x - np.median(x)) <= 1).mean()), start=int(rows[a] <= r0 + 8), end=int(rows[b - 1] + BIN >= r0 + n - 8)))
    if not cand:
        return []
    out = []
    by = {}
    for c in cand:
        for ya in range(int(c["u"] // W) * W, c["v"] + 1, W):
            if min(c["v"], ya + W) - max(c["u"], ya) >= 25 and (T is None or ya in T.w):
                by.setdefault(ya, []).append(c)
    for ya, cs in by.items():
        ix = [k for k, c in enumerate(C) if any(q[:, 1].max() >= ya and q[:, 1].min() <= ya + W for q in c)]
        loc = [N.clip(C[k], ya, ya + W) for k in ix]
        ix, loc = [k for k, c in zip(ix, loc) if c], [c for c in loc if c]
        at = {k: i for i, k in enumerate(ix)}
        pts = [N.sampled(c) for c in loc]
        if T is not None:
            zc, G = T.w[ya]
            PD = T.prep(ya, loc)
            keys = list(PD)
            X = [PD[k] for k in keys]
            if X and G:
                pa, pb = MU.shares(X, G)
                F = MU.fscore(pa, pb)
                F[F < M.PAIR_F_MIN] = 0
                s0, pairs, miss, spur, rr, cc = MU.assign(F, len(G), len(X))
                D, mate = pairs + .5 * (miss + spur), dict(zip(rr.tolist(), cc.tolist()))
            else:
                s0, D, mate = 0., 1., {}
            nr = {}
        for c in cs:
            if c["slot"] not in at:
                continue
            i = at[c["slot"]]
            u, v = max(c["u"], ya), min(c["v"], ya + W)
            p = pts[i]
            m = (p[:, 1] >= u - .5) & (p[:, 1] <= v + .5)
            if m.sum() < 20:
                continue
            q = p[m]
            f = dict(id=wid, ya=ya, **c, uw=u, vw=v, rows=v - u, share=float(m.mean()), np=len(loc), **info[c["slot"]])
            oth = [pts[k] for k in range(len(pts)) if k != i and len(pts[k])]
            dn = cKDTree(np.concatenate(oth)).query(q[::4], distance_upper_bound=30)[0] if oth else np.full(1, 30.)
            f["dn"], f["dn3"] = float(np.minimum(dn, 30).mean()), float((dn <= 3).mean())
            f["pm"], f["pmc"], f["cm"], f["cmc"] = pm.mean(q), pm.mean(p), Z.curve(q), Z.curve(p)
            f["pz"] = float(Z.at(Z.section((u + v) / 2)[3][0], q[:, 0]).mean())
            if T is not None:
                f["nwin"], f["gain"], f["has"] = len(T.w), np.nan, np.nan
                if i in PD:
                    j = keys.index(i)
                    A = X[j].pts
                    ma = (A[:, 1] >= u - .5) & (A[:, 1] <= v + .5)
                    left = len(A) - ma.sum()
                    if j in mate:
                        g = G[mate[j]]
                        if j not in nr:
                            nr[j] = (g.tree.query(A)[0] <= M.TAU, X[j].tree.query(g.pts)[0] <= M.TAU)
                        na, nb = nr[j]
                        mb = (g.pts[:, 1] >= u - .5) & (g.pts[:, 1] <= v + .5)
                        a1, b1 = (na & ~ma).sum() / max(left, 1), (nb & ~mb).mean()
                        f1 = 2 * a1 * b1 / max(a1 + b1, 1e-9) if left >= M.MIN_LEN else 0.
                        f["gain"] = ((f1 if f1 >= M.PAIR_F_MIN else 0.) - F[j, mate[j]]) / D
                        f["has"] = float(len(np.unique(np.rint(g.pts[mb, 1]))) / max(v - u, 1))
                    elif left < M.MIN_LEN:                                        # an unpaired piece that vanishes
                        f["gain"] = T.score(ya, [x for k, x in enumerate(X) if k != j]) - s0
                    else:
                        f["gain"] = 0.
                    f["gain"] /= len(T.w)
            out.append(f)
    return out


def cmd_cands(a):
    test = a.set == "test"
    sub = ZC.read(a.name, a.root, test)
    sol = None if test else pd.read_csv(f"{MAIN}/train_curves_b12.csv", dtype={"id": str}).set_index("id")
    bad = sum(len(parse(c)) != len(json.loads(c)) for c in sub.curves)
    assert not bad, f"{bad} wells with empty curves: curve numbers would shift"
    zips = sorted(glob.glob(f"{TEST}/probs_test_*.zip") if test else glob.glob(f"{FULL}/probs_*.zip"))
    items = [(w, c, None if test else sol.curves[w], None if test else sol.zone[w], a.zip, "v1", "test" if test else "b12", zips) for w, c in zip(sub.id, sub.curves)]
    items.sort(key=lambda q: -len(q[1]))
    with Pool(a.jobs) as p:
        D = pd.DataFrame([x for r in p.imap_unordered(job, items, chunksize=1) for x in r])
    modes = pd.read_csv(f"{MAIN}/test_modes.csv", dtype={"id": str}).set_index("id").iloc[:, 0] if test else None
    D["mode"] = D.id.map(modes) if test else MU.modes_of(D.id.values)
    D["file"], D["root"] = a.name, a.root
    os.makedirs(WD, exist_ok=True)
    D.to_parquet(f"{WD}/{a.out}.parquet")
    print(f"== {a.name}: {len(D)} stretches in {D.id.nunique()} wells")
    if not test:
        g = D.gain.fillna(0) / 415 * 1e6
        print(f"gains > 0: {(g > 0).sum()} {g.clip(lower=0).sum():+.0f}e-6, < 0: {(g < 0).sum()} {g.clip(upper=0).sum():+.0f}e-6")
        for t in (.3, .6):
            for q in (.4, .5, .6, .7, .8, .9):
                m = (D.P >= q) & (D.t == t)
                print(f"   runs >= {t}, mean P >= {q}: {m.sum()}, annotation absent {(D.has[m & D.has.notna()] < .2).mean():.2f}, gain {g[m].sum():+.0f} (wins {g[m].clip(lower=0).sum():+.0f}, losses {g[m].clip(upper=0).sum():+.0f})")


MONO = {"P": 1, "Pmin": 1, "Pmax": 1, "Pout": 0, "cP": 1, "cS": 1, "cn": 0, "run": 0, "rows": 0, "share": -1, "xs": 0, "xc": 0, "start": 0, "end": 0, "dn": 0, "dn3": 0, "pm": -1, "cm": -1, "pz": 0,
        "np": 0, "crows": 0, "t": 0, "wP": 1, "wS": 1}


def load(tags):
    D = pd.concat([pd.read_parquet(f"{WD}/{t}.parquet").assign(tag=t) for t in tags], ignore_index=True)
    g = D.drop_duplicates(["tag", "id", "slot"]).groupby(["tag", "id"])
    w = pd.DataFrame(dict(wP=g.cP.mean(), wS=g.cS.mean())).reset_index()
    return D.merge(w, on=["tag", "id"], how="left")


def fit_predict(tr, te, seeds=1, seed0=0, cap=.004):
    from sklearn.ensemble import HistGradientBoostingClassifier
    u = tr.gain.notna() & (tr.gain.abs() > 1e-9)
    y, w = (tr.gain[u] > 0).astype(int), np.minimum(tr.gain.abs()[u], cap)
    w, fs, p = (w / w.mean()).values, list(MONO), np.zeros(len(te))
    for s in range(seeds):
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, max_leaf_nodes=12, min_samples_leaf=80, l2_regularization=10., max_features=.6,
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


def choose(D, thr):
    """p >= thr; of overlapping stretches of a curve in a window the better one."""
    out, seen = [], {}
    for r in D[D.p >= thr].sort_values("p", ascending=False).itertuples():
        q = seen.setdefault((r.id, r.ya, r.slot), [])
        if all(r.vw < u or r.uw > v for u, v in q):
            q.append((r.uw, r.vw))
            out.append(r.Index)
    return D.loc[out]


def cut_job(item):
    wid, cell, rows = item
    js, C = json.loads(cell), parse(cell)
    assert len(js) == len(C)
    for k, R in rows.items():
        c = C[k]
        for u, v in R:
            c = N.clip(c, -N.BIG, u - .5) + N.clip(c, v + .5, N.BIG)
        flat = []
        for p in c:
            if len(p) > 1:
                flat += ([None] if flat else []) + [[round(float(x), 2), round(float(y), 2)] for x, y in p]
        js[k] = flat
    return wid, json.dumps([c for c in js if c], separators=(",", ":"))


def write_back(sub, K, jobs):
    by = {w: {int(k): d[["uw", "vw"]].values.tolist() for k, d in v.groupby("slot")} for w, v in K.groupby("id")}
    with Pool(jobs) as p:
        new = dict(p.map(cut_job, [(w, c, by[w]) for w, c in zip(sub.id, sub.curves) if w in by], chunksize=1))
    return sub.assign(curves=[new.get(w, c) for w, c in zip(sub.id, sub.curves)])


def verdict(name, per, base, mode, lock):
    """b12 / test-mix on all wells, search wells, lock-box, and without the five best wells."""
    N.S.report(name, per, base, mode)
    k = per.index.isin(lock)
    N.S.report("      search wells", per[~k], base[~k], mode)
    N.S.report("      lock-box", per[k], base[k], mode)
    b = (per - base).sort_values().index[:-5]
    N.S.report("      without the 5 best wells", per[b], base[b], mode)


def cmd_fit(a):
    D = load(a.tags)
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
            k = choose(x, q)
            s = write_back(sub, k, a.jobs)
            verdict(f"{t} ({a.on or x.file.iloc[0]}): holes p >= {q}: {len(k)} in {k.id.nunique()} wells", MU.score_b12(s), base, mode, lock)
            if a.save and t == a.tags[0] and q == a.thr[0]:
                MU.write_sub(s, f"{MAIN}/eval/{a.save}/submission.csv.zip")


def cmd_test(a):
    D, T = load(a.tags), load([a.tcands])
    T["p"] = fit_predict(D, T, seeds=6)
    k = choose(T, a.thr[0])
    name = a.on or T.file.iloc[0]
    sub = ZC.read(name, T.root.iloc[0], True)
    s = write_back(sub, k, a.jobs)
    MU.write_sub(s, f"{MAIN}/subs/{a.out}/submission.csv.zip")
    T.to_parquet(f"{MAIN}/subs/{a.out}/holes.parquet")
    print(f"== {name} -> subs/{a.out}: {len(k)} of {len(T)} stretches cut in {k.id.nunique()} wells; cells changed {(s.curves.values != sub.curves.values).sum()}; empty {(s.curves == '[]').sum()}")
    print("   by mode:", k.groupby("mode").id.nunique().to_dict(), "of wells", T.groupby("mode").id.nunique().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cands", "fit", "test"])
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--root", default=MAIN)
    ap.add_argument("--set", default="b12")
    ap.add_argument("--zip")
    ap.add_argument("--out")
    ap.add_argument("--save")
    ap.add_argument("--on")
    ap.add_argument("--tcands")
    ap.add_argument("--thr", type=float, nargs="+", default=[.5])
    ap.add_argument("--score", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=48)
    a = ap.parse_args()
    a.name = a.tags[0]
    {"cands": cmd_cands, "fit": cmd_fit, "test": cmd_test}[a.cmd](a)
