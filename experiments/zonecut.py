"""Curves that stray into the scored strip of a neighbouring track (2026-12-15).

The metric scores the tracks an annotator worked in, each with 25 px on both sides. A curve of an unannotated track
that runs inside that strip (bundles at the edge of their track, spikes) counts as a whole extra curve: 0.0058 of b12,
0.0081 at the test mix (linear), +0.0038 / +0.0035 if the zone were known. The zone network (kernels/zonenet) gives the
edges of the strips and P(track annotated). Here: proposed cuts (a piece loses its samples on the far side of an edge,
inside one 1,600-row window), their measured gain on b12, a gate, the writer.

  python experiments/zonecut.py cands NAME [--root DIR] [--set test] --net v1 --out TAG
  python experiments/zonecut.py fit TAG [TAG ...] [--thr .5] [--score K] [--save NAME]       out of fold on b12; the first
                                                                  K tags are scored officially (TAG's file and root are
                                                                  kept in its parquet)
  python experiments/zonecut.py test TAG ... --tcands TTAG --out NEW [--thr .5]              fitted on all b12 rows
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multiplicity as MU  # noqa: E402
import secwin as N  # noqa: E402
from multiplicity import M, MAIN, W, parse  # noqa: E402

ZD = f"{MAIN}/zonenet"
CUT = 2.0                      # px kept clear of the predicted edge
MINL = int(M.MIN_LEN)


# ------------------------------------------------------------------------------------------------------------- maps
class Zone:
    """Network output of one scan, averaged per section (rows between the detected section boundaries) and per window."""
    def __init__(self, wid, net, tag, thr=.5):
        a = np.load(f"{ZD}/pred_{net}/zone_{tag}/{wid}.npz")
        self.z, self.e, self.c = a["zone"].astype(np.float32) / 255, np.stack([a["left"], a["right"]]).astype(np.float32) / 255, a["curve"]
        self.H, self.W = int(a["H"]), int(a["W"])
        f = f"{MAIN}/secdet/net_v1_{tag}/{wid}.npz"
        r = [p["r"] for p in N.net_peaks(np.load(f), thr)] if os.path.exists(f) else []
        self.sec = [0.0] + [float(v) for v in r] + [float(self.H)]
        self.cache = {}

    def mean(self, a, b):
        """(zone, left, right) averaged over the blocks of the rows a..b, weighted by overlap."""
        k = np.arange(self.z.shape[0])
        w = np.clip(np.minimum(b, (k + 1) * 256) - np.maximum(a, k * 256), 0, None).astype(np.float32)
        w[w < 64] = 0 if (w >= 64).any() else w[w < 64]
        s = max(w.sum(), 1e-6)
        i = np.flatnonzero(w)
        if not len(i):
            i = np.array([min(int(a // 256), len(k) - 1)])
            w[i], s = 1, 1
        q = w[i] / s
        return np.tensordot(q, self.z[i], 1), np.tensordot(q, self.e[0, i], 1), np.tensordot(q, self.e[1, i], 1)

    def section(self, y):
        """(index, first row, last row, means) of the section holding row y."""
        i = int(np.clip(np.searchsorted(self.sec, y, side="right") - 1, 0, len(self.sec) - 2))
        if i not in self.cache:
            a, b = self.sec[i], self.sec[i + 1]
            m = self.mean(a, b)
            self.cache[i] = (i, a, b, m, [self.edges(m[1]), self.edges(m[2])])
        return self.cache[i]

    @staticmethod
    def edges(h, thr=.06, sep=7):
        """Edge positions (px) of a mean heat map: [(x, P)], P = mass of the peak's neighbourhood."""
        out = []
        for k, v in N.peaks(h, thr, sep):
            lo, hi = max(k - 3, 0), min(k + 4, len(h))
            w = h[lo:hi] ** 2
            out.append((float((w * (np.arange(lo, hi) + .5)).sum() / w.sum() * 2), float(v), float(h[lo:hi].sum())))
        return out

    def at(self, m, x):
        return m[np.clip((np.asarray(x) / 2).astype(int), 0, len(m) - 1)]

    def curve(self, p):
        if not len(p):
            return -1.0
        y, x = np.clip((p[:, 1] / 16).astype(int), 0, self.c.shape[0] - 1), np.clip((p[:, 0] / 4).astype(int), 0, self.c.shape[1] - 1)
        return float(self.c[y, x].mean() / 255)


# ------------------------------------------------------------------------------------------------------------- cuts
def xclip(parts, x, side):
    """The parts on the near side of a vertical line: side 0 (the neighbour's LEFT edge): keep x' <= x - CUT; side 1 (its
    right edge): keep x' >= x + CUT."""
    lo, hi = (-N.BIG, x - CUT) if side == 0 else (x + CUT, N.BIG)
    return [q[:, ::-1] for p in parts for q in N.clip_part(p[:, ::-1], lo, hi)]


def runs(mask):
    e = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return e[1::2] - e[::2]


def window_cands(curves, Z, ya):
    """Proposed cuts of one window. curves: clipped near the window."""
    out = []
    rows = [ya] + [r for r in Z.sec[1:-1] if ya + 20 < r < ya + W - 20] + [ya + W]
    for a, b in zip(rows[:-1], rows[1:]):
        b = min(b, Z.H)
        if b - a < 60:
            continue
        si, sa, sb, sm, se = Z.section((a + b) / 2)
        wm = Z.mean(a, b)
        P = []
        for k, c in enumerate(curves):
            q = N.clip(c, a + (0 if a == ya else .5), b - (0 if b == ya + W else .5))
            p = N.sampled(q)
            if len(p) >= 20:
                P.append((k, q, p))
        for side in (0, 1):
            for j, (x, pk, mass) in enumerate(se[side]):
                opp = se[1 - side]                                                    # the other edge of the same rectangle
                beyond = [v for v in opp if (v[0] > x + 60 if side == 0 else v[0] < x - 60)]
                far_end = (min(v[0] for v in beyond) if side == 0 else max(v[0] for v in beyond)) if beyond else (x + 400 if side == 0 else x - 400)
                own = [v[1] for v in opp if abs(v[0] - (x + 50 if side == 0 else x - 50)) <= 9]      # the home track's own edge
                inner = np.arange(min(x, far_end) + 30, max(x, far_end) - 29, 2.)
                outer = np.arange(x - 200, x - 8, 2.) if side == 0 else np.arange(x + 10, x + 202, 2.)
                outer = outer[(outer > 4) & (outer < Z.W - 4)]
                fe = dict(x=x, side=side, pe=pk, mass=mass, pew=float(Z.at(wm[1 + side], np.arange(x - 5, x + 6, 2.)).max()), own=max(own, default=0.0),
                          pb=float(Z.at(sm[0], inner).mean()) if len(inner) else 0.0, pbw=float(Z.at(wm[0], inner).mean()) if len(inner) else 0.0,
                          pbm=float(np.median(Z.at(sm[0], inner))) if len(inner) else 0.0,
                          po=float(Z.at(sm[0], outer).mean()) if len(outer) else 0.0, wid=abs(far_end - x), secrows=sb - sa, rows=b - a, nP=len(P), sec=si)
                got = []
                for k, q, p in P:
                    d = (p[:, 0] - x) if side == 0 else (x - p[:, 0])
                    far = d >= -CUT
                    nf = int(far.sum())
                    if nf < 20:
                        continue
                    dq = np.quantile(d[far], [.1, .5, .9])
                    if nf > .65 * len(p) and dq[2] > 32:
                        continue                                                      # it lives in the neighbour track itself
                    R = runs(far & (np.r_[True, np.hypot(*np.diff(p, axis=0).T) < 3]))
                    if R.max(initial=0) < 25:
                        continue
                    near = p[~far]
                    hn = near[d[~far] < -8]
                    got.append(dict(ya=ya, a=float(a), b=float(b), slot=k, n=len(p), nf=nf, r=nf / len(p), n50=int(R[R >= MINL].sum()), rmax=int(R.max()),
                                    nr=int((R >= MINL).sum()), dq1=float(dq[0]), dq5=float(dq[1]), dq9=float(dq[2]), dmax=float(d.max()),
                                    dnear=float(np.median(d[~far])) if len(near) else 0.0,
                                    pa=float(Z.at(sm[0], hn[:, 0]).mean()) if len(hn) >= 10 else -1.0,
                                    paw=float(Z.at(wm[0], hn[:, 0]).mean()) if len(hn) >= 10 else -1.0,
                                    cn=Z.curve(near), cf=Z.curve(p[far]), xm=float(np.median(p[:, 0])), xsd=float(p[:, 0].std()), **fe))
                for g in got:
                    g["ncut"] = len(got)
                    out.append(g)
    return out


def piece_after(q_window, a, b, x, side, full_a, full_b):
    """A curve's parts inside one window after a cut in the rows a..b."""
    out = []
    if a > full_a:
        out += N.clip(q_window, full_a, a)
    out += xclip(N.clip(q_window, a, b), x, side)
    if b < full_b:
        out += N.clip(q_window, b, full_b)
    return out


JOB = {}


def cands_job(item):
    wid, cell, gt, zone, net, tag = item
    if not isinstance(cell, str) or not os.path.exists(f"{ZD}/pred_{net}/zone_{tag}/{wid}.npz"):
        return []
    curves = parse(cell)
    if not curves:
        return []
    Z = Zone(wid, net, tag)
    ys = [(min(p[:, 1].min() for p in c), max(p[:, 1].max() for p in c)) for c in curves]
    T = N.Truth(gt, zone) if isinstance(gt, str) else None
    out = []
    yas = sorted(T.w) if T else range(0, int(max(y for _, y in ys)) + 1, W)
    for ya in yas:
        idx = [k for k, (u, v) in enumerate(ys) if v >= ya and u <= ya + W]
        loc = [N.clip(curves[k], ya, ya + W) for k in idx]
        idx = [k for k, c in zip(idx, loc) if c]
        loc = [c for c in loc if c]
        if not loc:
            continue
        C = window_cands(loc, Z, ya)
        if T and C:
            base = T.prep(ya, loc)
            s0 = T.score(ya, list(base.values()))
            for g in C:
                new = T.prep(ya, [piece_after(loc[g["slot"]], g["a"], g["b"], g["x"], g["side"], ya, ya + W)])
                g["gain"] = (T.score(ya, [v for k, v in base.items() if k != g["slot"]] + list(new.values())) - s0) / len(T.w)
                g["nwin"] = len(T.w)
        for g in C:
            g["id"], g["slot"] = wid, idx[g["slot"]]
            out.append(g)
    return out


def read(name, root, test):
    return pd.read_csv(f"{root}/{'subs' if test else 'eval'}/{name}/submission.csv.zip", dtype={"id": str})


def cmd_cands(a):
    test = a.set == "test"
    tag = "test" if test else "b12"
    sub = read(a.name, a.root, test)
    sol = None if test else pd.read_csv(f"{MAIN}/train_curves_b12.csv", dtype={"id": str}).set_index("id")
    items = [(w, c, None if test else sol.curves[w], None if test else sol.zone[w], a.net, tag) for w, c in zip(sub.id, sub.curves)]
    items.sort(key=lambda q: -len(q[1]) if isinstance(q[1], str) else 0)
    with Pool(a.jobs) as p:
        D = pd.DataFrame([x for r in p.map(cands_job, items, chunksize=1) for x in r])
    modes = pd.read_csv(f"{MAIN}/test_modes.csv", dtype={"id": str}).set_index("id").iloc[:, 0] if test else None
    D["mode"] = D.id.map(modes) if test else MU.modes_of(D.id.values)
    D["file"], D["root"] = a.name, a.root
    os.makedirs(f"{ZD}/cut", exist_ok=True)
    D.to_parquet(f"{ZD}/cut/{a.out}.parquet")
    print(f"== {a.name}: {len(D)} proposed cuts in {D.id.nunique()} wells, {D.groupby(['id', 'ya']).ngroups} windows")
    if not test:
        g = D.gain / 415 * 1e6
        print(f"gain > 0: {(g > 1e-3).sum()} cuts {g.clip(lower=0).sum():+.0f}e-6, < 0: {(g < -1e-3).sum()} cuts {g.clip(upper=0).sum():+.0f}e-6, all {g.sum():+.0f}e-6")


MONO = {"h": -1, "hw": -1, "own": -1, "r": -1, "pb": 1, "pbw": 1, "pe": 1, "pew": 1, "cn": 0, "cf": 0, "dq9": 0, "nP": -1}
F = list(MONO)


def frame(D):
    # shorter runs are dropped by the metric anyway; a piece without a part in a home track (pa = -1) is usually a curve of the
    # scored track itself, pinned on its border line (25-30 px past the edge): 131 such cuts cost 0.0003 on b12
    D = D[(D.n50 >= MINL) & (D.pa >= 0)].copy()
    D["h"], D["hw"] = D.pa, D.paw.where(D.paw >= 0, D.pa)
    return D


def fit_predict(tr, te, seeds=1, seed0=0, cap=.01):
    from sklearn.ensemble import HistGradientBoostingClassifier
    u = tr.gain.abs() > 1e-9
    y, w = (tr.gain[u] > 0).astype(int), np.minimum(tr.gain.abs()[u], cap)
    w = (w / w.mean()).values
    p = np.zeros(len(te))
    for s in range(seeds):
        m = HistGradientBoostingClassifier(max_iter=120, learning_rate=.05, max_leaf_nodes=6, min_samples_leaf=150, l2_regularization=20.,
                                           monotonic_cst=[MONO[c] for c in F], random_state=seed0 + s)
        p += m.fit(tr.loc[u, F], y, sample_weight=w).predict_proba(te[F])[:, 1] / seeds
    return p


def oof(D, parts=4):
    p = np.zeros(len(D))
    for s in range(parts):
        f = MU.folds_of(D.id.values, 5, s)
        for k in range(5):
            if (f == k).any():
                p[f == k] += fit_predict(D[f != k], D[f == k], seed0=s) / parts
    return p


def apply_job(item):
    wid, cell, cuts = item
    curves = parse(cell)
    touched = {}
    for g in cuts:
        touched.setdefault(g["slot"], []).append(g)
    cell = json.loads(cell)
    for k, gs in touched.items():
        c = curves[k]
        for ya in sorted({g["ya"] for g in gs}):
            inner = N.clip(c, ya, ya + W)
            for g in gs:
                if g["ya"] == ya:
                    inner = piece_after(inner, g["a"], g["b"], g["x"], g["side"], ya, ya + W)
            inner = [p for p in inner if len(p) > 1]
            c = N.clip(c, -N.BIG, ya) + inner + N.clip(c, ya + W, N.BIG)
        flat = []
        for p in sorted([p for p in c if len(p) > 1 and np.abs(np.diff(p, axis=0)).sum() > 0], key=lambda q: q[:, 1].min()):
            if flat:
                flat.append(None)
            flat += [[round(float(u), 2), round(float(v), 2)] for u, v in p]
        cell[k] = flat
    return wid, json.dumps([c for c in cell if c], separators=(",", ":"))


def write_back(sub, D, jobs):
    """Carry out the cuts D (rows with id, slot, ya, a, b, x, side) in a submission frame."""
    by = {w: v[["slot", "ya", "a", "b", "x", "side"]].to_dict("records") for w, v in D.groupby("id")}
    s = sub.copy()
    with Pool(jobs) as p:
        new = dict(p.map(apply_job, [(w, c, by[w]) for w, c in zip(sub.id, sub.curves) if w in by], chunksize=1))
    s["curves"] = [new.get(w, c) for w, c in zip(sub.id, sub.curves)]
    return s


def load(tags):
    return frame(pd.concat([pd.read_parquet(f"{ZD}/cut/{t}.parquet").assign(tag=t) for t in tags], ignore_index=True))


def cmd_fit(a):
    D = load(a.tags)
    D["p"] = oof(D)
    D.to_parquet(f"{ZD}/cut/oof_{a.save or 'last'}.parquet")
    for t in a.tags:
        x = D[D.tag == t]
        g = x.gain / 415 * 1e6
        print(f"{t}: oracle {g.clip(lower=0).sum():+.0f}e-6 | " + " | ".join(f"p>={q}: {(x.p >= q).sum()} {g[x.p >= q].sum():+.0f}" for q in (.3, .4, .5, .6, .7, .8, .9)))
    lock = set(open(f"{MAIN}/rounds/lockbox-v4-pool8.txt").read().split())
    for t in a.tags[:a.score]:
        x = D[D.tag == t]
        sub = read(x.file.iloc[0], x.root.iloc[0], False)
        base = MU.score_b12(sub)
        mode = pd.Series(MU.modes_of(base.index), index=base.index)
        for q in a.thr:
            s = write_back(sub, x[x.p >= q], a.jobs)
            per = MU.score_b12(s)
            N.S.report(f"{t} ({x.file.iloc[0]}): cuts p >= {q}: {(x.p >= q).sum()} in {x[x.p >= q].id.nunique()} wells", per, base, mode)
            N.S.report("      lock-box", per[per.index.isin(lock)], base[base.index.isin(lock)], mode)
            if a.save and t == a.tags[0] and q == a.thr[0]:
                MU.write_sub(s, f"{MAIN}/eval/{a.save}/submission.csv.zip")


def cmd_test(a):
    D, T = load(a.tags), load([a.tcands])
    T["p"] = fit_predict(D, T, seeds=4)
    k = T[T.p >= a.thr[0]]
    sub = read(T.file.iloc[0], T.root.iloc[0], True)
    s = write_back(sub, k, a.jobs)
    MU.write_sub(s, f"{MAIN}/subs/{a.out}/submission.csv.zip")
    T.to_parquet(f"{MAIN}/subs/{a.out}/zonecuts.parquet")
    print(f"== {T.file.iloc[0]} -> subs/{a.out}: {len(k)} of {len(T)} proposed cuts in {k.id.nunique()} wells, {k.groupby(['id', 'ya']).ngroups} windows; "
          f"cells changed {(s.curves.values != sub.curves.values).sum()}; empty {(s.curves == '[]').sum()}")
    print("   by mode:", k.groupby("mode").id.nunique().to_dict(), "of wells", T.groupby("mode").id.nunique().to_dict())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cands", "fit", "test"])
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--root", default=MAIN)
    ap.add_argument("--set", default="b12")
    ap.add_argument("--net", default="v1")
    ap.add_argument("--out")
    ap.add_argument("--save")
    ap.add_argument("--tcands")
    ap.add_argument("--thr", type=float, nargs="+", default=[.5])
    ap.add_argument("--score", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=56)
    a = ap.parse_args()
    a.name = a.tags[0]
    {"cands": cmd_cands, "fit": cmd_fit, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
