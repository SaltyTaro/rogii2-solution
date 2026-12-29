"""Gates for secwin.py: which candidate boundaries to cut at, which operations to carry out. Label = the measured change
of the window score (weight |gain|); mean of extra trees and a small boosted model over several partitions / seeds.

  python experiments/secwin_fit.py ops  OPS_TAG [more tags]               OOF report of the operations gate
  python experiments/secwin_fit.py b12 --net v1                           whole stage on b12, out of fold, official score
  python experiments/secwin_fit.py test --net v1 --name SUB --out NEW     the stage fitted on b12, applied to a test file
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multiplicity as MU  # noqa: E402
import secwin as N  # noqa: E402
from multiplicity import MAIN  # noqa: E402

WIN = f"{MAIN}/secdet/win"
OF = ["rows", "nN", "nS", "nSe", "npair", "n", "cov", "inv", "sup", "ns", "ncand", "span", "xspan", "n0", "one", "part", "crossed", "reaches", "far", "near_b",
      "up", "surplus", "unp", "unpS", "nb", "pb", "is_ext", "is_copy", "is_swap", "is_drop", "dens", "qn", "qs", "qm", "qx", "pn", "ps", "p0", "dp"]


def op_frame(x):
    x = x.copy()
    for c in ("cov", "inv", "sup", "ns", "ncand", "n0", "one", "part", "crossed", "reaches", "far", "near_b", "qn", "qs", "qm", "qx", "pn", "ps", "p0"):
        if c not in x:
            x[c] = np.nan
    x["up"] = (x.side == "up").astype(int)
    x["surplus"], x["unp"], x["unpS"] = x.nSe - x.nN, x.nN - x.npair, x.nSe - x.npair
    for o in ("ext", "copy", "swap", "drop"):
        x[f"is_{o}"] = (x.op == o).astype(int)
    x["dens"] = x.n / x.span.clip(lower=1)
    x["dp"] = x.ps - x.p0
    return x


def models(seed):
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    return (ExtraTreesClassifier(400, min_samples_leaf=3, max_features=.5, random_state=seed, n_jobs=8),
            HistGradientBoostingClassifier(max_iter=120, learning_rate=.05, max_leaf_nodes=7, min_samples_leaf=15, l2_regularization=5., max_features=.5, random_state=seed))


def fit_predict(tr, te, F, seeds=1, cap=.02, seed0=0):
    u = tr.gain.abs() > 1e-9
    y, w = (tr.gain[u] > 0).astype(int), np.minimum(tr.gain.abs()[u], cap)
    w = (w / w.mean()).values
    X, Z = tr.loc[u, F].fillna(-1.), te[F].fillna(-1.)
    p = np.zeros(len(te))
    if y.nunique() < 2:
        return p + float(y.mean() if len(y) else 0.)
    for s in range(seeds):
        for m in models(seed0 + s):
            p += m.fit(X, y, sample_weight=w).predict_proba(Z)[:, 1] / (2 * seeds)
    return p


def oof(R, F, parts=4, groups=None):
    """Out-of-fold probabilities, folds by well, separately per group of rows (a group = one kind of operation)."""
    R = R.reset_index(drop=True)
    g = np.zeros(len(R), int) if groups is None else groups
    p = np.zeros(len(R))
    for s in range(parts):
        f = MU.folds_of(R.id.values, 5, s)
        for k in range(5):
            for q in np.unique(g):
                tr, te = (f != k) & (g == q), (f == k) & (g == q)
                if te.any():
                    p[te] += fit_predict(R[tr], R[te], F, seed0=s) / parts
    return p


def op_groups(x):
    return np.where(x.op.isin(["ext", "copy"]), 0, np.where(x.op == "swap", 1, 2))


def table(x, p, n=415):
    for nm, m in (("ext", x.op == "ext"), ("copy", x.op == "copy"), ("swap", x.op == "swap"), ("drop", x.op == "drop"), ("all", x.op != "")):
        g = x.gain[m]
        print(f"   {nm}: {m.sum()} ops, oracle {g.clip(lower=0).sum() / n * 1e6:+.0f}e-6 | " + " | ".join(
            f"p>={t}: {int((m & (p >= t)).sum())} {x.gain[m & (p >= t)].sum() / n * 1e6:+.0f}" for t in (.3, .4, .5, .6, .7, .8)))


def cmd_ops(a):
    R = pd.concat([pd.read_parquet(f"{WIN}/ops_{t}.parquet").assign(src=t) for t in a.tags], ignore_index=True)
    x = op_frame(R)
    p = oof(x, OF, groups=op_groups(x))
    for t in a.tags:
        print(t)
        table(x[x.src == t], p[(x.src == t).values])


FILES = dict(c=("/data/rogii", "rtb4-emb-g"), g=("/data/rogii_f", "sx-x9-p14gr9"), r=("/data/rogii_f", "rt1fc-bf"), m=("/data/rogii", "sx-x9-p14mr9"))


def b12_file(t):
    root, name = FILES[t]
    return pd.read_csv(f"{root}/eval/{name}/submission.csv.zip", dtype={"id": str})


def cmd_b12(a):
    """Cut gate and operations gate out of fold on b12, official score of the first file (c = the crop final, the
    analogue of the submitted file); the other files of the same wells only add training rows."""
    sol = pd.read_csv(f"{MAIN}/train_curves_b12.csv", dtype={"id": str}).set_index("id")
    pool = MU.read_sub("v4-pool14m", "b12").set_index("id").curves
    C = pd.concat([pd.read_parquet(f"{WIN}/cands_{a.net}_{t}.parquet").assign(src=t) for t in a.files], ignore_index=True)
    C = C[C.inz == 1].reset_index(drop=True)
    C["p"] = oof(C, N.CF)
    n = len(sol)
    for t in a.files[:1]:
        x = C[C.src == t]
        print(f"cut gate, file {t}: {len(x)} candidates, oracle {x.gain.clip(lower=0).sum() / n * 1e6:+.0f}e-6")
        for col in ("p", "pb"):
            print(f"   {col}: " + " | ".join(f">={q}: {(x[col] >= q).sum()} {x.gain[x[col] >= q].sum() / n * 1e6:+.0f}" for q in (.2, .3, .4, .5, .6, .7, .8, .9)))
    C.to_parquet(f"{WIN}/coof_{a.net}.parquet")
    B = {t: N.accepted(C[C.src == t], a.thr) for t in a.files}
    Q = N.aux("b12", {w: r for t in a.files for w, r in B[t].items()})
    O = pd.concat([N.run_ops(b12_file(t), pool, B[t], sol, a.jobs, Q).assign(src=t) for t in a.files], ignore_index=True)
    O["p"] = oof(op_frame(O), OF, groups=op_groups(O))
    O.to_parquet(f"{WIN}/oof_{a.net}.parquet")
    x = O[O.src == a.files[0]]
    table(x, x.p.values)
    lock = set(open(f"{MAIN}/rounds/lockbox-v4-pool8.txt").read().split())
    for t in a.files[:a.score]:
        sub = b12_file(t)
        base = MU.score_b12(sub)
        mode = pd.Series(MU.modes_of(base.index), index=base.index)
        o = O[O.src == t]
        for nm, k in (("cuts only", o[:0]), *((f"cuts + operations p >= {q}", o[o.p >= q]) for q in a.othr)):
            s, c = N.write_back(sub, pool, B[t], k, a.jobs)
            per = MU.score_b12(s)
            N.S.report(f"{FILES[t][1]}: {nm} {c}", per, base, mode)
            N.S.report("      lock-box", per[per.index.isin(lock)], base[base.index.isin(lock)], mode)
            if a.out and t == a.files[0] and nm.endswith(f"{a.othr[0]}"):
                MU.write_sub(s, f"{MAIN}/eval/{a.out}/submission.csv.zip")


def cmd_score(a):
    """Official score of the stage from the saved out-of-fold gates (no refit): cut thresholds x operation thresholds."""
    C, O = pd.read_parquet(f"{WIN}/coof_{a.net}.parquet"), pd.read_parquet(f"{WIN}/oof_{a.net}.parquet")
    pool = MU.read_sub("v4-pool14m", "b12").set_index("id").curves
    lock = set(open(f"{MAIN}/rounds/lockbox-v4-pool8.txt").read().split())
    for t in a.files[:a.score]:
        sub = b12_file(t)
        base = MU.score_b12(sub)
        mode = pd.Series(MU.modes_of(base.index), index=base.index)
        B = N.accepted(C[C.src == t], a.thr)
        o = O[O.src == t]
        for q in a.othr:
            k = o[o.p >= q]
            s, c = N.write_back(sub, pool, B, k, a.jobs)
            per = MU.score_b12(s)
            pred = (C[(C.src == t) & (C.p >= a.thr)].gain.sum() + k.gain.sum()) / len(per) * 1e6
            N.S.report(f"{FILES[t][1]}: operations p >= {q} {c}, predicted {pred:+.0f}e-6", per, base, mode)
            N.S.report("      lock-box", per[per.index.isin(lock)], base[base.index.isin(lock)], mode)
            if a.out and q == a.othr[0] and t == a.files[0]:
                MU.write_sub(s, f"{MAIN}/eval/{a.out}/submission.csv.zip")


def cmd_test(a):
    """Both gates fitted on every b12 row, applied to a test file."""
    C = pd.read_parquet(f"{WIN}/coof_{a.net}.parquet")
    O = pd.read_parquet(f"{WIN}/oof_{a.net}.parquet")
    T = pd.read_parquet(f"{WIN}/cands_{a.net}_{a.cands}.parquet")
    T["p"] = fit_predict(C, T, N.CF, seeds=4)
    B = N.accepted(T, a.thr)
    print(f"cuts: {(T.p >= a.thr).sum()} in {len(B)} of 1000 wells (b12, in zone, out of fold: {(C[C.src == 'c'].p >= a.thr).sum()} in {C[(C.src == 'c') & (C.p >= a.thr)].id.nunique()} of 415)")
    sub = MU.read_sub(a.name, "test")
    pool = pd.read_csv(f"{MAIN}/subs/{a.pool}/submission.csv.zip", dtype={"id": str}).set_index("id").curves
    pool = pool[pool.index.isin(B)]
    Q = N.aux("test", B)
    X = N.run_ops(sub, pool, B, None, a.jobs, Q)
    f, g, h = op_frame(X), op_groups(X), op_groups(O)
    X["p"] = 0.0
    for q in (0, 1, 2):
        X.loc[g == q, "p"] = fit_predict(op_frame(O)[h == q], f[g == q], OF, seeds=4)
    k = X[X.p >= a.othr[0]]
    o = O[O.src == "c"]
    for op in ("ext", "copy", "swap", "drop"):
        print(f"   {op}: test {(k.op == op).sum()} of {(X.op == op).sum()} ({(k.op == op).sum() / max((X.op == op).sum(), 1):.2f}); b12 {((o.op == op) & (o.p >= a.othr[0])).sum()} of {(o.op == op).sum()}")
    s, c = N.write_back(sub, pool, B, k, a.jobs)
    MU.write_sub(s, f"{MAIN}/subs/{a.out}/submission.csv.zip")
    T.to_parquet(f"{MAIN}/subs/{a.out}/cands.parquet")
    X.to_parquet(f"{MAIN}/subs/{a.out}/ops.parquet")
    import json
    m = [sum(len(json.loads(v)) for v in q.curves) for q in (sub, s)]
    print(f"== {a.name} -> subs/{a.out}: {c}; cells changed {(s.curves.values != sub.curves.values).sum()}; curves {m[0]} -> {m[1]}; max per well {max(len(json.loads(v)) for v in s.curves)}; empty {(s.curves == '[]').sum()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ops", "b12", "score", "test"])
    ap.add_argument("tags", nargs="*")
    ap.add_argument("--net", default="v1")
    ap.add_argument("--files", nargs="+", default=["c", "g", "r", "m"])
    ap.add_argument("--score", type=int, default=1)
    ap.add_argument("--thr", type=float, default=.5)
    ap.add_argument("--othr", type=float, nargs="+", default=[.5])
    ap.add_argument("--name")
    ap.add_argument("--cands", default="test")
    ap.add_argument("--pool", default="v4-pool14x")
    ap.add_argument("--out")
    ap.add_argument("--jobs", type=int, default=56)
    a = ap.parse_args()
    {"ops": cmd_ops, "b12": cmd_b12, "score": cmd_score, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
