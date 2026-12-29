"""The U-Net v7 embeddings against the true curve identity on b12 (run on the VM).

  python experiments/embstats.py DIR [--batch b12] [--r 6] [--emb-q 24] [--limit N]

DIR holds the kernel's emb_<batch>_*.zip tables (runs of P >= 128 on even rows, one 8-d embedding per run, vals =
embedding * emb_q + 128). A run belongs to every GT curve within --r px of >= 25 % of its pixels (embsim.py's rule).
Printed, overall, by scan mode and by curves per well:
  * nearest-mean accuracy of single-curve runs per 1,024-row window (windows with >= 2 curves): comparable with the
    kernel's val_emb_acc and with embsim.py's simulated accuracy (noise sn=1 / drift sw=1 gave b12 0.80 with
    link.py method=group)
  * spread (run to its curve's window mean) and separation (between curve means of one window)
  * drift: a curve's mean in one window vs the next
  * pairs of single-curve runs dy rows apart and near in x (|dx| <= 2 + dy / 2, the reach of method=group): AUC of
    the distance for "same curve" and, per gate, the share of same-curve pairs farther apart (false splits) and of
    different-curve pairs closer (false merges): what grp_gate / grp_rgate / emb_gate decide
"""
import argparse
import glob
import io
import os
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from idoracle import gt_points  # noqa: E402

DATA = os.environ.get("ROGII_DATA", "/data/rogii")
TRAIN = f"{DATA}/kaggle_ds/train-zone"
DYS = (2, 8, 32, 128, 512)
GATES = (1.0, 1.5, 2.0, 3.0)
MAXPAIRS = 2000
A = None
ZIPS = {}


def read_emb(wid):
    for zp in ZIPS:
        z = ZIPS[zp] or zipfile.ZipFile(zp)
        ZIPS[zp] = z
        if f"{wid}.npz" in z.NameToInfo:
            d = np.load(io.BytesIO(z.read(f"{wid}.npz")))
            return d["y"].astype(np.int64), d["x0"].astype(np.int64), d["x1"].astype(np.int64), d["vals"]
    return None


def bucket(n):
    return "1" if n == 1 else "2" if n == 2 else "3-4" if n <= 4 else "5-8" if n <= 8 else "9-16" if n <= 16 else "17+"


def well(task):
    wid, x0, y0, gt, mode = task
    t = read_emb(wid)
    P, ids = gt_points(gt, x0, y0)
    if t is None or not len(t[0]) or not len(P):
        return None
    y, a, b, v = t
    e = (v.astype(np.float32) - 128.0) / A.emb_q
    n, C = len(y), int(ids.max()) + 1
    ln = b - a + 1
    run_of = np.repeat(np.arange(n), ln)
    xs = np.repeat(a, ln) + np.arange(ln.sum()) - np.repeat(np.cumsum(ln) - ln, ln)
    d, j = cKDTree(P).query(np.stack([xs, np.repeat(y, ln)], 1).astype(np.float64), k=1,
                            distance_upper_bound=A.r)
    hit = np.isfinite(d)
    cnt = np.zeros((n, C))
    np.add.at(cnt, (run_of[hit], ids[j[hit]]), 1)
    member = cnt >= 0.25 * ln[:, None]
    nm = member.sum(1)
    single = nm == 1
    lab = np.where(single, member.argmax(1), -1)
    out = dict(id=wid, mode=mode, bucket=bucket(C), runs=n, none=int((nm == 0).sum()), multi=int((nm >= 2).sum()),
               single=int(single.sum()), norm=float(np.linalg.norm(e, axis=1).mean()), hit=0, tot=0)
    rng = np.random.default_rng(abs(hash(wid)) % (2 ** 31))
    win = y // 1024
    spread, between, means = [], [], {}
    for w in np.unique(win[single]):
        s = single & (win == w)
        cs = np.unique(lab[s])
        mus = np.stack([e[s & (lab == c)].mean(0) for c in cs])
        for c, mu in zip(cs, mus):
            means[(int(c), int(w))] = mu
        own = np.linalg.norm(e[s] - mus[np.searchsorted(cs, lab[s])], axis=1)
        spread.append(rng.choice(own, min(len(own), 500), replace=False))
        if len(cs) >= 2:
            dd = ((e[s][:, None, :] - mus[None]) ** 2).sum(2)
            out["hit"] += int((cs[dd.argmin(1)] == lab[s]).sum())
            out["tot"] += int(s.sum())
            dm = np.sqrt(((mus[:, None] - mus[None]) ** 2).sum(2))
            between.append(dm[np.triu_indices(len(cs), 1)])
    drift = [float(np.linalg.norm(mu - means[(c, w + 1)])) for (c, w), mu in means.items() if (c, w + 1) in means]
    out["spread"] = np.concatenate(spread) if spread else np.zeros(0)
    out["between"] = np.concatenate(between) if between else np.zeros(0)
    out["drift"] = np.asarray(drift)
    # pairs of single-curve runs dy rows apart, within the decoder's x reach
    si = np.flatnonzero(single)
    order = si[np.argsort(y[si], kind="stable")]
    ys, xc = y[order], 0.5 * (a[order] + b[order])
    for dy in DYS:
        anchors = rng.choice(len(order), min(len(order), 4 * MAXPAIRS), replace=False)
        lo = np.searchsorted(ys, ys[anchors] + dy, "left")
        hi = np.searchsorted(ys, ys[anchors] + dy, "right")
        k = hi - lo
        ia = np.repeat(anchors, k)
        ib = np.repeat(lo, k) + np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)
        near = np.abs(xc[ia] - xc[ib]) <= 2 + dy / 2
        ia, ib = ia[near], ib[near]
        if len(ia) > MAXPAIRS:
            pick = rng.choice(len(ia), MAXPAIRS, replace=False)
            ia, ib = ia[pick], ib[pick]
        ra, rb = order[ia], order[ib]
        out[f"d{dy}"] = np.linalg.norm(e[ra] - e[rb], axis=1)
        out[f"s{dy}"] = lab[ra] == lab[rb]
    return out


def auc(d, same):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(same, -d) if 0 < same.sum() < len(same) else np.nan


def report(rows, title):
    if not rows:
        return
    hit, tot = sum(r["hit"] for r in rows), sum(r["tot"] for r in rows)
    runs = sum(r["runs"] for r in rows)
    sp = np.concatenate([r["spread"] for r in rows])
    bt = np.concatenate([r["between"] for r in rows])
    dr = np.concatenate([r["drift"] for r in rows])
    q = lambda x: np.quantile(x, [.1, .5, .9]).round(2).tolist() if len(x) else []  # noqa: E731
    print(f"== {title}: {len(rows)} wells, {runs} runs (no curve {sum(r['none'] for r in rows) / runs:.3f}, "
          f"several {sum(r['multi'] for r in rows) / runs:.3f}); nearest-mean acc {hit / max(tot, 1):.3f} over {tot}; "
          f"|e| {np.mean([r['norm'] for r in rows]):.2f}")
    print(f"   spread q10/50/90 {q(sp)}  between-curve {q(bt)}  drift per window {q(dr)}")
    for dy in DYS:
        d = np.concatenate([r[f"d{dy}"] for r in rows])
        s = np.concatenate([r[f"s{dy}"] for r in rows])
        if not len(d):
            continue
        g = "  ".join(f"g{t:g}: split {(d[s] > t).mean():.3f} merge {(d[~s] < t).mean():.3f}" for t in GATES)
        print(f"   dy {dy:3d}: pairs {len(d):7d} same {s.mean():.2f} AUC {auc(d, s):.3f}  {g}")


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--batch", default="b12", choices=["b11", "b12"])
    ap.add_argument("--r", type=float, default=6.0)
    ap.add_argument("--emb-q", type=float, default=24.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=62)
    A = ap.parse_args()
    ZIPS.update({z: None for z in sorted(glob.glob(f"{A.dir}/emb_{A.batch}_*.zip"))})
    assert ZIPS, f"no emb_{A.batch}_*.zip in {A.dir}"
    sol = pd.read_csv(f"{DATA}/train_curves_{A.batch}.csv", dtype={"id": str})
    crops = pd.read_csv(f"{TRAIN}/crops.csv", dtype={"id": str}).set_index("id")
    if A.limit:
        sol = sol.iloc[: A.limit]
    tasks = [(i, crops.loc[i, "x0"], crops.loc[i, "y0"], c, crops.loc[i, "mode"]) for i, c in zip(sol.id, sol.curves)]
    with Pool(A.workers) as pool:
        rows = [r for r in pool.map(well, tasks, chunksize=1) if r is not None]
    print(f"{len(rows)} of {len(tasks)} wells have an embedding table")
    report(rows, "all")
    for m in ("RGB", "P", "1", "RGBA"):
        report([r for r in rows if r["mode"] == m], f"mode {m}")
    for bk in ("1", "2", "3-4", "5-8", "9-16", "17+"):
        report([r for r in rows if r["bucket"] == bk], f"{bk} curves")


if __name__ == "__main__":
    main()
