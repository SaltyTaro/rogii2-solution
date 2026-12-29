"""Identity de-overlap: cut the stretches where a kept curve runs along another kept curve whose identity the stretch
has (the embedding says it belongs to the other curve). Run on the VM.

  python experiments/idtrim.py NAME --emb DIR --out NEW [--gate 0.5 1.0 --margin 0 0.25 --min-seg 20 40]
      b12 (default): eval/NAME -> eval/NEW; every parameter combination is scored on b12, the best is written
  python experiments/idtrim.py NAME --emb DIR --out NEW --split test --gate G --margin M --min-seg N
      test: subs/NAME -> subs/NEW with one combination

Why (experiments/pairf.py on the best b12 chain, 0.8528): removing the points of paired curves that lie off their GT
curve would give 0.8727, and two thirds of those points lie on ANOTHER GT curve: hops at touches and crossings
(11 % of the points in wells with 17+ curves).
Per 1,600-row window (the metric's), for kept curves i and j: each stretch of i within TAU of j (>= MIN_SEG points,
i not entirely on j) whose mean embedding is nearer j's own (the rest of j in the window) than i's own (the rest of
i) by MARGIN, and farther than GATE from i's own, is cut out of i (null gaps: still one curve).
"""
import argparse
import glob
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
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import embfeat as EF  # noqa: E402
import rescore as R  # noqa: E402

M = R.M
TT = M.TAU + 1e-9
JOB = {}


def runs(mask):
    """(start, end) of the runs of True in a bool array, end exclusive."""
    e = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return list(zip(e[::2], e[1::2]))


def nanmean_rows(E, min_n=5):
    ok = ~np.isnan(E[:, 0])
    return E[ok].mean(0) if ok.sum() >= min_n else None


def rebuild(pts, pid, keep):
    """A curve (list of [x, y] with null gaps) from its dense points: the runs of kept points within one part."""
    idx = np.flatnonzero(keep)
    if len(idx) < 2:
        return None
    brk = np.flatnonzero((np.diff(idx) > 1) | (np.diff(pid[idx]) != 0)) + 1
    cell = []
    for r in np.split(idx, brk):
        if len(r) < 2:
            continue
        if cell:
            cell.append(None)
        cell += pts[r].round(1).tolist()
    return cell or None


FEATS = ["n", "d_own", "d_other", "gap", "ov_share", "back_share", "dij", "e_std", "hit", "t_a", "t_b", "rows",
         "len_i", "len_j"]


def gt_windows(gt_cell, zone_cell):
    """b12 labels: per window, the dense GT curves (trees) and the zone boxes."""
    out = {}
    for parts in R.parse(gt_cell):
        if not parts:
            continue
        pts, _ = R.dense(parts)
        wy = np.floor(pts[:, 1] / M.WINDOW).astype(np.int64)
        for w_ in np.unique(wy):
            p = pts[wy == w_]
            if len(p) >= 10:
                out.setdefault(int(w_), []).append(cKDTree(p))
    zone = np.asarray(json.loads(zone_cell), float).reshape(-1, 4)
    return out, zone


def in_zone(p, zone):
    m = np.zeros(len(p), bool)
    for x0, y0, x1, y1 in zone:
        m |= (p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)
    return m


def candidates(task):
    """Per well: the dense curves and every overlap stretch with its features (and, given the GT, its label: 1 =
    the stretch lies off the GT curve its curve follows in the window, 0 = on it, -1 = unknown)."""
    wid, cell, x0, y0 = task[:4]
    gtw = gt_windows(*task[4:6]) if len(task) > 4 else None
    curves = json.loads(cell) if isinstance(cell, str) else []
    tab = EF.read_table(wid)
    if tab is None or len(curves) < 2:
        return wid, None, None
    dens = []
    for parts in R.parse(cell):
        if parts:
            pts, pid = R.dense(parts)
        else:
            pts, pid = np.zeros((0, 2)), np.zeros(0, int)
        k = EF.lookup(tab, np.maximum(np.rint(pts[:, 0] - x0), 0).astype(np.int64),
                      np.maximum(np.rint(pts[:, 1] - y0), 0).astype(np.int64)) if len(pts) else np.zeros(0, int)
        E = np.full((len(pts), tab[3].shape[1]), np.nan, np.float32)
        E[k >= 0] = tab[3][k[k >= 0]]
        dens.append((pts, pid, E))
    wy = [np.floor(p[:, 1] / M.WINDOW).astype(np.int64) for p, _, _ in dens]
    cands = []   # (curve i, global point indices of the stretch, feature dict)
    for ya in np.unique(np.concatenate([w for w in wy if len(w)] or [np.zeros(0, np.int64)])):
        mem = [(i, np.flatnonzero(wy[i] == ya)) for i in range(len(dens))]
        mem = [(i, ix) for i, ix in mem if len(ix) >= 10]
        if len(mem) < 2:
            continue
        trees = {i: cKDTree(dens[i][0][ix]) for i, ix in mem}
        xr = {i: (dens[i][0][ix, 0].min(), dens[i][0][ix, 0].max()) for i, ix in mem}
        gts = gtw[0].get(int(ya), []) if gtw else []
        for i, ix in mem:
            pi, Ei = dens[i][0][ix], dens[i][2][ix]
            on_gt = None
            if gts:   # the GT curve i follows in this window (most of its points within TAU), and i's points on it
                hits = [np.isfinite(t.query(pi, distance_upper_bound=TT)[0]) for t in gts]
                g = int(np.argmax([h.sum() for h in hits]))
                if hits[g].mean() >= 0.3:
                    on_gt = hits[g]
                zin = in_zone(pi, gtw[1])
            for j, jx in mem:
                if j == i or xr[j][0] > xr[i][1] + TT or xr[j][1] < xr[i][0] - TT:
                    continue
                d, _ = trees[j].query(pi, distance_upper_bound=TT)
                ov = np.isfinite(d)
                if ov.sum() < 10 or ov.mean() > 0.95:
                    continue
                dj, _ = trees[i].query(dens[j][0][jx], distance_upper_bound=TT)
                own_j = ~np.isfinite(dj)
                Ej = dens[j][2][jx]
                ref_i = nanmean_rows(Ei[~ov])
                ref_j = nanmean_rows(Ej[own_j])
                if ref_i is None or ref_j is None:
                    continue
                LK = JOB.get("local", 0)
                if LK:   # prefix sums: i's own points along i, j's own points by row (j's order vs i's is unknown)
                    vi = ~ov & ~np.isnan(Ei[:, 0])
                    Ci = np.vstack([np.zeros((1, Ei.shape[1])), np.cumsum(np.where(vi[:, None], Ei, 0), 0)])
                    Ni = np.concatenate([[0], np.cumsum(vi)])
                    yj = dens[j][0][jx][:, 1]
                    o = np.argsort(yj, kind="stable")
                    ys = yj[o]
                    vj = (own_j & ~np.isnan(Ej[:, 0]))[o]
                    Cj = np.vstack([np.zeros((1, Ej.shape[1])), np.cumsum(np.where(vj[:, None], Ej[o], 0), 0)])
                    Nj = np.concatenate([[0], np.cumsum(vj)])
                for a, b in runs(ov):
                    if b - a < 10:
                        continue
                    es = nanmean_rows(Ei[a:b], 3)
                    if es is None:
                        continue
                    ri, rj = ref_i, ref_j
                    if LK:
                        lo, hi = max(0, a - LK), min(len(ix), b + LK)
                        n_i = Ni[a] - Ni[lo] + Ni[hi] - Ni[b]
                        if n_i >= 5:
                            ri = (Ci[a] - Ci[lo] + Ci[hi] - Ci[b]) / n_i
                        ya_, yb_ = pi[a:b, 1].min(), pi[a:b, 1].max()
                        l1, h1 = np.searchsorted(ys, ya_ - LK), np.searchsorted(ys, ya_)
                        l2, h2 = np.searchsorted(ys, yb_, "right"), np.searchsorted(ys, yb_ + LK, "right")
                        n_j = Nj[h1] - Nj[l1] + Nj[h2] - Nj[l2]
                        if n_j >= 5:
                            rj = (Cj[h1] - Cj[l1] + Cj[h2] - Cj[l2]) / n_j
                    seg = Ei[a:b]
                    ok = ~np.isnan(seg[:, 0])
                    d_own, d_oth = float(np.linalg.norm(es - ri)), float(np.linalg.norm(es - rj))
                    f = dict(n=b - a, d_own=d_own, d_other=d_oth, gap=d_own - d_oth, ov_share=float(ov.mean()),
                             back_share=float((~own_j).mean()), dij=float(np.linalg.norm(ri - rj)),
                             e_std=float(np.sqrt(((seg[ok] - es) ** 2).sum(1).mean())), hit=float(ok.mean()),
                             t_a=a / len(ix), t_b=b / len(ix), rows=float(np.ptp(pi[a:b, 1])), len_i=len(ix),
                             len_j=len(jx), label=-1)
                    if gtw is not None and on_gt is not None and zin[a:b].mean() >= 0.5:
                        f["label"] = int(on_gt[a:b].mean() < 0.5)
                    cands.append((i, ix[a:b], f))
    # columns for a vectorised decision: curve, the features (+ label), and the stretches' point indices
    cols = {k: np.array([c[2][k] for c in cands], float) for k in FEATS + ["label"]}
    arr = (np.array([c[0] for c in cands], np.int64), cols, [c[1] for c in cands])
    return wid, (curves, [(p, pid) for p, pid, _ in dens]), arr


def gate_mask(cols, gate, margin, min_seg):
    return (cols["n"] >= min_seg) & (cols["d_other"] + margin < cols["d_own"]) & (cols["d_own"] > gate)


def matrix(cols):
    return np.column_stack([cols[f] for f in FEATS])


def apply(well_data, cands, sel):
    """Cut the selected stretches (bool per stretch) -> (curves cell, points cut)."""
    curves, dens = well_data
    remove = [np.zeros(len(p), bool) for p, _ in dens]
    ci, _, idx = cands
    for k in np.flatnonzero(sel):
        remove[ci[k]][idx[k]] = True
    out, cut = [], 0
    for k, c in enumerate(curves):
        if remove[k].any():
            cut += int(remove[k].sum())
            nc = rebuild(dens[k][0], dens[k][1], ~remove[k])
            if nc:
                out.append(nc)
        else:
            out.append(c)
    return json.dumps(out, separators=(",", ":")), cut


def trim_well(task):
    """Test: one rule applied inside the worker (the dense curves of a full well stay here)."""
    wid, data, cands = candidates(task)
    if data is None:
        return wid, task[1], 0
    rule = JOB["rule"]
    if rule[0] == "gate":
        sel = gate_mask(cands[1], *rule[1:])
    elif len(cands[0]):
        sel = rule[1].predict_proba(matrix(cands[1]))[:, 1] >= rule[2]
    else:
        sel = np.zeros(0, bool)
    cell, cut = apply(data, cands, sel)
    return wid, cell, cut


def per_well_scores(new, sol):
    sub = pd.DataFrame({"id": list(new), "curves": list(new.values())})
    return pd.Series(M.score_per_well(sol, sub, "id"))


def gbm():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=63, l2_regularization=1.0,
                                          random_state=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--emb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="b12", choices=["b12", "test"])
    ap.add_argument("--gate", type=float, nargs="+", default=[0.5])
    ap.add_argument("--margin", type=float, nargs="+", default=[0.25])
    ap.add_argument("--min-seg", type=int, nargs="+", default=[20])
    ap.add_argument("--learn", action="store_true",
                    help="b12: a GBM on GT-labelled stretches (P(off its curve)), OOF by well, thresholds swept")
    ap.add_argument("--thr", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8, 0.9])
    ap.add_argument("--model", help="test: eval/<this>/idtrim_model.pkl + idtrim.json from a --learn run")
    ap.add_argument("--emb-q", type=float, default=24.0)
    ap.add_argument("--local", type=int, default=0,
                    help="own identities from the LOCAL points before / after a stretch (0: the whole window)")
    a = ap.parse_args()
    JOB["local"] = a.local
    kind = "subs" if a.split == "test" else "eval"
    EF.JOB.update(zips=sorted(glob.glob(f"{a.emb}/emb_{a.split}_*.zip")), open={}, q=a.emb_q)
    assert EF.JOB["zips"], f"no emb_{a.split}_*.zip in {a.emb}"
    sub = pd.read_csv(f"{R.DATA}/{kind}/{a.name}/submission.csv.zip", dtype={"id": str}).set_index("id").curves
    out = f"{R.DATA}/{kind}/{a.out}"
    info = dict(src=a.name, emb=a.emb, local=a.local)
    if a.split == "test":
        if a.model:
            import pickle
            j = json.load(open(f"{R.DATA}/eval/{a.model}/idtrim.json"))
            assert j["local"] == a.local, f"the model was fit with --local {j['local']}"
            if j.get("rule") != "model":   # on b12 no threshold beat leaving the curves alone
                JOB["rule"] = ("gate", np.inf, 0.0, 0)
            else:
                with open(f"{R.DATA}/eval/{a.model}/idtrim_model.pkl", "rb") as fh:
                    JOB["rule"] = ("model", pickle.load(fh), j["thr"])
            info.update(model=a.model, rule=j.get("rule"), thr=j.get("thr"))
        else:
            assert len(a.gate) == len(a.margin) == len(a.min_seg) == 1, "test takes one rule"
            JOB["rule"] = ("gate", a.gate[0], a.margin[0], a.min_seg[0])
            info.update(gate=a.gate[0], margin=a.margin[0], min_seg=a.min_seg[0])
        tasks = [(w, c, 0, 0) for w, c in sub.items()]
        with Pool(62) as pool:
            res = pool.map(trim_well, tasks, chunksize=1)
        new = {wid: cell for wid, cell, _ in res}
        print(f"{a.name}: {len(res)} wells, rule {JOB['rule'][0]}: cut {sum(c for _, _, c in res)} points", flush=True)
    else:
        sol = pd.read_csv(f"{R.DATA}/train_curves_b12.csv", dtype={"id": str}).set_index("id")
        crops = pd.read_csv(f"{R.TRAIN}/crops.csv", dtype={"id": str}).set_index("id")
        mode, mix = crops["mode"], pd.Series({"RGB": .569, "1": .192, "P": .184, "RGBA": .051})
        tasks = [(w, c, int(crops.loc[w, "x0"]), int(crops.loc[w, "y0"]))
                 + ((sol.loc[w, "curves"], sol.loc[w, "zone"]) if a.learn else ()) for w, c in sub.items()]
        with Pool(62) as pool:
            res = pool.map(candidates, tasks, chunksize=1)
        n_all = sum(len(c[0]) for _, d, c in res if d is not None)
        print(f"{a.name}: {len(res)} wells, {n_all} overlap stretches", flush=True)
        sol = sol.reset_index()

        def report(tag, cells):
            s = per_well_scores(cells, sol)
            gm = s.groupby(mode.reindex(s.index).values).mean()
            tm = float((gm * mix.reindex(gm.index)).sum() / mix.reindex(gm.index).sum())
            print(f"{tag}: b12 {s.mean():.4f} test-mix {tm:.4f} | " + " ".join(f"{k} {v:.4f}" for k, v in gm.items()),
                  flush=True)
            return s.mean()

        def run(sel_of):   # sel_of(k, cands) -> bool per stretch of well k
            cells, cut = {}, 0
            for k, (wid, data, cands) in enumerate(res):
                if data is None:
                    cells[wid] = sub[wid]
                    continue
                cells[wid], c = apply(data, cands, sel_of(k, cands))
                cut += c
            return cells, cut

        base = sub.to_dict()
        best = (report("base", base), base, dict(rule="none"))   # no trim unless a rule beats it on b12
        if a.learn:
            import pickle
            from sklearn.metrics import roc_auc_score
            from sklearn.model_selection import GroupKFold
            keep = [k for k, (_, d, c) in enumerate(res) if d is not None and len(c[0])]
            X = np.vstack([matrix(res[k][2][1]) for k in keep])
            y = np.concatenate([res[k][2][1]["label"] for k in keep])
            grp = np.concatenate([np.full(len(res[k][2][0]), k) for k in keep])
            lab = y >= 0
            print(f"stretches {len(y)}, labelled {lab.sum()}, off their curve {y[lab].mean():.3f}", flush=True)
            oof = np.zeros(len(y))
            for tr, va in GroupKFold(5).split(X, groups=grp):
                m_ = gbm().fit(X[tr][lab[tr]], y[tr][lab[tr]])
                oof[va] = m_.predict_proba(X[va])[:, 1]
            print(f"OOF AUC {roc_auc_score(y[lab], oof[lab]):.4f}; identity gap alone AUC "
                  f"{roc_auc_score(y[lab], X[lab][:, FEATS.index('gap')]):.4f}", flush=True)
            starts = dict(zip(keep, np.cumsum([0] + [len(res[k][2][0]) for k in keep])[:-1]))
            for t in a.thr:
                cells, cut = run(lambda k, c: oof[starts[k]:starts[k] + len(c[0])] >= t if k in starts
                                 else np.zeros(len(c[0]), bool))
                sc = report(f"P(off) >= {t}: cut {cut} points", cells)
                if sc > best[0]:
                    best = (sc, cells, dict(rule="model", thr=t))
            os.makedirs(out, exist_ok=True)
            with open(f"{out}/idtrim_model.pkl", "wb") as fh:
                pickle.dump(gbm().fit(X[lab], y[lab]), fh)
        else:
            for g, m, s in [(g, m, s) for g in a.gate for m in a.margin for s in a.min_seg]:
                cells, cut = run(lambda k, c: gate_mask(c[1], g, m, s))
                sc = report(f"gate {g} margin {m} min_seg {s}: cut {cut} points", cells)
                if sc > best[0]:
                    best = (sc, cells, dict(rule="gate", gate=g, margin=m, min_seg=s))
        _, new, rule = best
        info.update(rule)
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(f"{out}/submission.csv.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission.csv", pd.DataFrame({"id": list(new), "curves": list(new.values())}).to_csv(index=False))
    json.dump(info, open(f"{out}/idtrim.json", "w"), indent=1)
    print(f"wrote {out}: {info}")


if __name__ == "__main__":
    main()
