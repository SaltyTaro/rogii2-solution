"""Piece selection v2: a "good piece" model plus per-window NMS among overlapping pieces (replaces rescore.py's keep rule).

Why: rescore.py labels a piece (curve x 1,600-row window) "paired" by the metric's Hungarian matching. The pooled
candidates (plain + colour-layer linkers) hold ~4 duplicate pieces per window, and of two near-identical duplicates
only one is paired, so the label is a coin flip and the classifier gives both a low p. On v4 b12 rescoring dropped
0.26 true pairs per window (3.64 -> 3.38; "missed, nothing predicted" 0.12 -> 0.37), while keeping exactly the
paired pieces would score 0.853. Here the target is the piece's quality q = best F of its zone-clipped points against
ANY annotated curve of the window (q >= 0.5 = good), and duplicates are resolved by greedy NMS: per window, pieces in
order of the model's score; a piece is kept if its score >= thr and less than `ov` of its points lie within TAU of a
piece already kept.

  python pipeline/selector.py prep NAME [--split b12|b11|test]
        pairwise overlaps of the pieces of every window -> pairs_<split>.parquet; labelled splits also get the q and
        best-matching GT curve of every piece -> qlab_<split>.parquet
        (in eval/NAME or subs/NAME, next to rescore.py's pieces_<split>.parquet, which must exist)
  python pipeline/selector.py cv NAME[:SPLIT] [NAME[:SPLIT] ...] [--thr ...] [--ov ...] [--dthr ...] [--write OUT]
        grouped 5-fold OOF over the pooled labelled sets (e.g. v5-uplain v5b11-uplain:b11), the old rule for
        reference, then a grid over key x ov x thr (x P(duplicate) with --dthr), scored per set, ranked by the mean;
        --write: the best rule's submissions -> eval/OUT (first set), eval/OUT_<split> (others)
  python pipeline/selector.py apply TRAIN[,TRAIN] TESTNAME --key q --thr T (--ov O | --dthr D) [--cross 1] [--gate G]
        --out NAME [--submit MSG]          (--dthr: the pairwise duplicate model; needs cv's selector_oof.parquet)

Pieces with fewer than 10 points (not in pieces_*.parquet) are always kept, as in rescore.py.
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rescore as R  # noqa: E402

M, W, DATA = R.M, R.W, R.DATA
JOB = {}
MIN_S = 0.02   # overlaps below this are not stored


def window_q(gt, pred, zone):
    """{(curve, window start): (paired, q, g)} for every predicted piece the metric scores; q = best F against any GT
    curve of the window (0 below PAIR_F_MIN), g = that GT curve (an index unique within the well, -1 if q = 0).
    Same clipping and matching as rescore.window_labels."""
    G_all, P_all = M._Parts(gt), M._Parts([p if p else [np.zeros((1, 2))] for p in pred])
    out = {}
    for ya in np.arange(np.floor(zone[:, 1].min() / W) * W, zone[:, 3].max(), W):
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], ya)
        zc[:, 3] = np.minimum(zc[:, 3], ya + W)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        G = G_all.window(zc)
        if not G:
            continue
        idx, P = [], []
        for i, sp in enumerate(P_all.curves):
            if not pred[i]:
                continue
            c = M._prepare_sampled([sp], zc)
            if c is not None:
                idx.append(i)
                P.append(c)
        if not P:
            continue
        F = np.array([[M._pair_f(p, g) for g in G] for p in P])
        r, c = linear_sum_assignment(-F)
        paired = {r_ for r_, c_ in zip(r, c) if F[r_, c_] >= M.PAIR_F_MIN}
        for k, i in enumerate(idx):
            q = float(F[k].max())
            out[(i, int(ya))] = (int(k in paired), q, int(ya) * 1000 + int(F[k].argmax()) if q > 0 else -1)
    return out


def well_prep(task):
    wid, pred_cell, gt_cell, zone_cell = task
    pred = R.parse(pred_cell)
    win = {}
    for i, parts in enumerate(pred):
        pts, _ = R.dense(parts)
        if len(pts) == 0:
            continue
        wy = np.floor(pts[:, 1] / W).astype(int)
        for w_ in np.unique(wy):
            win.setdefault(int(w_) * W, []).append((i, pts[wy == w_]))
    ov = []
    m = M.TAU + 1e-6
    for ya, items in win.items():
        if len(items) < 2:
            continue
        box = {i: (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()) for i, p in items}
        trees = {}
        for (i, p), (j, q) in itertools.permutations(items, 2):
            if len(p) < 10:   # not a scored piece: never dropped, so its own overlaps don't matter
                continue
            a, b = box[i], box[j]
            if a[0] > b[2] + m or b[0] > a[2] + m or a[1] > b[3] + m or b[1] > a[3] + m:
                continue
            if j not in trees:
                trees[j] = cKDTree(q)
            d, _ = trees[j].query(p, distance_upper_bound=M.TAU + 1e-9)
            s = float(np.isfinite(d).mean())
            if s > MIN_S:
                ov.append((wid, int(ya), i, j, s))
    lab = []
    if gt_cell is not None:
        zone = np.asarray(json.loads(zone_cell), float).reshape(-1, 4)
        lab = [(wid, i, ya, pr, q, g) for (i, ya), (pr, q, g) in window_q(R.parse(gt_cell), pred, zone).items()]
    return ov, lab


def cmd_prep(a):
    if a.split != "test":
        sol, sub = R.b12_inputs(a.name, a.split)
        root = f"{DATA}/eval/{a.name}"
        tasks = [(w, sub.get(w, "[]"), g, z) for w, g, z in zip(sol.id, sol.curves, sol.zone)]
    else:
        root = f"{DATA}/subs/{a.name}"
        sub = pd.read_csv(f"{root}/submission.csv.zip", dtype={"id": str}).set_index("id").curves
        tasks = [(w, c, None, None) for w, c in sub.items()]
    ov, lab = [], []
    with Pool(62) as pool:
        for o, l in pool.imap_unordered(well_prep, tasks, chunksize=1):
            ov += o
            lab += l
    pd.DataFrame(ov, columns=["id", "ya", "i", "j", "s"]).to_parquet(f"{root}/pairs_{a.split}.parquet")
    msg = f"{len(ov)} overlapping piece pairs -> {root}/pairs_{a.split}.parquet"
    if lab:
        d = pd.DataFrame(lab, columns=["id", "curve", "ya", "paired", "q", "g"])
        d.to_parquet(f"{root}/qlab_{a.split}.parquet")
        msg += (f"; {len(d)} labelled pieces, paired {d.paired.mean():.3f}, good (q >= 0.5) {(d.q >= 0.5).mean():.3f}, "
                f"good but unpaired {((d.q >= 0.5) & (d.paired == 0)).mean():.3f}")
    print(msg, flush=True)


def load_sets(specs):
    """Labelled sets "NAME[:SPLIT]" (eval/NAME, SPLIT b12 or b11, default b12) -> (sets, pieces with q/paired and a
    `set` column, qlab, pairs, cache tag). Well ids are unique across batches, so folds group by id as before."""
    sets = []
    for spec in specs:
        name, split = (spec.split(":") + ["b12"])[:2]
        root = f"{DATA}/eval/{name}"
        sol, sub = R.b12_inputs(name, split)
        sets.append(dict(name=name, split=split, root=root, sol=sol, sub=sub.to_dict(),
                         df=pd.read_parquet(f"{root}/pieces_{split}.parquet").assign(set=len(sets)),
                         ql=pd.read_parquet(f"{root}/qlab_{split}.parquet"),
                         pr=pd.read_parquet(f"{root}/pairs_{split}.parquet")))
    df = pd.concat([t["df"] for t in sets], ignore_index=True)
    ql = pd.concat([t["ql"] for t in sets], ignore_index=True)
    pr = pd.concat([t["pr"] for t in sets], ignore_index=True)
    ids = [set(t["df"].id) for t in sets]
    assert all(not (ids[i] & ids[j]) for i in range(len(ids)) for j in range(i)), "a well in two sets"
    df = df.merge(ql[["id", "curve", "ya", "paired", "q"]], on=["id", "curve", "ya"], how="left")
    m = df.label >= 0
    assert (df.paired[m] == df.label[m]).all(), "qlab and pieces labels disagree"
    tag = "" if len(sets) == 1 else "_" + "+".join(f"{t['name']}-{t['split']}" for t in sets)
    return sets, df, ql, pr, tag


# ---------------------------------------------------------------- models and selection

GBM_TYPES = dict(max_iter=int, max_leaf_nodes=int, min_samples_leaf=int, max_depth=int, learning_rate=float,
                 l2_regularization=float, early_stopping=lambda s: s in ("1", "True", "true"))


def gbm(reg=False):
    """The selector's GBMs (q-hat, P(paired), P(dup)); SEL_GBM="max_iter=800,max_leaf_nodes=63" overrides settings."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    kw = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
    kw.update({k: GBM_TYPES[k](v) for k, v in (s.split("=") for s in os.environ.get("SEL_GBM", "").split(",") if s)})
    return HistGradientBoostingRegressor(**kw) if reg else HistGradientBoostingClassifier(**kw)


def predict(m, X, reg):
    return m.predict(X) if reg else m.predict_proba(X)[:, 1]


MIX = {"RGB": .569, "1": .192, "P": .184, "RGBA": .051}   # scan modes of the test set


def wt_tag():
    """Cache-name suffix of the SEL_WT setting, only with SEL_WT_SUFFIX=1: a screen of weighted models inside a pool
    whose unweighted caches must stay (the stages after the selector read selector_oof.parquet by that name, so a
    production pool keeps the plain names and holds one weighting only)."""
    s = os.environ.get("SEL_WT", "")
    return "_w" + s.replace(",", "_") if s and os.environ.get("SEL_WT_SUFFIX") else ""


def well_w(df, lab):
    """Training weight per well from SEL_WT="a[,b]" (unset: None = every piece equal, the rule up to 2026-12-01):
    (1 / scored windows of the well) ** a x (test share / training share of the well's scan mode) ** b.
    The metric weighs every well equally and every scored window equally inside a well, so a = 1 gives a well's
    windows the weight they have in the score (the pieces of a 100-window well otherwise outweigh a 4-window
    well's 25 to 1); b = 1 moves the training mix of scan modes to the test set's.
    Measured 2026-12-02 on v4-pool14e-cnn (same threshold grid): SEL_WT=1 is NEUTRAL, b12 0.86602 -> 0.86637,
    test-mix 0.85466 -> 0.85546, 191 wells better / 192 worse, wells with <= 6 scored windows 0.7424 -> 0.7430.
    Left off."""
    s = os.environ.get("SEL_WT", "")
    if not s:
        return None
    a, b = (list(map(float, s.split(","))) + [0.0])[:2]
    nwin = df[lab].groupby("id").ya.nunique()
    w = (1.0 / nwin) ** a
    if b:
        crops = pd.read_csv(f"{DATA}/kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")["mode"]
        mode = crops.reindex(w.index)
        share = mode.value_counts(normalize=True)
        w = w * mode.map(lambda m: MIX.get(m, share.get(m, 1.0)) / share[m]).values ** b
    return w / w.mean()


def row_w(ids, ww):
    return None if ww is None else pd.Series(ids).map(ww).fillna(0.0).values


def fit_w(model, X, y, w):
    return model.fit(X, y) if w is None else model.fit(X, y, sample_weight=w / w.mean())


def oof(df, cols, y, lab, reg=False, folds=5, w=None):
    """Out-of-fold predictions for every piece, folds grouped by well (the same folds as rescore.oof)."""
    from sklearn.model_selection import GroupKFold
    X = df[cols].values
    out = np.zeros(len(df))
    for tr, va in GroupKFold(folds).split(X, y, df.id.values):
        tr = tr[lab[tr]]
        out[va] = predict(fit_w(gbm(reg), X[tr], y[tr], None if w is None else w[tr]), X[va], reg)
    return out


def dropped():
    """SEL_DROP: wells (ids separated by commas, or a file of ids) whose pieces are left out of every fit: wells
    with BROKEN LABELS (annotation shifted in depth, a traced line that is not the curve ...), where strongly
    supported pieces are all labelled bad. Their pieces are still scored. On b12 three such wells have one or two
    annotated curves (fc78d0f2 1-bit, f8987ec5 palette, fb4c2baf RGB) and teach the model that a lone curve every
    source agrees on is bad: with them in the fit the 1-bit single-curve well ff253a33 gets OOF q-hat 0.21."""
    v = os.environ.get("SEL_DROP", "")
    if not v:
        return set()
    return set(open(v).read().split()) if os.path.exists(v) else set(v.split(","))


def feat_cols(df):
    """The q-hat models' feature columns. SEL_NOFEAT=a,b,...: leave these out (e.g. the window-count features
    pieces_in_window, len_rank, len_share, which differ between zone crops and full scans). The pairwise
    duplicate model keeps its own columns."""
    no = set(filter(None, os.environ.get("SEL_NOFEAT", "").split(","))) | {"q", "paired", "set"}
    return [c for c in R.feats(df) if c not in no]


def targets(df):
    lab = (df.label >= 0).values
    if dropped():
        lab = lab & ~df.id.isin(dropped()).values   # a new array: .values of a comparison is read-only
    return dict(paired=(df.label.values.clip(0), False), good=((df.q.fillna(0).values >= 0.5).astype(int), False),
                q=(df.q.fillna(0).values, True)), lab


PAIR_COLS = ["n", "rows", "src", "p_mean", "p_q10", "p_zero", "w_mean", "w_q90", "c_r", "c_g", "c_b", "c_sat", "c_dark",
             "c_col", "c_hue_disp", "c_std", "x_std", "x_rel", "k_mean", "k2", "len_share", "curve_len", "straight",
             "slope", "qh"]
DIFF_COLS = ["n", "p_mean", "w_mean", "c_sat", "c_dark", "c_hue_disp", "x_std", "k_mean", "qh"]


def pair_swap():
    """SEL_PAIRSWAP=old:new,...: columns of the duplicate model replaced by other columns of the piece table, e.g.
    len_share:lshare_300,pieces_in_window:piw_300 = the crop-independent counts of experiments/localfeat.py
    (feat_cols / SEL_NOFEAT do the same for the q-hat models)."""
    return dict(v.split(":") for v in filter(None, os.environ.get("SEL_PAIRSWAP", "").split(",")))


def pair_frame(df, pr):
    """Ordered overlapping pairs (i = the candidate, j = a piece kept before it) with both pieces' features, their
    differences, the overlap both ways (s = share of i near j, s_back = share of j near i) and the colour distance."""
    sw = pair_swap()
    assert set(sw.values()) <= set(df.columns), f"SEL_PAIRSWAP: the piece table lacks {set(sw.values()) - set(df.columns)}"
    cols = [sw.get(c, c) for c in PAIR_COLS if sw.get(c, c) in df]
    a = df[["id", "curve", "ya"] + cols]
    x = pr.merge(a.rename(columns={"curve": "i"} | {c: c + "_i" for c in cols}), on=["id", "ya", "i"])
    x = x.merge(a.rename(columns={"curve": "j"} | {c: c + "_j" for c in cols}), on=["id", "ya", "j"])
    back = pr[["id", "ya", "i", "j", "s"]].rename(columns={"i": "j", "j": "i", "s": "s_back"})   # extra pair
    # columns of pr (e.g. experiments/embfeat.py's emb_d) stay pair features, once
    x = x.merge(back, on=["id", "ya", "i", "j"], how="left")
    x["s_back"] = x.s_back.fillna(0.0)
    for c in DIFF_COLS:
        if c + "_i" in x:
            x[c + "_d"] = (x[c + "_i"] - x[c + "_j"]).abs()
    if "c_r_i" in x:
        x["col_dist"] = np.sqrt(sum((x[f"c_{k}_i"] - x[f"c_{k}_j"]) ** 2 for k in "rgb"))
    x["same_src"] = (x.src_i == x.src_j).astype(int) if "src_i" in x else 1
    x["piw"] = df.set_index(["id", "curve", "ya"])[sw.get("pieces_in_window", "pieces_in_window")].reindex(
        pd.MultiIndex.from_arrays([x.id, x.i, x.ya])).values
    return x.reset_index(drop=True)


def pair_feats(x):
    return [c for c in x.columns if c not in ("id", "ya", "i", "j", "y")]


def dup_map(x, p):
    """(id, ya) -> {i: {j: P(duplicate)}}"""
    out = {}
    for wid, ya, i, j, v in zip(x.id, x.ya, x.i, x.j, p):
        out.setdefault((wid, int(ya)), {}).setdefault(int(i), {})[int(j)] = float(v)
    return out


def load_pairs(path):
    """(id, ya) -> {i: {j: s}}, from a pairs parquet path or frame."""
    pr = pd.read_parquet(path) if isinstance(path, str) else path
    out = {}
    for wid, ya, i, j, s in zip(pr.id, pr.ya, pr.i, pr.j, pr.s):
        out.setdefault((wid, int(ya)), {}).setdefault(int(i), {})[int(j)] = float(s)
    return out


def nms(df, score, thr, ov, pairs, cross=False, gate=None, fallback=None):
    """Boolean keep per row of df (id, curve, ya[, src, pieces_in_window]): per window, greedy in order of score.
    cross: only a kept piece from the OTHER linker (src) suppresses (duplicates are mostly plain vs colour-layer
    copies of one curve; within one linker, overlapping pieces are usually distinct curves of a bundle).
    gate: windows with >= gate pieces (bundles) keep `fallback` (the old rule) instead of NMS."""
    keep = np.zeros(len(df), bool)
    order = np.lexsort((-score, df.ya.values, df.id.values))
    ids, yas, cur = df.id.values, df.ya.values, df.curve.values
    src = df.src.values if cross else None
    piw = df.pieces_in_window.values if gate is not None else None
    k = 0
    n = len(df)
    while k < n:
        e = k
        while e < n and ids[order[e]] == ids[order[k]] and yas[order[e]] == yas[order[k]]:
            e += 1
        rows = order[k:e]
        k = e
        if gate is not None and piw[rows[0]] >= gate:
            keep[rows] = fallback[rows]
            continue
        P = pairs.get((ids[rows[0]], int(yas[rows[0]])), {})
        kept = []
        for r in rows:
            if score[r] < thr:
                break
            c = int(cur[r])
            s = P.get(c)
            if ov < 1 and s and kept:
                sup = max((s.get(j, 0.0) for j, sj in kept if not cross or sj != src[r]), default=0.0)
                if sup >= ov:
                    continue
            kept.append((c, src[r] if cross else 0))
            keep[r] = True
    return keep


def cap_cells(new, cap=M.MAX_CURVES):
    """The metric rejects a well with more than 300 curves. Pools may hold more candidates than that, so after the
    selection a well over the cap keeps its `cap` curves with the most points."""
    out = {}
    for w, cell in new.items():
        c = json.loads(cell) if isinstance(cell, str) else []
        if len(c) > cap:
            c = sorted(c, key=len, reverse=True)[:cap]
            cell = json.dumps(c, separators=(",", ":"))
        out[w] = cell
    return out


def drop(sub, keep):
    """rescore.apply_drop, then the curve cap."""
    return cap_cells(R.apply_drop(sub, keep))


def score1(new, sol):
    """rescore.score on one core (it runs inside pool workers, which can't start the metric's own pool)."""
    s = sol.copy()
    s["Usage"] = "Public"
    return M.score(s, pd.DataFrame({"id": list(new), "curves": list(new.values())}), "id", n_jobs=1)


def select_keep(df, scores, pairs, key, thr, ov, cross, gate, pdup=None):
    """The keep flags of one rule. key "paired" with ov > 1 is the old rule (rescore.py: p_paired >= thr).
    With pdup ((id, ya) -> {i: {j: P(duplicate)}}), NMS suppresses on P(duplicate) >= ov instead of the overlap."""
    if key == "paired" and ov > 1:
        return scores["paired"] >= thr
    return nms(df, scores[key], thr, ov, pdup if pdup is not None else pairs, bool(cross),
               None if gate >= 1e6 else gate, scores["paired"] >= 0.35)


def _eval(args):
    """Scores of one rule on every labelled set (each set scored against its own solution)."""
    df = JOB["df"]
    *rule, use_dup = args
    kp = select_keep(df, JOB["scores"], JOB["pairs"], *rule, pdup=JOB.get("pdup") if use_dup else None)
    keep = df[["id", "curve", "ya"]].assign(keep=kp)
    out = [score1(drop(t["sub"], keep[df.set.values == k]), t["sol"]) for k, t in enumerate(JOB["sets"])]
    return args, (~kp).mean(), out


def fit_dup(x, valid, y, folds=5, w=None):
    """OOF P(duplicate) for every pair row of x, folds grouped by well, fit on the valid (good-good) rows."""
    from sklearn.model_selection import GroupKFold
    cols = pair_feats(x)
    X = x[cols].values
    out = np.zeros(len(x))
    for tr, va in GroupKFold(folds).split(X, y, x.id.values):
        tr = tr[valid[tr]]
        out[va] = predict(fit_w(gbm(), X[tr], y[tr], None if w is None else w[tr]), X[va], False)
    return out


def dup_labels(x, ql):
    """y = 1 if both pieces of the pair best match the same annotated curve; valid = both are good pieces."""
    g = ql.set_index(["id", "curve", "ya"]).g
    gi = g.reindex(pd.MultiIndex.from_arrays([x.id, x.i, x.ya])).values
    gj = g.reindex(pd.MultiIndex.from_arrays([x.id, x.j, x.ya])).values
    valid = (np.nan_to_num(gi, nan=-1) >= 0) & (np.nan_to_num(gj, nan=-1) >= 0)
    return valid, (gi == gj).astype(int)


def cmd_cv(a):
    sets, df, ql, pr, tag = load_sets(a.names)
    names = [f"{t['name']}:{t['split']}" for t in sets]
    root = sets[0]["root"]
    cols = feat_cols(df)
    T, lab = targets(df)
    print(f"sets {names}: pieces {len(df)}, labelled {lab.sum()}: paired {T['paired'][0][lab].mean():.3f}, good "
          f"{T['good'][0][lab].mean():.3f}; {len(cols)} features", flush=True)
    ww = well_w(df, lab)
    tag += wt_tag()
    if ww is not None:
        print(f"SEL_WT {os.environ['SEL_WT']}: well weights min {ww.min():.3f} median {ww.median():.3f} max "
              f"{ww.max():.3f}", flush=True)
    cache = f"{root}/selector_oof{tag}.parquet"   # OOF predictions per target; delete the file to refit
    S = pd.read_parquet(cache) if os.path.exists(cache) else pd.DataFrame(index=range(len(df)))
    assert len(S) == len(df), f"{cache} is stale: delete it"
    for k, (y, reg) in T.items():
        if k in a.keys + ["paired", "q"] and k not in S:
            S[k] = oof(df, cols, y, lab, reg, w=row_w(df.id.values, ww))
            S.to_parquet(cache)
    scores = {k: S[k].values for k in S}
    from sklearn.metrics import roc_auc_score
    for k in scores:
        print(f"OOF AUC vs good: {k} {roc_auc_score(T['good'][0][lab], scores[k][lab]):.4f}", flush=True)
    JOB.update(df=df[["id", "curve", "ya", "src", "pieces_in_window", "set"]], sets=sets, pairs=load_pairs(pr),
               scores=scores)
    if a.dthr:
        df["qh"] = scores["q"]
        x = pair_frame(df, pr)
        valid, y = dup_labels(x, ql)
        dcache = f"{root}/selector_dup_oof{tag}.parquet"
        if os.path.exists(dcache) and len(pd.read_parquet(dcache)) == len(x):
            pd_ = pd.read_parquet(dcache).p.values
        else:
            pd_ = fit_dup(x, valid, y, w=row_w(x.id.values, ww))
            pd.DataFrame({"p": pd_}).to_parquet(dcache)
        print(f"pairs {len(x)}, good-good {valid.sum()}, duplicate share {y[valid].mean():.3f}, "
              f"OOF AUC {roc_auc_score(y[valid], pd_[valid]):.4f}; by overlap s >= 0.5: duplicate share "
              f"{y[valid & (x.s.values >= 0.5)].mean():.3f}", flush=True)
        JOB["pdup"] = dup_map(x, pd_)
    print("base (no drop): " + ", ".join(f"{n} {R.score(cap_cells(t['sub']), t['sol']):.4f}"
                                         for n, t in zip(names, sets)),
          flush=True)
    grid = [("paired", 0.35, 1.01, 0, 1e9, 0)] + [(k, t, o, c, g, 0) for k in a.keys for o in a.ov for t in a.thr
                                                   for c in a.cross for g in a.gate]
    grid += [(k, t, d, 0, g, 1) for k in a.keys for d in a.dthr for t in a.thr for g in a.gate]
    res = []
    with Pool(min(int(os.environ.get("SEL_WORKERS", 60)), len(grid))) as pool:   # each copies the duplicate map
        for (k, t, o, c, g, u), dropped, sc in pool.imap(_eval, grid):
            res.append(dict(key=k, thr=t, ov=o, cross=c, gate=g, dup=u, dropped=dropped, mean=float(np.mean(sc)),
                            **{n: v for n, v in zip(names, sc)}))
            print(f"key {k:6s} thr {t:.2f} {'dup' if u else 'ov '} {o:.2f} cross {c} gate {g:g}: dropped {dropped:.3f} "
                  f"-> " + ", ".join(f"{n} {v:.4f}" for n, v in zip(names, sc)), flush=True)
    r = pd.DataFrame(res).sort_values("mean", ascending=False)
    r.to_csv(f"{root}/selector_cv{tag}.csv", index=False)
    print("\nbest (mean over sets):\n" + r.head(10).to_string(index=False))
    if a.write:
        b = r.iloc[0]
        kp = select_keep(JOB["df"], scores, JOB["pairs"], b.key, b.thr, b.ov, int(b.cross), b.gate,
                         pdup=JOB.get("pdup") if b.dup else None)
        keep = JOB["df"].assign(keep=kp)
        for k, t in enumerate(sets):
            new = drop(t["sub"], keep[keep.set.values == k])
            out = f"{DATA}/eval/{a.write}" + ("" if k == 0 else f"_{t['split']}")
            os.makedirs(out, exist_ok=True)
            with zipfile.ZipFile(f"{out}/submission.csv.zip", "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr("submission.csv",
                           pd.DataFrame({"id": list(new), "curves": list(new.values())}).to_csv(index=False))
            json.dump(dict(sets=names, key=b.key, thr=float(b.thr), ov=float(b.ov), cross=int(b.cross),
                           gate=float(b.gate), dup=int(b.dup), score=float(b[names[k]]), mean=float(b["mean"])),
                      open(f"{out}/selector.json", "w"), indent=1)
            print(f"wrote {out}: {names[k]} {R.score(new, t['sol']):.4f}")


def cmd_apply(a):
    sets, tr, ql, pr, tag = load_sets(a.train.split(","))
    te = pd.read_parquet(f"{DATA}/subs/{a.test}/pieces_test.parquet").reset_index(drop=True)
    cols = feat_cols(tr)
    assert set(cols) <= set(te.columns), set(cols) - set(te.columns)
    T, lab = targets(tr)
    ww = well_w(tr, lab)
    tag += wt_tag()
    wr = row_w(tr.id.values, ww)
    scores = {}
    for k in {a.key, "paired", "q"}:
        y, reg = T[k]
        scores[k] = predict(fit_w(gbm(reg), tr[cols].values[lab], y[lab], None if wr is None else wr[lab]),
                            te[cols].values, reg)
    pdup = None
    if a.dthr is not None:   # the pairwise duplicate model, fit on b12 pairs (q-hat feature: b12 OOF, as in cv)
        oofq = pd.read_parquet(f"{sets[0]['root']}/selector_oof{tag}.parquet")
        assert len(oofq) == len(tr), f"selector_oof{tag}.parquet is stale: rerun cv on {a.train}"
        tr["qh"], te["qh"] = oofq.q.values, scores["q"]
        x = pair_frame(tr, pr)
        valid, y = dup_labels(x, ql)
        xt = pair_frame(te, pd.read_parquet(f"{DATA}/subs/{a.test}/pairs_test.parquet"))
        pc = pair_feats(x)
        assert set(pc) <= set(xt.columns), set(pc) - set(xt.columns)
        wx = row_w(x.id.values, ww)
        pdup = dup_map(xt, predict(fit_w(gbm(), x[pc].values[valid], y[valid], None if wx is None else wx[valid]),
                                   xt[pc].values, False))
        print(f"duplicate model: {valid.sum()} labelled pairs, {len(xt)} test pairs", flush=True)
    kp = select_keep(te, scores, load_pairs(f"{DATA}/subs/{a.test}/pairs_test.parquet"), a.key, a.thr,
                     a.dthr if pdup is not None else a.ov, a.cross, a.gate, pdup=pdup)
    sub = pd.read_csv(f"{DATA}/subs/{a.test}/submission.csv.zip", dtype={"id": str})
    new = drop(dict(zip(sub.id, sub.curves)), te[["id", "curve", "ya"]].assign(keep=kp))
    out_df = pd.DataFrame({"id": sub.id, "curves": [new[w] for w in sub.id]})
    bad = []
    for wid, cell in zip(out_df.id, out_df.curves):  # the metric's own submission checks, row by row
        try:
            M._parse_curves(cell, M.ParticipantVisibleError, f"well {wid}")
        except M.ParticipantVisibleError as e:
            bad.append((wid, str(e)))
    out = f"{DATA}/subs/{a.out}"
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(f"{out}/submission.csv.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission.csv", out_df.to_csv(index=False))
    json.dump(dict(train=a.train, test=a.test, key=a.key, thr=a.thr, ov=a.ov, dthr=a.dthr, cross=a.cross, gate=a.gate,
                   features=cols,
                   invalid=bad),
              open(f"{out}/params.json", "w"), indent=1)
    print(f"test pieces {len(te)}, dropped {(~kp).mean():.3f}")
    print(f"invalid rows (metric parser): {len(bad)} {bad[:3]}; wrote {out}/submission.csv.zip")
    if bad:
        sys.exit("not submitting: invalid rows")
    if a.submit:
        subprocess.run([sys.executable, "-m", "kaggle", "competitions", "submit", "-c",
                        "rogii-2-wellbore-curve-tracing", "-f", f"{out}/submission.csv.zip", "-m", a.submit], check=True)


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("prep")
    f.add_argument("name")
    f.add_argument("--split", default="b12", choices=["b12", "b11", "test"])
    c = sp.add_parser("cv")
    c.add_argument("names", nargs="+", help="labelled sets NAME[:SPLIT] (eval/NAME; SPLIT b12 or b11)")
    c.add_argument("--keys", nargs="*", default=["good", "q"])
    c.add_argument("--thr", type=float, nargs="*", default=[0.2, 0.3, 0.4, 0.5, 0.6])
    c.add_argument("--ov", type=float, nargs="*", default=[0.5, 0.7, 0.9, 1.01])
    c.add_argument("--cross", type=int, nargs="*", default=[0, 1])
    c.add_argument("--gate", type=float, nargs="*", default=[1e9])
    c.add_argument("--dthr", type=float, nargs="*", default=[],
                   help="also NMS on a pairwise duplicate model: suppress at P(duplicate) >= each of these")
    c.add_argument("--write")
    ap = sp.add_parser("apply")
    ap.add_argument("train", help="labelled sets to fit on, NAME[:SPLIT] joined by commas")
    ap.add_argument("test")
    ap.add_argument("--key", default="good", choices=["good", "q", "paired"])
    ap.add_argument("--thr", type=float, required=True)
    ap.add_argument("--ov", type=float, default=0.5)
    ap.add_argument("--dthr", type=float, help="NMS on the pairwise duplicate model at this P(duplicate)")
    ap.add_argument("--cross", type=int, default=0)
    ap.add_argument("--gate", type=float, default=1e9)
    ap.add_argument("--out", required=True)
    ap.add_argument("--submit")
    a = p.parse_args()
    {"prep": cmd_prep, "cv": cmd_cv, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    main()
