"""Window-piece rescoring: drop the pieces of predicted curves that are likely spurious, one scoring window at a time.

The metric scores fixed windows of WINDOW (1,600) rows aligned to multiples of 1,600 in original coordinates, and
pieces of one curve joined by null count as one curve. So a curve can lose its piece in one window (cut at the window
borders, null in between) without changing any other window's matching. Each piece (curve x window) gets features
from the curve, the probability map and the scan; a classifier trained on b12 says whether it would be paired.

  python pipeline/rescore.py features NAME --probs DIR [--split b12|b11|test]
        pieces of eval NAME's curves (b12, b11: labelled) or of a test submission DIR/NAME (test) -> pieces_<split>.parquet
  python pipeline/rescore.py oracle NAME      # b12: keep exactly the paired pieces (the upper bound) and score
  python pipeline/rescore.py cv NAME          # b12: grouped 5-fold classifier, keep-threshold sweep, scores
  python pipeline/rescore.py apply B12NAME TESTNAME --thr 0.35 --out NAME [--submit MSG]
        fit on all labelled b12 pieces of B12NAME, drop test pieces of subs/TESTNAME below thr -> subs/NAME

Features never use the zone (unknown on test): pieces are cut by window rows only. Labels (b12) come from the
metric's own zone clipping and Hungarian matching per window; pieces with nothing left in the zone are not labelled.
"""
import argparse
import glob
import json
import os
import sys
import zipfile
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

Image.MAX_IMAGE_PIXELS = None
DATA = os.environ.get("ROGII_DATA", "/data/rogii")
TRAIN = f"{DATA}/kaggle_ds/train-zone"
sys.path.insert(0, DATA)
import metric as M  # noqa: E402

W = M.WINDOW
JOB = {}


def parse(cell):
    """A curves cell -> list of curves, each a list of (n, 2) float parts split at null."""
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
        out.append(parts)
    return out


def dense(parts):
    """Resampled points of a curve (STEP 1) and their part ids, as the metric samples them."""
    if not parts:
        return np.zeros((0, 2)), np.zeros(0, int)
    return M._sample_curve(parts)


def read_png(zips, wid):
    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            if f"{wid}.png" in z.NameToInfo:
                return cv2.imdecode(np.frombuffer(z.read(f"{wid}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
    return None


def window_labels(gt, pred, zone):
    """{(curve index, window start): paired?} for every predicted piece that the metric scores."""
    G_all, P_all = M._Parts(gt), M._Parts([p if p else [np.zeros((1, 2))] for p in pred])
    lab = {}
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
            lab[(i, int(ya))] = int(k in paired)
    return lab


def source_of(wid, i):
    """Index of the pooled source (pool_curves.py order) of curve i of well wid; 0 when not pooled."""
    b = JOB.get("bounds", {}).get(wid)
    return 0 if b is None else int(np.searchsorted(b, i, side="right"))


def well_pieces(task):
    """Feature rows for every (curve, window) piece of one well."""
    wid, pred_cell, gt_cell, zone_cell, x0, y0, wfull, img_path, split = task
    pred = parse(pred_cell)
    prob = read_png(JOB["zips"], wid)
    cnt = read_png(JOB["czips"], wid) if JOB["czips"] else None
    img = np.asarray(Image.open(img_path).convert("RGB")) if img_path else None
    Hm, Wm = (prob.shape if prob is not None else (0, 0))
    lab = {}
    if split != "test":
        lab = window_labels(parse(gt_cell), pred, np.asarray(json.loads(zone_cell), float).reshape(-1, 4))
    dens = [dense(p) for p in pred]
    src = [source_of(wid, i) for i in range(len(pred))]   # pooled: which linker a curve came from
    # per window: every curve's dense points in it (for overlap features)
    win_pts = {}
    for i, (pts, _) in enumerate(dens):
        if len(pts) == 0:
            continue
        wy = np.floor(pts[:, 1] / W).astype(int)
        for w_ in np.unique(wy):
            win_pts.setdefault(int(w_) * W, []).append((i, pts[wy == w_]))
    rows = []
    for ya, items in win_pts.items():
        trees = {i: cKDTree(p) for i, p in items}
        lens = {i: len(p) for i, p in items}
        order = sorted(lens, key=lambda i: -lens[i])
        for i, p in items:
            n = len(p)
            if n < 10:
                continue
            xi = np.clip(np.rint(p[:, 0] - x0).astype(int), 0, max(Wm - 1, 0))
            yi = np.clip(np.rint(p[:, 1] - y0).astype(int), 0, max(Hm - 1, 0))
            pv = prob[yi, xi].astype(float) if prob is not None else np.zeros(n)
            dx = np.diff(p[:, 0])
            dy = np.diff(p[:, 1])
            ov_any = ov_long = ov_other = ov_other_long = 0.0
            for j, q in items:
                if j == i:
                    continue
                d, _ = trees[j].query(p, distance_upper_bound=M.TAU + 1e-9)
                s = float(np.isfinite(d).mean())
                ov_any = max(ov_any, s)
                if lens[j] > n:
                    ov_long = max(ov_long, s)
                if src[j] != src[i]:   # the other linker's pieces (pooled only)
                    ov_other = max(ov_other, s)
                    if lens[j] > n:
                        ov_other_long = max(ov_other_long, s)
            # ink width under the piece: the run of prob >= 128 through each point (bundles are wide)
            if prob is not None:
                off = np.arange(-30, 31)
                xx = np.clip(xi[:, None] + off[None, :], 0, Wm - 1)
                Bm = prob[yi[:, None], xx] >= 128
                width = np.cumprod(Bm[:, 30::-1], 1).sum(1) + np.cumprod(Bm[:, 30:], 1).sum(1) - 1
                width = np.maximum(width, 0)
            else:
                width = np.zeros(n)
            r = dict(id=wid, curve=i, ya=int(ya), n=n, rows=float(np.ptp(p[:, 1])), curve_len=len(dens[i][0]),
                     curve_windows=len(np.unique(np.floor(dens[i][0][:, 1] / W))), n_parts=int(dens[i][1].max()) + 1,
                     pieces_in_window=len(items), len_rank=order.index(i), len_share=n / sum(lens.values()),
                     p_mean=pv.mean(), p_min=pv.min(), p_q10=np.quantile(pv, 0.1), p_zero=float((pv == 0).mean()),
                     x_std=float(p[:, 0].std()), x_rel=float(np.mean(p[:, 0]) / wfull),   # full-image frame on b12 and test
                     straight=float((np.abs(dx) < 0.25).mean()) if len(dx) else 1.0,
                     slope=float(np.mean(np.abs(dx) / np.maximum(np.abs(dy), 1e-3))) if len(dx) else 0.0,
                     horiz=float((np.abs(dx) > np.abs(dy)).mean()) if len(dx) else 0.0,
                     ov_any=ov_any, ov_long=ov_long, ov_other=ov_other, ov_other_long=ov_other_long,
                     w_mean=float(width.mean()), w_q90=float(np.quantile(width, 0.9)))
            if cnt is not None:
                kv = cnt[yi, xi].astype(float)
                r.update(k_mean=kv.mean(), k2=float((kv >= 2).mean()))
            if img is not None:
                ix = np.clip(np.rint(p[:, 0] - x0).astype(int), 0, img.shape[1] - 1)
                iy = np.clip(np.rint(p[:, 1] - y0).astype(int), 0, img.shape[0] - 1)
                c = img[iy, ix].astype(float)
                sat = c.max(1) - c.min(1)
                col = sat >= 40
                hue_disp = np.nan
                if col.sum() >= 5:   # circular spread of the hue of the coloured points (1 = uniform)
                    hsv = cv2.cvtColor(c[col].astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_RGB2HSV_FULL)
                    th = hsv[:, 0, 0].astype(float) * 2 * np.pi / 256
                    hue_disp = 1 - float(np.hypot(np.cos(th).mean(), np.sin(th).mean()))
                r.update(c_r=c[:, 0].mean(), c_g=c[:, 1].mean(), c_b=c[:, 2].mean(), c_sat=sat.mean(),
                         c_dark=float((c.mean(1) < 100).mean()), c_col=float(col.mean()), c_hue_disp=hue_disp,
                         c_std=float(c.std(0).mean()))
            if split != "test":
                r["label"] = lab.get((i, int(ya)), -1)
            rows.append(r)
    return rows


def cut(parts, drop):
    """A curve's parts with the windows in `drop` removed: parts are cut at the window borders (interpolated points
    on the border) and the kept pieces joined by null. Parts are sorted by y (the linker writes them so)."""
    out = []
    for q in parts:
        if len(q) == 0:
            continue
        pts = [q[0]]
        for a, b in zip(q[:-1], q[1:]):
            wa, wb = int(np.floor(a[1] / W)), int(np.floor(b[1] / W))
            if wa != wb and b[1] != a[1]:
                lo, hi = sorted((wa, wb))
                for k in range(lo + 1, hi + 1):
                    yb = k * W
                    t = (yb - a[1]) / (b[1] - a[1])
                    pts.append(np.array([a[0] + t * (b[0] - a[0]), yb]))
            pts.append(b)
        pts = np.asarray(pts)
        # window of each segment = window of its midpoint
        cur = []
        for a, b in zip(pts[:-1], pts[1:]):
            w_ = int(np.floor(0.5 * (a[1] + b[1]) / W)) * W
            if w_ in drop:
                if len(cur) > 1:
                    out.append(np.asarray(cur))
                cur = []
                continue
            if not cur:
                cur = [a]
            cur.append(b)
        if len(cur) > 1:
            out.append(np.asarray(cur))
    return out


def to_cell(curves):
    c_out = []
    for parts in curves:
        c = []
        for q in parts:
            if c:
                c.append(None)
            c.extend([[int(round(x)), int(round(y))] for x, y in q])
        if c:
            c_out.append(c)
    return json.dumps(c_out, separators=(",", ":"))


def apply_drop(sub, keep):
    """sub: id -> curves cell; keep: DataFrame id, curve, ya, keep (bool). -> new id -> cell."""
    drop = keep[~keep.keep].groupby("id")
    out = {}
    for wid, cell in sub.items():
        if wid not in drop.groups:
            out[wid] = cell
            continue
        d = drop.get_group(wid)
        by_curve = d.groupby("curve").ya.apply(set).to_dict()
        curves = parse(cell)
        out[wid] = to_cell([cut(p, by_curve[i]) if i in by_curve else p for i, p in enumerate(curves)])
    return out


def score(new, sol):
    sub = pd.DataFrame({"id": list(new), "curves": list(new.values())})
    s = sol.copy()
    s["Usage"] = "Public"
    return M.score(s, sub, "id")


def b12_inputs(name, batch="b12"):
    sol = pd.read_csv(f"{DATA}/train_curves_{batch}.csv", dtype={"id": str})
    sub = pd.read_csv(f"{DATA}/eval/{name}/submission.csv.zip", dtype={"id": str}).set_index("id").curves
    return sol, sub


def cmd_features(a):
    JOB["zips"] = sorted(glob.glob(f"{a.probs}/probs_{a.split}_*.zip"))
    JOB["czips"] = sorted(glob.glob(f"{a.probs}/cnt_{a.split}_*.zip"))
    assert JOB["zips"], a.probs
    root = f"{DATA}/eval/{a.name}" if a.split != "test" else f"{DATA}/subs/{a.name}"
    if os.path.exists(f"{root}/n_a.csv"):  # a pooled submission (2+ linkers): which one a curve came from
        na = pd.read_csv(f"{root}/n_a.csv", dtype={"id": str, "n_src": str}).set_index("id")
        JOB["bounds"] = ({w: np.cumsum([int(x) for x in v.split(",")])[:-1] for w, v in na.n_src.items()}
                         if "n_src" in na else {w: np.array([v]) for w, v in na.n_a.items()})
    if a.split != "test":
        sol, sub = b12_inputs(a.name, a.split)
        crops = pd.read_csv(f"{TRAIN}/crops.csv", dtype={"id": str}).set_index("id")
        tasks = [(w, sub.get(w, "[]"), g, z, crops.loc[w, "x0"], crops.loc[w, "y0"], int(crops.loc[w, "W"]),
                  f"{TRAIN}/train_images_{a.split}/{w}.tif" if a.color else None, a.split)
                 for w, g, z in zip(sol.id, sol.curves, sol.zone)]
        out = f"{DATA}/eval/{a.name}/pieces_{a.split}.parquet"
    else:
        sub = pd.read_csv(f"{DATA}/subs/{a.name}/submission.csv.zip", dtype={"id": str}).set_index("id").curves
        paths = {os.path.splitext(f)[0]: os.path.join(d, f) for d in glob.glob(f"{DATA}/test_images_0*")
                 for f in os.listdir(d)}
        widths = {w: Image.open(paths[w]).size[0] for w in sub.index}
        tasks = [(w, c, None, None, 0, 0, widths[w], paths[w] if a.color else None, "test") for w, c in sub.items()]
        out = f"{DATA}/subs/{a.name}/pieces_test.parquet"
    with Pool(62) as pool:
        rows = [r for rs in pool.imap_unordered(well_pieces, tasks, chunksize=1) for r in rs]
    df = pd.DataFrame(rows)
    if JOB.get("bounds"):
        df["src"] = [source_of(w, i) for w, i in zip(df.id, df.curve)]
    df.to_parquet(out)
    msg = f"{len(df)} pieces from {df.id.nunique()} wells -> {out}"
    if "label" in df:
        msg += f"; labelled {int((df.label >= 0).sum())}, paired share {df.label[df.label >= 0].mean():.3f}"
    print(msg)


def cmd_oracle(a):
    sol, sub = b12_inputs(a.name)
    df = pd.read_parquet(f"{DATA}/eval/{a.name}/pieces_b12.parquet")
    base = score(sub.to_dict(), sol)
    keep = df[["id", "curve", "ya"]].assign(keep=df.label != 0)
    print(f"{a.name}: b12 {base:.4f}; dropping every unpaired labelled piece: {score(apply_drop(sub.to_dict(), keep), sol):.4f}")
    nothing = keep.assign(keep=True)
    print(f"cut/rejoin check (drop nothing): {score(apply_drop(sub.to_dict(), nothing), sol):.4f}")


FEATS = None


def feats(df):
    return [c for c in df.columns if c not in ("id", "curve", "ya", "label", "p")]


def model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                          random_state=0)


def oof(df, cols, folds=5):
    """Out-of-fold P(paired) for EVERY piece of df (labelled or not), folds grouped by well; models fit on the
    labelled pieces of the other folds."""
    from sklearn.model_selection import GroupKFold
    X, y, lab = df[cols].values, df.label.values, (df.label >= 0).values
    out = np.zeros(len(df))
    for tr, va in GroupKFold(folds).split(X, y, df.id.values):
        tr = tr[lab[tr]]
        out[va] = model().fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    return out


def stage1(tr, te=None):
    """OOF P(paired) on every b12 piece, and (with te) P(paired) on te from a model fit on all labelled b12 pieces.
    (A second stage on the curve's and window's other pieces lowered the OOF AUC, 0.935 -> 0.926: not used.)"""
    c1 = feats(tr)
    p_tr = oof(tr, c1)
    p_te = None
    if te is not None:
        lab = tr[tr.label >= 0]
        p_te = model().fit(lab[c1].values, lab.label.values).predict_proba(te[c1].values)[:, 1]
    return p_tr, p_te


def cmd_apply(a):
    import subprocess
    tr = pd.read_parquet(f"{DATA}/eval/{a.b12}/pieces_b12.parquet")
    te = pd.read_parquet(f"{DATA}/subs/{a.test}/pieces_test.parquet")
    cols = feats(tr)
    assert set(cols) <= set(te.columns), set(cols) - set(te.columns)
    te = te[["id", "curve", "ya"] + cols].copy()
    p2_tr, te["p"] = stage1(tr, te)
    sub = pd.read_csv(f"{DATA}/subs/{a.test}/submission.csv.zip", dtype={"id": str})
    keep = te[["id", "curve", "ya"]].assign(keep=te.p >= a.thr)
    new = apply_drop(dict(zip(sub.id, sub.curves)), keep)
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
    json.dump(dict(b12=a.b12, test=a.test, thr=a.thr, features=cols, invalid=bad), open(f"{out}/params.json", "w"),
              indent=1)
    print(f"test pieces {len(te)}, dropped {(~keep.keep).mean():.3f}; b12 pieces dropped at this thr "
          f"{(p2_tr < a.thr).mean():.3f} (OOF, all pieces)")
    print(f"invalid rows (metric parser): {len(bad)} {bad[:3]}; wrote {out}/submission.csv.zip")
    if bad:
        sys.exit("not submitting: invalid rows")
    if a.submit:
        subprocess.run([sys.executable, "-m", "kaggle", "competitions", "submit", "-c",
                        "rogii-2-wellbore-curve-tracing", "-f", f"{out}/submission.csv.zip", "-m", a.submit], check=True)


def cmd_cv(a):
    from sklearn.metrics import roc_auc_score
    sol, sub = b12_inputs(a.name)
    df = pd.read_parquet(f"{DATA}/eval/{a.name}/pieces_b12.parquet").reset_index(drop=True)
    pp, _ = stage1(df)
    lab = (df.label >= 0).values
    y = df.label.values[lab]
    print(f"pieces {len(df)}, labelled {lab.sum()}, paired share {y.mean():.3f}, OOF AUC {roc_auc_score(y, pp[lab]):.4f}")
    print(f"base b12 {score(sub.to_dict(), sol):.4f}")
    for t in a.thr:
        keep = df[["id", "curve", "ya"]].assign(keep=pp >= t)
        print(f"keep p >= {t:.2f}: dropped {(~keep.keep).mean():.3f} of pieces -> "
              f"b12 {score(apply_drop(sub.to_dict(), keep), sol):.4f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("features")
    f.add_argument("name")
    f.add_argument("--probs", required=True)
    f.add_argument("--split", default="b12", choices=["b12", "b11", "test"])
    f.add_argument("--color", type=int, default=1)
    sp.add_parser("oracle").add_argument("name")
    c = sp.add_parser("cv")
    c.add_argument("name")
    c.add_argument("--thr", type=float, nargs="*", default=[0.1, 0.2, 0.3, 0.4, 0.5])
    ap = sp.add_parser("apply")
    ap.add_argument("b12")
    ap.add_argument("test")
    ap.add_argument("--thr", type=float, default=0.35)
    ap.add_argument("--out", required=True)
    ap.add_argument("--submit")
    a = p.parse_args()
    {"features": cmd_features, "oracle": cmd_oracle, "cv": cmd_cv, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    main()
