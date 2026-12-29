"""Step-1 test (2026-11-23): how well would we do on OUR model maps if the linker knew which curve each pixel is?

  python experiments/idoracle.py NAME --map DIR [--thr 160] [--r 6] [--tie 1] [--rest drop|link] [--batch b12]
                                 [--set key=value ...]   (link.py parameters: polylines() and the rest's linker)

Each foreground pixel of the map (prob >= thr) goes to the annotated curve whose polyline (resampled every 1 px) is
nearest, if that is within r px. A pixel within `tie` px of that distance from other curves goes to those too
(curves drawn on top of each other). Each curve's pixels -> the centre of each row -> link.polylines() (the same
bridging, RDP and min_rows as the linker). Pixels with no annotated curve within r px:
  --rest drop   dropped: identity AND knowing which curves the annotator traced (an upper bound)
  --rest link   linked by link() as usual and added: identity only (the untraced curves stay, unselected)
Only the identity is borrowed from the labels; every point still comes from the model's pixels, so missed pixels,
the row-centre geometry and the linker's filters cost what they cost the linker.

--level pixel (default) lets a curve keep only its own pixels inside a wide run, so the labels also re-centre merged
blobs (optimistic: instance segmentation). --level run keeps the linker's runs whole: a run belongs to every curve
that owns >= --frac of its pixels, and a curve's point in a row is the centre of its whole runs (perfect
association, no help with geometry: the realistic bound for a linker that knows identity). --level segment
keeps link.py's segments whole (chains of touching runs between junctions): a segment belongs to every curve that
owns >= --frac of its pixels. Close to --level run = segments are pure, so linking reduces to joining segments.

Writes $ROGII_DATA/eval/NAME/ like pipeline/eval_b12.py (submission.csv.zip, per_well.csv, params.json), so
pipeline/diag_b12.py and experiments/refine.py run on it.
"""
import argparse
import glob
import json
import os
import sys
import time
import zipfile
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
from link import DEFAULTS, build_segments, find_runs, link, link_runs, polylines, to_json_curves  # noqa: E402

DATA = os.environ.get("ROGII_DATA", "/data/rogii")
TRAIN = f"{DATA}/kaggle_ds/train-zone"
A = None
ZIPS = {}
CHUNK = 1 << 21   # pixels per KD-tree query (bounds the (n, K) arrays)
K_NEAR = 16       # nearest polyline points examined per pixel (ties need a second curve among them)


def read_map(wid):
    for zp in ZIPS:
        z = ZIPS[zp] or zipfile.ZipFile(zp)
        ZIPS[zp] = z
        if f"{wid}.png" in z.NameToInfo:
            return cv2.imdecode(np.frombuffer(z.read(f"{wid}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
    return None


def densify(part):
    """(n, 2) polyline -> points every <= 1 px along it."""
    q = np.asarray(part, np.float64)
    if len(q) < 2:
        return q
    seg = np.diff(q, axis=0)
    n = np.maximum(1, np.ceil(np.abs(seg).max(1))).astype(np.int64)
    idx = np.repeat(np.arange(len(seg)), n)
    t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(n, n)
    return np.vstack([q[idx] + seg[idx] * t[:, None], q[-1:]])


def gt_points(curves_json, x0, y0):
    """GT curves (original coordinates, null = gap) -> densified points in crop coordinates, curve index per point."""
    pts, ids = [], []
    for c, curve in enumerate(json.loads(curves_json)):
        part = []
        for p in list(curve) + [None]:
            if p is None:
                if part:
                    d = densify(part)
                    pts.append(d)
                    ids.append(np.full(len(d), c, np.int64))
                part = []
            else:
                part.append(p)
    if not pts:
        return np.zeros((0, 2)), np.zeros(0, np.int64)
    return np.vstack(pts) - np.array([x0, y0], np.float64), np.concatenate(ids)


def assign(ys, xs, P, ids, r, tie):
    """Foreground pixels -> unique (pixel index, curve id) pairs: the nearest curve within r, plus ties."""
    tree = cKDTree(P)
    k = min(K_NEAR, len(P))
    pis, cids = [], []
    for s in range(0, len(ys), CHUNK):
        q = np.stack([xs[s:s + CHUNK], ys[s:s + CHUNK]], 1).astype(np.float64)
        d, j = tree.query(q, k=k, distance_upper_bound=r)
        if d.ndim == 1:
            d, j = d[:, None], j[:, None]
        ok = np.isfinite(d) & (d <= d[:, :1] + tie)
        pi, kk = np.nonzero(ok)
        pis.append(pi + s)
        cids.append(ids[j[pi, kk]])
    if not pis:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    key = np.unique(np.concatenate(pis).astype(np.int64) * 4096 + np.concatenate(cids))
    return key // 4096, key % 4096


def curve_groups(ys, xs, pi, cid):
    """Per curve: the centre of its pixels in each row, as (n, 2) (x, y) sorted by y (link.polylines' input)."""
    order = np.argsort(cid, kind="stable")
    pi, cid = pi[order], cid[order]
    groups = []
    for sel in np.split(pi, np.nonzero(np.diff(cid))[0] + 1):
        if len(sel) == 0:
            continue
        uy, inv = np.unique(ys[sel], return_inverse=True)
        cx = np.rint(np.bincount(inv, xs[sel]) / np.bincount(inv)).astype(np.int64)
        groups.append(np.stack([cx, uy.astype(np.int64)], 1))
    return groups


def run_groups(ry, rs, re_, rr, cc):
    """Per curve: the centre of its whole runs in each row (width-weighted), as (n, 2) (x, y) sorted by y."""
    order = np.lexsort((ry[rr], cc))
    rr, cc = rr[order], cc[order]
    groups = []
    for sel in np.split(rr, np.nonzero(np.diff(cc))[0] + 1):
        if len(sel) == 0:
            continue
        w = (re_[sel] - rs[sel]).astype(np.float64)
        xc = (rs[sel] + re_[sel] - 1) / 2.0
        uy, inv = np.unique(ry[sel], return_inverse=True)
        cx = np.rint(np.bincount(inv, xc * w) / np.bincount(inv, w)).astype(np.int64)
        groups.append(np.stack([cx, uy.astype(np.int64)], 1))
    return groups


def split_at_gaps(curves, gap):
    """Break each curve into separate curves wherever consecutive parts are more than `gap` rows apart (what a
    linker that cannot re-link across long gaps would emit)."""
    out = []
    for parts in curves:
        cur = []
        for q in parts:
            if cur and q[0, 1] - cur[-1][-1, 1] > gap:
                out.append(cur)
                cur = []
            cur.append(q)
        if cur:
            out.append(cur)
    return out


def work(task):
    wid, x0, y0, gt = task
    t = time.time()
    try:
        pr = read_map(wid)
        if pr is None:
            return wid, "[]", "missing", 0, 0, 0.0, time.time() - t, {}
        B = pr >= A.thr
        ys, xs = np.nonzero(B)
        P, ids = gt_points(gt, x0, y0)
        p = DEFAULTS | A.params
        curves, n_rest, share, stats = [], 0, 0.0, {}
        if len(P) and len(ys):
            pi, cid = assign(ys, xs, P, ids, A.r, A.tie)
            took = np.zeros(len(ys), bool)
            if A.level == "pixel":
                curves = polylines(curve_groups(ys, xs, pi, cid), p)
                took[pi] = True
            elif A.level == "segment":
                ry, rs, re_, ptr = find_runs(B)
                ln = (re_ - rs).astype(np.int64)
                run_of = np.repeat(np.arange(len(ln)), ln)
                order, seg_ptr = build_segments(*link_runs(rs, re_, ptr))
                seg_len = np.diff(seg_ptr)
                seg_of_run = np.empty(len(ln), np.int64)
                seg_of_run[order] = np.repeat(np.arange(len(seg_len)), seg_len)
                seg_px = np.bincount(seg_of_run, ln, minlength=len(seg_len))
                uk, cnt = np.unique(seg_of_run[run_of[pi]] * 4096 + cid, return_counts=True)
                ss, cc = uk // 4096, uk % 4096
                top = np.zeros(len(seg_len))
                np.maximum.at(top, ss, cnt / seg_px[ss])
                on = top > 0                    # segments touching an annotated curve
                tot = max(seg_px[on].sum(), 1)
                stats.update(n_seg=len(seg_len), seg_rows_med=float(np.median(seg_len)),
                             purity=float((top[on] * seg_px[on]).sum() / tot),
                             impure_px=float(seg_px[on & (top < 0.8)].sum() / tot))
                keep = cnt >= A.frac * seg_px[ss]
                ss, cc = ss[keep], cc[keep]
                n = seg_len[ss]
                first = np.repeat(seg_ptr[ss], n)
                rr = order[first + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)]
                curves = polylines(run_groups(ry, rs, re_, rr, np.repeat(cc, n)), p)
                took_seg = np.zeros(len(seg_len), bool)
                took_seg[ss] = True
                took = took_seg[seg_of_run[run_of]]
            else:
                ry, rs, re_, _ = find_runs(B)   # row-major, like np.nonzero: pixel k lies in run run_of[k]
                ln = (re_ - rs).astype(np.int64)
                run_of = np.repeat(np.arange(len(ln)), ln)
                uk, cnt = np.unique(run_of[pi] * 4096 + cid, return_counts=True)
                rr, cc = uk // 4096, uk % 4096
                keep = cnt >= A.frac * ln[rr]
                rr, cc = rr[keep], cc[keep]
                curves = polylines(run_groups(ry, rs, re_, rr, cc), p)
                took_run = np.zeros(len(ln), bool)
                took_run[rr] = True
                took = took_run[run_of]
            share = float(took.mean())
            if A.split_gap > 0:
                curves = split_at_gaps(curves, A.split_gap)
        else:
            took = np.zeros(len(ys), bool)
        if A.rest == "link" and (~took).any():
            R = np.zeros_like(B)
            R[ys[~took], xs[~took]] = True
            img = None
            if p["color_w"] > 0:
                img = np.asarray(Image.open(f"{TRAIN}/train_images_{A.batch}/{wid}.tif").convert("RGB"))
            rest = link(R, img, None, **A.params)
            n_rest = len(rest)
            curves = curves + rest
        curves = curves[:300]
        js = json.dumps(to_json_curves(curves, int(x0), int(y0)), separators=(",", ":"))
        return wid, js, "", len(curves), n_rest, share, time.time() - t, stats
    except Exception as e:  # noqa: BLE001  a failed well is written as [] and reported
        return wid, "[]", f"{type(e).__name__}: {e}", 0, 0, 0.0, time.time() - t, {}


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--map", required=True, help="Kaggle output dir with probs_<batch>_*.zip")
    ap.add_argument("--thr", type=int, default=160)
    ap.add_argument("--r", type=float, default=6.0)
    ap.add_argument("--tie", type=float, default=1.0)
    ap.add_argument("--rest", choices=["drop", "link"], default="drop")
    ap.add_argument("--level", choices=["pixel", "run", "segment"], default="pixel")
    ap.add_argument("--frac", type=float, default=0.25, help="--level run: a run's share a curve must own")
    ap.add_argument("--split-gap", type=int, default=0,
                    help="break oracle curves at gaps > this many rows (0: never; the linker coasts 200 rows)")
    ap.add_argument("--batch", default="b12", choices=["b11", "b12"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=62)
    ap.add_argument("--set", nargs="*", default=[])
    A = ap.parse_args()
    A.params = {k: type(DEFAULTS[k])(v) for k, v in (s.split("=") for s in A.set)}
    ZIPS.update({z: None for z in sorted(glob.glob(f"{A.map}/probs_{A.batch}_*.zip"))})
    assert ZIPS, f"no probs_{A.batch}_*.zip in {A.map}"
    out = f"{DATA}/eval/{A.name}"
    os.makedirs(out, exist_ok=True)

    sys.path.insert(0, DATA)
    import metric  # noqa: E402  the competition metric

    sol = pd.read_csv(f"{DATA}/train_curves_{A.batch}.csv", dtype={"id": str})
    crops = pd.read_csv(f"{TRAIN}/crops.csv", dtype={"id": str}).set_index("id")
    if A.limit:
        sol = sol.iloc[: A.limit]
    tasks = [(i, crops.loc[i, "x0"], crops.loc[i, "y0"], c) for i, c in zip(sol.id, sol.curves)]
    tasks.sort(key=lambda x: -crops.loc[x[0], "H"])   # biggest wells first
    seg = np.zeros((200, 40), np.uint8)
    seg[:, 20] = 1
    link(seg)  # compile the numba kernels once before the workers fork
    t = time.time()
    with Pool(A.workers) as pool:
        res = pool.map(work, tasks, chunksize=1)
    link_s = time.time() - t
    sub = pd.DataFrame({"id": [r[0] for r in res], "curves": [r[1] for r in res]})
    sub = sub.set_index("id").loc[sol.id].reset_index()
    errs = [(r[0], r[2]) for r in res if r[2]]
    sol["Usage"] = "Public"
    score = metric.score(sol, sub, "id")
    per = metric.score_per_well(sol, sub, "id")
    pw = pd.DataFrame({"id": [r[0] for r in res], "score": [per.get(r[0]) for r in res],
                       "n_curves": [r[3] for r in res], "n_rest": [r[4] for r in res],
                       "fg_assigned": [r[5] for r in res], "seconds": [r[6] for r in res],
                       "error": [r[2] for r in res]})
    st = pd.DataFrame([r[7] for r in res])
    pw = pd.concat([pw, st], axis=1)
    if len(st.columns):
        print("segments/well median {:.0f}, segment rows median {:.0f}; pixel-weighted purity {:.3f}, pixels in "
              "segments < 80 % pure {:.3f}".format(st.n_seg.median(), st.seg_rows_med.median(), st.purity.mean(),
                                                   st.impure_px.mean()))
    pw.to_csv(f"{out}/per_well.csv", index=False)
    with zipfile.ZipFile(f"{out}/submission.csv.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission.csv", sub.to_csv(index=False))
    json.dump(dict(source="idoracle", batch=A.batch, dir=A.map, thr=A.thr, r=A.r, tie=A.tie, rest=A.rest,
                   level=A.level, frac=A.frac, params=DEFAULTS | A.params, score=score, wells=len(sub)),
              open(f"{out}/params.json", "w"), indent=1)
    print(f"{A.name}: {A.batch} score {score:.4f} over {len(sub)} wells  (work {link_s:.0f} s); "
          f"foreground near an annotated curve {pw.fg_assigned.mean():.3f}; curves/well median "
          f"{pw.n_curves.median():.0f} (rest {pw.n_rest.median():.0f}); errors {len(errs)} {errs[:3]}")


if __name__ == "__main__":
    main()
