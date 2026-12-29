"""Link and score batch 12 (the local validation split) on the VM; --batch b11 scores b11 (held out by RUN=holdout).

  python pipeline/eval_b12.py gt-inst            # sanity: GT instance masks -> per-instance row centres
  python pipeline/eval_b12.py gt                 # linker upper bound: binary GT mask (mask > 0) -> link()
  python pipeline/eval_b12.py probs DIR [--thr 128]   # Kaggle probs_b12_*.zip in DIR -> threshold -> link()
  options: --name NAME (output folder), --limit N (wells), --set key=value (link() parameters),
           --batch b11|b12 (default b12: the files and the maps of that batch)
           --count gt|probs   also pass a curves-per-pixel map to link(): gt = prep/count_masks.py output,
                              probs = cnt_b12_*.zip in DIR (written by the U-Net kernel next to probs_b12_*.zip)
           --emb              also pass the U-Net v7 identity embeddings (emb_b12_*.zip in DIR: per-run tables) to
                              link(); they are used when emb_w > 0 (e.g. --set emb_w=5)

Writes $ROGII_DATA/eval/<name>/: submission.csv.zip, per_well.csv, params.json, and prints the score.
Coordinates: b12 maps are zone crops, so crops.csv x0, y0 are added back.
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

Image.MAX_IMAGE_PIXELS = None

sys.path.insert(0, os.path.dirname(__file__))
from link import DEFAULTS, link, to_json_curves, warmup  # noqa: E402

DATA = os.environ.get("ROGII_DATA", "/data/rogii")
TRAIN = f"{DATA}/kaggle_ds/train-zone"
COUNTS = f"{DATA}/kaggle_ds/train-count"
ARGS = None
ZIPS = {}
CZIPS = {}
EZIPS = {}


def read_emb(zips, wid, emb_q=24.0):
    """The v7 kernel's per-run embedding table of a well: (y, x0, x1, vals uint8, emb_q), or None."""
    import io
    for zp in zips:
        z = zips[zp] or zipfile.ZipFile(zp)
        zips[zp] = z
        if f"{wid}.npz" in z.NameToInfo:
            d = np.load(io.BytesIO(z.read(f"{wid}.npz")))
            return d["y"], d["x0"], d["x1"], d["vals"], emb_q
    return None


def read_zipped(zips, wid):
    for zp in zips:
        z = zips[zp] or zipfile.ZipFile(zp)
        zips[zp] = z
        if f"{wid}.png" in z.NameToInfo:
            return cv2.imdecode(np.frombuffer(z.read(f"{wid}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
    return None


def load_count(wid):
    if ARGS.count == "gt":
        return cv2.imread(f"{COUNTS}/train_counts_{ARGS.batch}/{wid}.png", cv2.IMREAD_UNCHANGED)
    if ARGS.count == "probs":
        return read_zipped(CZIPS, wid)
    return None


def load_map(wid):
    if ARGS.source in ("gt", "gt-inst"):
        m = cv2.imread(f"{TRAIN}/train_masks_{ARGS.batch}/{wid}.png", cv2.IMREAD_UNCHANGED)
        return m if ARGS.source == "gt-inst" else (m > 0)
    pr = read_zipped(ZIPS, wid)
    return None if pr is None else pr >= ARGS.thr


def inst_curves(m):
    """GT instance mask -> one curve per instance: the centre of the instance's pixels in each row."""
    curves = []
    for k in range(1, int(m.max()) + 1):
        ys, xs = np.nonzero(m == k)
        if len(ys) == 0:
            continue
        uy, inv = np.unique(ys, return_inverse=True)
        cx = np.rint(np.bincount(inv, xs) / np.bincount(inv)).astype(np.int64)
        brk = np.nonzero(np.diff(uy) > 1)[0] + 1
        curves.append([np.stack([a, b], 1) for a, b in zip(np.split(cx, brk), np.split(uy, brk))])
    return curves


def work(task):
    wid, x0, y0, x1, y1 = (task[0], *map(int, task[1:]))
    t = time.time()
    try:
        m = load_map(wid)
        if m is None:
            return wid, "[]", "missing", 0, time.time() - t
        img = None
        if (DEFAULTS | ARGS.params)["color_w"] > 0:
            img = np.asarray(Image.open(f"{DATA}/train_images_{ARGS.batch}/{wid}.tif" if ARGS.full == "frame" else
                                        f"{TRAIN}/train_images_{ARGS.batch}/{wid}.tif").convert("RGB"))
        K = load_count(wid) if ARGS.count else None
        E = read_emb(EZIPS, wid, ARGS.emb_q) if ARGS.emb else None
        if ARGS.full == "crop":      # the full-frame maps and tables cut to the zone crop: the decoder sees a crop
            m = m[y0:y1, x0:x1]
            if K is not None:
                K = K[y0:y1, x0:x1]
            if E is not None:
                ey, e0, e1, ev, q = E
                e0, e1 = e0.astype(np.int64), e1.astype(np.int64)
                k = (ey >= y0) & (ey < y1) & (e1 >= x0) & (e0 < x1)
                E = ((ey[k] - y0).astype(ey.dtype), (np.maximum(e0[k], x0) - x0).astype(np.int16),
                     (np.minimum(e1[k], x1 - 1) - x0).astype(np.int16), ev[k], q)
        elif ARGS.full == "frame":   # original coordinates already
            x0 = y0 = 0
        curves = inst_curves(m) if ARGS.source == "gt-inst" else link(m, img, K, E, **ARGS.params)
        js = json.dumps(to_json_curves(curves, int(x0), int(y0)), separators=(",", ":"))
        return wid, js, "", len(curves), time.time() - t
    except Exception as e:  # noqa: BLE001  a failed well is written as [] and reported
        return wid, "[]", f"{type(e).__name__}: {e}", 0, time.time() - t


def main():
    global ARGS
    p = argparse.ArgumentParser()
    p.add_argument("source", choices=["gt", "gt-inst", "probs"])
    p.add_argument("dir", nargs="?")
    p.add_argument("--thr", type=int, default=128)
    p.add_argument("--name")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=62)
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--count", choices=["gt", "probs"])
    p.add_argument("--batch", default="b12", choices=["b11", "b12"])
    p.add_argument("--full", choices=["frame", "crop"],
                   help="DIR holds maps of the FULL scans (probs_<batch>full_*.zip, kernel RUN infer_*_full): frame = "
                        "decode the whole scan, as on test; crop = cut maps and tables to the zone crop first")
    p.add_argument("--emb", action="store_true", help="pass DIR's emb_<batch>_*.zip embeddings to link()")
    p.add_argument("--emb-q", type=float, default=24.0, help="the kernel's emb_q (vals = embedding * emb_q + 128)")
    ARGS = p.parse_args()
    ARGS.params = {k: type(DEFAULTS[k])(v) for k, v in (s.split("=") for s in ARGS.set)}
    tag = ARGS.batch + ("full" if ARGS.full else "")
    if ARGS.source == "probs":
        ZIPS.update({z: None for z in sorted(glob.glob(f"{ARGS.dir}/probs_{tag}_*.zip"))})
        assert ZIPS, f"no probs_{tag}_*.zip in {ARGS.dir}"
    if ARGS.count == "probs":
        CZIPS.update({z: None for z in sorted(glob.glob(f"{ARGS.dir}/cnt_{ARGS.batch}_*.zip"))})
        assert CZIPS, f"no cnt_{ARGS.batch}_*.zip in {ARGS.dir}"
    if ARGS.emb:
        EZIPS.update({z: None for z in sorted(glob.glob(f"{ARGS.dir}/emb_{tag}_*.zip"))})
        assert EZIPS, f"no emb_{tag}_*.zip in {ARGS.dir}"
    name = ARGS.name or ARGS.source
    out = f"{DATA}/eval/{name}"
    os.makedirs(out, exist_ok=True)

    sys.path.insert(0, DATA)
    import metric  # the competition metric, from the competition files

    sol = pd.read_csv(f"{DATA}/train_curves_{ARGS.batch}.csv", dtype={"id": str})
    crops = pd.read_csv(f"{TRAIN}/crops.csv", dtype={"id": str}).set_index("id")
    if ARGS.limit:
        sol = sol.iloc[: ARGS.limit]
    tasks = [(i, crops.loc[i, "x0"], crops.loc[i, "y0"], crops.loc[i, "x1"], crops.loc[i, "y1"]) for i in sol.id]
    warmup()  # compile the numba kernels once here; workers fork with them (no cache races)
    t = time.time()
    with Pool(ARGS.workers) as pool:
        res = pool.map(work, tasks, chunksize=1)
    link_s = time.time() - t
    sub = pd.DataFrame({"id": [r[0] for r in res], "curves": [r[1] for r in res]})
    errs = [(r[0], r[2]) for r in res if r[2]]
    sol["Usage"] = "Public"
    t = time.time()
    score = metric.score(sol, sub, "id")
    per = metric.score_per_well(sol, sub, "id")
    pw = pd.DataFrame({"id": [r[0] for r in res], "score": [per.get(r[0]) for r in res],
                       "n_curves": [r[3] for r in res], "n_gt": [len(json.loads(c)) for c in sol.curves],
                       "seconds": [r[4] for r in res], "error": [r[2] for r in res]})
    pw.to_csv(f"{out}/per_well.csv", index=False)
    with zipfile.ZipFile(f"{out}/submission.csv.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission.csv", sub.to_csv(index=False))
    json.dump(dict(source=ARGS.source, batch=ARGS.batch, dir=ARGS.dir, thr=ARGS.thr, count=ARGS.count, params=DEFAULTS | ARGS.params, score=score,
                   wells=len(sub)), open(f"{out}/params.json", "w"), indent=1)
    print(f"{name}: {ARGS.batch} score {score:.4f} over {len(sub)} wells  (link {link_s:.0f} s, metric {time.time() - t:.0f} s)")
    print(f"curves/well: predicted median {pw.n_curves.median():.0f}, GT median {pw.n_gt.median():.0f}; "
          f"errors {len(errs)} {errs[:3]}")
    print("per-well score quantiles 10/25/50/75/90:",
          pw.score.dropna().quantile([.1, .25, .5, .75, .9]).round(3).tolist())


if __name__ == "__main__":
    main()
