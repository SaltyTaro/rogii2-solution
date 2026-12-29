"""Test submission from a Kaggle run's probability maps (run on the VM).

  python pipeline/make_submission.py DIR --name NAME [--thr 128] [--set k=v ...] [--count] [--emb] [--submit "message"]
  --count: also pass the U-Net's curves-per-pixel map (cnt_test_*.zip in DIR) to link()
  --emb:   also pass the U-Net v7 identity embeddings (emb_test_*.zip in DIR) to link() (used when emb_w > 0)

DIR holds probs_test_*.zip (P(curve) over the full test images). Every test well is linked, using the scan's
ink colour, and each row is checked with the metric's own parser. The script writes
$ROGII_DATA/subs/<name>/submission.csv.zip and, with --submit, uploads it. A well that fails or has no map is
written as [] and reported, because a missing well would score 0 anyway.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
import zipfile
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from link import DEFAULTS, link, to_json_curves, warmup  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
DATA = os.environ.get("ROGII_DATA", "/data/rogii")
COMP = "rogii-2-wellbore-curve-tracing"
ARGS = None
INDEX = {}   # well id -> zip path
CINDEX = {}  # well id -> count zip path
EINDEX = {}  # well id -> embedding zip path
ZIPS = {}


def work(wid):
    t = time.time()
    try:
        zp = INDEX.get(wid)
        if zp is None:
            return wid, "[]", "no probability map", 0
        z = ZIPS.get(zp) or zipfile.ZipFile(zp)
        ZIPS[zp] = z
        pr = cv2.imdecode(np.frombuffer(z.read(f"{wid}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        K = None
        if ARGS.count and wid in CINDEX:   # a well without a count map is linked without one
            cz = ZIPS.get(CINDEX[wid]) or zipfile.ZipFile(CINDEX[wid])
            ZIPS[CINDEX[wid]] = cz
            K = cv2.imdecode(np.frombuffer(cz.read(f"{wid}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        E = None
        if ARGS.emb and wid in EINDEX:   # a well without embeddings is linked without them
            import io
            ez = ZIPS.get(EINDEX[wid]) or zipfile.ZipFile(EINDEX[wid])
            ZIPS[EINDEX[wid]] = ez
            d = np.load(io.BytesIO(ez.read(f"{wid}.npz")))
            E = (d["y"], d["x0"], d["x1"], d["vals"], ARGS.emb_q)
        img = None
        if (DEFAULTS | ARGS.params)["color_w"] > 0:
            path = glob.glob(f"{DATA}/test_images_0*/{wid}.tif")[0]
            img = np.asarray(Image.open(path).convert("RGB"))
            assert img.shape[:2] == pr.shape, f"map {pr.shape} vs image {img.shape[:2]}"
        curves = link(pr >= ARGS.thr, img, K, E, **ARGS.params)
        return wid, json.dumps(to_json_curves(curves), separators=(",", ":")), "", time.time() - t
    except Exception as e:  # noqa: BLE001
        return wid, "[]", f"{type(e).__name__}: {e}", time.time() - t


def main():
    global ARGS
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--name", required=True)
    p.add_argument("--thr", type=int, default=128)
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--workers", type=int, default=62)
    p.add_argument("--submit")
    p.add_argument("--count", action="store_true")
    p.add_argument("--emb", action="store_true")
    p.add_argument("--emb-q", type=float, default=24.0, help="the kernel's emb_q (vals = embedding * emb_q + 128)")
    ARGS = p.parse_args()
    ARGS.params = {k: type(DEFAULTS[k])(v) for k, v in (s.split("=") for s in ARGS.set)}
    for zp in sorted(glob.glob(f"{ARGS.dir}/probs_test_*.zip")):
        with zipfile.ZipFile(zp) as z:
            INDEX.update({n[:-4]: zp for n in z.namelist()})
    if ARGS.count:
        for zp in sorted(glob.glob(f"{ARGS.dir}/cnt_test_*.zip")):
            with zipfile.ZipFile(zp) as z:
                CINDEX.update({n[:-4]: zp for n in z.namelist()})
        assert CINDEX, f"--count: no cnt_test_*.zip in {ARGS.dir}"
    if ARGS.emb:
        for zp in sorted(glob.glob(f"{ARGS.dir}/emb_test_*.zip")):
            with zipfile.ZipFile(zp) as z:
                EINDEX.update({n[:-4]: zp for n in z.namelist()})
        assert EINDEX, f"--emb: no emb_test_*.zip in {ARGS.dir}"
        print(f"embeddings for {len(EINDEX)} test wells", flush=True)
    ids = pd.read_csv(f"{DATA}/sample_submission.csv", dtype={"id": str}).id.tolist()
    print(f"{len(INDEX)} probability maps for {len(ids)} test wells", flush=True)

    warmup()  # compile numba once before forking
    t = time.time()
    with Pool(ARGS.workers) as pool:
        res = pool.map(work, ids, chunksize=1)
    sub = pd.DataFrame({"id": [r[0] for r in res], "curves": [r[1] for r in res]})

    sys.path.insert(0, DATA)
    import metric
    bad = []
    for wid, cell in zip(sub.id, sub.curves):  # the metric's own submission checks, row by row
        try:
            metric._parse_curves(cell, metric.ParticipantVisibleError, f"well {wid}")
        except metric.ParticipantVisibleError as e:
            bad.append((wid, str(e)))
    errs = [(r[0], r[2]) for r in res if r[2]]
    n_curves = [len(json.loads(c)) for c in sub.curves]
    out = f"{DATA}/subs/{ARGS.name}"
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(f"{out}/submission.csv.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission.csv", sub.to_csv(index=False))
    json.dump(dict(dir=ARGS.dir, thr=ARGS.thr, count=ARGS.count, params=DEFAULTS | ARGS.params, errors=errs, invalid=bad),
              open(f"{out}/params.json", "w"), indent=1)
    print(f"linked {len(sub)} wells in {time.time() - t:.0f} s; curves/well median {np.median(n_curves):.0f}, "
          f"max {max(n_curves)}; empty {sum(n == 0 for n in n_curves)}; errors {len(errs)} {errs[:3]}")
    print(f"invalid rows (metric parser): {len(bad)} {bad[:3]}")
    print(f"wrote {out}/submission.csv.zip ({os.path.getsize(f'{out}/submission.csv.zip') / 1e6:.0f} MB)")
    if bad:
        sys.exit("not submitting: invalid rows")
    if ARGS.submit:
        subprocess.run([sys.executable, "-m", "kaggle", "competitions", "submit", "-c", COMP,
                        "-f", f"{out}/submission.csv.zip", "-m", ARGS.submit], check=True)


if __name__ == "__main__":
    main()
