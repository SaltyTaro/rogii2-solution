"""Pool two linkers' curves per well, for pipeline/rescore.py to choose pieces from.

  python pipeline/pool_curves.py A B OUT [--split b12|b11|test] [--b-modes RGB]
      b12, b11:  $ROGII_DATA/eval/{A,B}/submission.csv.zip -> eval/OUT/
      test: $ROGII_DATA/subs/{A,B}/submission.csv.zip -> subs/OUT/
Writes OUT/submission.csv.zip (A's curves, then B's, then each --extra's, at most the metric's 300 per well) and
OUT/n_a.csv: n_a = how many curves came from A, n_src = the count from every source ("5,12,7"); rescore.py turns
them into the `src` feature (source index). --extra NAME ...: more sources, for every well. --b-modes: B's curves only for wells whose scan has
one of these PIL modes (b12: crops.csv; test: the TIFF header).

Why: on b12 (v3 maps) the plain tracker scores 0.692 and the colour-layer tracker (link.py layers=1) 0.627, but they
fail on different wells (the per-well best of the two is 0.731). Pooled and rescored: 0.7537, but by scan mode
RGB 0.701 -> 0.762, palette 0.675 -> 0.576 (!), RGBA 0.812 -> 0.789, 1-bit unchanged: so B only for RGB scans
(test has 18 % palette scans against 6 % in b12; public LB 0.7308 when pooled everywhere).
"""
import argparse
import glob
import json
import os
import zipfile

import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
DATA = os.environ.get("ROGII_DATA", "/data/rogii")
MAX_CURVES = 300


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("out")
    p.add_argument("--split", default="b12", choices=["b12", "b11", "test"])
    p.add_argument("--b-modes", nargs="*")
    p.add_argument("--extra", nargs="*", default=[])
    p.add_argument("--cap", type=int, default=MAX_CURVES,
                   help="curves per well in the pool; above 300 only for selector.py, which caps after selecting")
    a = p.parse_args()
    mode = None
    if a.b_modes:
        if a.split != "test":
            mode = pd.read_csv(f"{DATA}/kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")["mode"]
        else:
            mode = pd.Series({os.path.splitext(os.path.basename(f))[0]: Image.open(f).mode
                              for f in glob.glob(f"{DATA}/test_images_0*/*.tif")})
    root = f"{DATA}/eval" if a.split != "test" else f"{DATA}/subs"
    A = pd.read_csv(f"{root}/{a.a}/submission.csv.zip", dtype={"id": str})
    B = pd.read_csv(f"{root}/{a.b}/submission.csv.zip", dtype={"id": str}).set_index("id").curves
    X = [pd.read_csv(f"{root}/{e}/submission.csv.zip", dtype={"id": str}).set_index("id").curves for e in a.extra]
    rows, na = [], []
    for w, ca in zip(A.id, A.curves):
        srcs = [json.loads(ca), json.loads(B.get(w, "[]")) if mode is None or mode.get(w) in a.b_modes else []]
        srcs += [json.loads(x.get(w, "[]")) for x in X]
        allc, counts = [], []
        for c in srcs:   # the cap cuts the last sources first
            c = c[: a.cap - len(allc)]
            allc += c
            counts.append(len(c))
        rows.append((w, json.dumps(allc, separators=(",", ":"))))
        na.append((w, counts[0], ",".join(map(str, counts))))
    out = f"{root}/{a.out}"
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(f"{out}/submission.csv.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission.csv", pd.DataFrame(rows, columns=["id", "curves"]).to_csv(index=False))
    pd.DataFrame(na, columns=["id", "n_a", "n_src"]).to_csv(f"{out}/n_a.csv", index=False)
    n = [len(json.loads(c)) for _, c in rows]
    if mode is not None:
        print(f"B's curves for modes {a.b_modes}: {int(sum(mode.get(w) in a.b_modes for w in A.id))} of {len(A)} wells")
    print(f"pooled {' + '.join([a.a, a.b] + a.extra)} -> {out}: {len(rows)} wells, curves/well median {pd.Series(n).median():.0f}, "
          f"capped at {a.cap}: {sum(x >= a.cap for x in n)} wells")


if __name__ == "__main__":
    main()
