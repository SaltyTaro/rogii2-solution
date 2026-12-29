"""Test wells that come out EMPTY because the image is shorter than the linkers' min_rows (audit 2026-12-01; VM).

Every linker / decoder keeps a curve only if it covers min_rows = 700 distinct rows (link.py polylines). Two test scans
are shorter than that (e9efcb2a 850 x 641, 14a33b07 1800 x 760): the maps show curves, no source can emit one, the
pool is empty and the wells are submitted as [] (score 0 if they hold an annotated curve; a well is 1 / 1000 of the
test score). Here those wells are decoded on their own with min_rows scaled to the image.

  python experiments/short_wells.py decode BASE RUN_DIR PARAMS_JSON OUT [--frac 0.3] [--floor 100]
      for every well that is empty in subs/BASE: link(RUN_DIR's test map >= 160, embeddings) with PARAMS_JSON's
      decoder config and min_rows = min(700, max(floor, frac x image height)); writes subs/OUT (all other wells [])
  python experiments/short_wells.py merge BASE EXTRA OUT
      subs/BASE with its empty cells filled from subs/EXTRA -> subs/OUT (then experiments/check_sub.py)
"""
import argparse
import glob
import json
import os
import sys
import zipfile

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
DATA = os.environ.get("ROGII_DATA", "/data/rogii")


def read_sub(name):
    return pd.read_csv(f"{DATA}/subs/{name}/submission.csv.zip", dtype={"id": str}).set_index("id").curves


def write_sub(name, cells):
    out = f"{DATA}/subs/{name}"
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(f"{out}/submission.csv.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission.csv", pd.DataFrame({"id": list(cells.index), "curves": list(cells.values)}).to_csv(index=False))
    return f"{out}/submission.csv.zip"


def cmd_decode(a):
    import eval_b12 as E
    from link import link, to_json_curves, warmup
    base = read_sub(a.base)
    empty = [w for w, c in base.items() if not isinstance(c, str) or len(json.loads(c)) == 0]
    params = json.load(open(a.params))["params"]
    paths = {os.path.basename(p)[:-4]: p for p in glob.glob(f"{DATA}/**/test_images_*/*.tif", recursive=True)}
    Z = {z: None for z in sorted(glob.glob(f"{a.run_dir}/probs_test_*.zip"))}
    EZ = {z: None for z in sorted(glob.glob(f"{a.run_dir}/emb_test_*.zip"))}
    assert Z and EZ, f"no test maps / tables in {a.run_dir}"
    warmup()
    out = pd.Series("[]", index=base.index)
    print(f"{a.base}: {len(empty)} empty wells: {empty}")
    for wid in empty:
        pr = E.read_zipped(Z, wid)
        if pr is None:
            print(f"   {wid}: no map")
            continue
        img = np.asarray(Image.open(paths[wid]).convert("RGB"))
        H = pr.shape[0]
        mr = int(min(700, max(a.floor, a.frac * H)))
        curves = link(pr >= 160, img, None, E.read_emb(EZ, wid), **dict(params, min_rows=mr))
        out[wid] = json.dumps(to_json_curves(curves, 0, 0), separators=(",", ":"))
        print(f"   {wid}: image {pr.shape[1]} x {H}, min_rows {mr} -> {len(curves)} curves: "
              + "; ".join(f"rows {int(np.concatenate(c)[:, 1].min())}-{int(np.concatenate(c)[:, 1].max())}" for c in curves))
    print("wrote", write_sub(a.out, out))


def cmd_merge(a):
    base, extra = read_sub(a.base), read_sub(a.extra)
    out = base.copy()
    n = 0
    for w, c in base.items():
        if (not isinstance(c, str) or len(json.loads(c)) == 0) and isinstance(extra.get(w), str) and len(json.loads(extra[w])):
            out[w] = extra[w]
            n += 1
            print(f"   {w}: {len(json.loads(extra[w]))} curves from {a.extra}")
    changed = int((out != base).sum())
    assert changed == n
    print(f"{a.base} + {a.extra}: {n} empty wells filled, {len(out) - n} wells untouched; wrote", write_sub(a.out, out))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("decode")
    d.add_argument("base")
    d.add_argument("run_dir")
    d.add_argument("params")
    d.add_argument("out")
    d.add_argument("--frac", type=float, default=0.3)
    d.add_argument("--floor", type=int, default=100)
    m = sp.add_parser("merge")
    m.add_argument("base")
    m.add_argument("extra")
    m.add_argument("out")
    a = ap.parse_args()
    cmd_decode(a) if a.cmd == "decode" else cmd_merge(a)


if __name__ == "__main__":
    main()
