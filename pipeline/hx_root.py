"""An alternative data root in which "b12" means b12 + the hx wells (the held-out zoo, 2026-12-07; VM).

  python pipeline/hx_root.py build ALT [--wells both|b12|hx] [--full]
  python pipeline/hx_root.py maps ALT NAME --b12 DIR [--hx DIR] [--test DIR] [--full DIR]
  python pipeline/hx_root.py export ALT NAME [NEW]     ALT/eval/NAME's b12 wells -> the main root's eval/NEW

Why: every learned stage after the U-Nets is fitted on b12, the only wells no deployed model trained on. The
held-out zoo (kernels/unet/unet.py RUNs h6c ... hcnt) repeats those models with ~1,073 more wells held out ("hx":
b10, b11 and the palette / 1-bit wells of b01-b09 whose id ends in 0, 1 or 2) and infers hx. Every b12-side script
finds its wells through $ROGII_DATA: train_curves_b12.csv, kaggle_ds/train-zone/{crops.csv, train_images_b12/,
train_masks_b12/}, kaggle_ds/train-count/train_counts_b12/ and a maps folder's {probs,cnt,emb}_b12_*.zip. `build`
makes a root ALT where those hold the chosen wells (symlinks to the real files, crops.csv with batch = b12 for
them, the curve rows of their batches), so that with ROGII_DATA=ALT the scripts run unchanged on ~1,490 wells.
`maps` makes ALT/kaggle_outputs/NAME from the deployed model's b12 (and test) zips and the held-out model's hx zips
(named *_b12_hx*.zip there, which the scripts' globs take).

--full (2026-12-08): the wells as FULL SCANS in place of zone crops, as the test images are: image and mask links
to the competition's own files, crops.csv rows with zero offsets and the scan's size, and `maps --full DIR` takes
DIR's *_b12full_*.zip (full-frame maps and tables in original coordinates, unet.py RUNs infer_full_*) as the b12
zips, and --hx is then a folder of *_hxfull_*.zip (RUNs infer_fullh_*). Labels are unchanged (pieces the metric does not score in the zone stay unlabelled), but every count, context
and neighbour a later stage sees is then what it sees on test. No count masks in such a root.

eval/, subs/ and rounds/ of ALT start empty (the lock-box lists and the 415-well list are copied); results of
the two roots never mix. ALT/wells_b12.txt and wells_hx.txt list the two parts.
"""
import argparse
import glob
import os
import shutil
import sys

import pandas as pd

MAIN = os.environ.get("ROGII_MAIN", "/data/rogii")


def hx_mask(c):
    """The rule of kernels/unet/unet.py load_wells (CFG hx)."""
    return c.batch.isin(["b10", "b11"]) | (c["mode"].isin(["P", "1"]) & ~c.batch.isin(["b10", "b11", "b12"])
                                           & c.id.str[-1].isin(list("012")))


def link(src, dst):
    assert os.path.exists(src), src
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)


def build(a):
    alt = a.alt
    assert os.path.abspath(alt) != os.path.abspath(MAIN)
    tz, tc = f"{alt}/kaggle_ds/train-zone", f"{alt}/kaggle_ds/train-count"
    for d in (f"{tz}/train_images_b12", f"{tz}/train_masks_b12", f"{tc}/train_counts_b12", f"{alt}/eval", f"{alt}/subs",
              f"{alt}/rounds/x9_all415", f"{alt}/kaggle_outputs"):
        os.makedirs(d, exist_ok=True)
    c = pd.read_csv(f"{MAIN}/kaggle_ds/train-zone/crops.csv", dtype={"id": str})
    hx = hx_mask(c)
    b12 = c.batch == "b12"
    sel = {"both": hx | b12, "b12": b12, "hx": hx}[a.wells]
    for i, b in zip(c.id[sel], c.batch[sel]):
        if a.full:
            link(f"{MAIN}/train_images_{b}/{i}.tif", f"{tz}/train_images_b12/{i}.tif")
            link(f"{MAIN}/train_masks_{b}/{i}.png", f"{tz}/train_masks_b12/{i}.png")
            continue
        link(f"{MAIN}/kaggle_ds/train-zone/train_images_{b}/{i}.tif", f"{tz}/train_images_b12/{i}.tif")
        link(f"{MAIN}/kaggle_ds/train-zone/train_masks_{b}/{i}.png", f"{tz}/train_masks_b12/{i}.png")
        link(f"{MAIN}/kaggle_ds/train-count/train_counts_{b}/{i}.png", f"{tc}/train_counts_b12/{i}.png")
    real = c.batch.copy()
    c2 = c.copy()
    c2.loc[sel, "batch"] = "b12"
    c2.loc[~sel & b12, "batch"] = "b12x"   # --wells hx: the real b12 is not this root's b12
    # hx has 4 greyscale scans (mode L; b12 has none). Scripts that weight scan modes to the test mix look the mode
    # up in a four-mode table (refine.py died on 'L' at the end of the dry run): in this root they count as palette
    # scans, which is how every stage treats them anyway (no colour layers: pool_curves.py --b-modes RGB).
    c2.loc[sel & (c2["mode"] == "L"), "mode"] = "P"
    if a.full:                               # the "crop" is the whole scan
        c2.loc[sel, ["x0", "y0"]] = 0
        c2.loc[sel, "x1"], c2.loc[sel, "y1"] = c2.W[sel], c2.H[sel]
    c2.to_csv(f"{tz}/crops.csv", index=False)
    parts = []
    for b in ["b12"] + sorted(set(real[sel]) - {"b12"}):   # b12's rows first, in their order
        ids = set(c.id[sel & (real == b)])
        if not ids:
            continue
        s = pd.read_csv(f"{MAIN}/train_curves_{b}.csv", dtype=str)
        s = s[s.id.isin(ids)]
        assert len(s) == len(ids), (b, len(s), len(ids))
        parts.append(s if b == "b12" else s.sort_values("id"))
        print(f"{b}: {len(s)} wells", flush=True)
    sol = pd.concat(parts, ignore_index=True)
    assert sol.id.is_unique
    sol.to_csv(f"{alt}/train_curves_b12.csv", index=False)
    for f in ("metric.py", "metric_native.rs", "sample_submission.csv", "test_images_01", "test_images_02"):
        link(f"{MAIN}/{f}", f"{alt}/{f}")
    for f in glob.glob(f"{MAIN}/rounds/lockbox-*.txt") + [f"{MAIN}/rounds/x9_all415/wells.csv"]:
        shutil.copy(f, f.replace(MAIN, alt))
    open(f"{alt}/wells_b12.txt", "w").write("\n".join(c.id[sel & b12]) + "\n")
    open(f"{alt}/wells_hx.txt", "w").write("\n".join(c.id[sel & hx]) + "\n")
    m = c[sel].assign(part=["hx" if h else "b12" for h in hx[sel]]).groupby(["part", "mode"]).size().unstack(fill_value=0)
    print(f"{alt}: {int(sel.sum())} wells as b12\n{m.to_string()}")


def maps(a):
    out = f"{a.alt}/kaggle_outputs/{a.name}"
    os.makedirs(out, exist_ok=True)
    n = dict(b12=0, hx=0, test=0)
    assert os.path.abspath(a.alt) != os.path.abspath(MAIN)
    for f in sorted(glob.glob(f"{out}/*_b12_*.zip")):   # a rebuilt folder never mixes crop and full-frame zips
        assert os.path.islink(f), f"{f} is a real file: {out} is not a folder of an alternative root"
        os.remove(f)
    for f in sorted(glob.glob(f"{a.full}/*_b12full_*.zip") if a.full else glob.glob(f"{a.b12}/*_b12_*.zip")):
        link(f, f"{out}/{os.path.basename(f).replace('_b12full_', '_b12_full_', 1)}")
        n["b12"] += 1
    tag = "hxfull" if a.full else "hx"   # --full: the held-out model's maps of the hx wells' full scans
    for f in sorted(glob.glob(f"{a.hx}/*_{tag}_*.zip")) if a.hx else []:
        link(f, f"{out}/{os.path.basename(f).replace(f'_{tag}_', f'_b12_{tag}', 1)}")
        n["hx"] += 1
    if a.hx and not n["hx"]:   # allowed: the zips of a held-out run are deleted once its decode exists
        print(f"note: no *_{tag}_*.zip in {a.hx}")
    for f in sorted(glob.glob(f"{a.test or a.b12}/*_test_*.zip")):
        link(f, f"{out}/{os.path.basename(f)}")
        n["test"] += 1
    if os.path.exists(f"{a.b12}/cfg.json"):
        link(f"{a.b12}/cfg.json", f"{out}/cfg.json")
    assert n["b12"], f"no b12 zips in {a.full or a.b12}"
    print(f"{out}: {n}")


def export(a):
    """The 415 b12 wells of an ALT eval file (submission.csv.zip, and n_a.csv if there) as an eval folder of the
    main root, for the stages that stay on b12 (stack_pool.sh)."""
    import zipfile
    ids = open(f"{a.alt}/wells_b12.txt").read().split()
    src, dst = f"{a.alt}/eval/{a.name}", f"{MAIN}/eval/{a.new or a.name}"
    assert os.path.abspath(src) != os.path.abspath(dst)
    os.makedirs(dst, exist_ok=True)
    s = pd.read_csv(f"{src}/submission.csv.zip", dtype={"id": str}).set_index("id")
    s = s.reindex(ids).reset_index()
    assert s.curves.notna().all(), "a b12 well is missing"
    with zipfile.ZipFile(f"{dst}/submission.csv.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission.csv", s.to_csv(index=False))
    if os.path.exists(f"{src}/n_a.csv"):
        n = pd.read_csv(f"{src}/n_a.csv", dtype=str).set_index("id")
        n.reindex(ids).reset_index().to_csv(f"{dst}/n_a.csv", index=False)
    print(f"{dst}: {len(s)} wells from {src}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("alt")
    b.add_argument("--wells", default="both", choices=["both", "b12", "hx"])
    b.add_argument("--full", action="store_true", help="full scans in place of zone crops")
    m = sp.add_parser("maps")
    m.add_argument("alt")
    m.add_argument("name")
    m.add_argument("--b12", required=True, help="the deployed model's run folder (its *_b12_*.zip, *_test_*.zip)")
    m.add_argument("--hx", help="the held-out model's run folder (its *_hx_*.zip)")
    m.add_argument("--test", help="another folder for the *_test_*.zip (default: --b12's)")
    m.add_argument("--full", help="a folder of *_b12full_*.zip (full-frame b12 maps) to use as the b12 zips")
    e = sp.add_parser("export")
    e.add_argument("alt")
    e.add_argument("name")
    e.add_argument("new", nargs="?")
    a = ap.parse_args()
    {"build": build, "maps": maps, "export": export}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
