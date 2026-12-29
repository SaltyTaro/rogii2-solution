"""Build the PRIVATE Kaggle datasets that stand in for the competition mount.

Why: the competition has no Code tab, so a notebook can't attach its data (checked 2026-11-18 and -19).
We upload the data ourselves. These datasets must stay PRIVATE (owner-only). Rules 4b forbid making the
data available to anyone who isn't participating. Never make them public, and never share them outside the team.

  rogii-test        test_images_01/, test_images_02/: byte-identical to the competition files,
                               plus sample_submission.csv, metric.py, AGENTS.md, train_manifest.csv
  rogii-train-zone  train images and masks cropped to the bounding box of each well's zone
                               rectangles plus MARGIN px. Labels are complete only inside the zone, and only
                               the zone is scored. Pixel-lossless: RGB/RGBA/L are re-encoded as deflate+predictor
                               TIFF (~30 % smaller than the original LZW); palette and 1-bit keep their original codec.
                               crops.csv: id,batch,mode,H,W,x0,y0,x1,y1, where original (x, y) = crop (x, y) + (x0, y0).
                               train_curves_bXX.csv are unchanged, so their coordinates are ORIGINAL ones.

Every written crop is read back and checked: the mode matches and PIL convert("RGB") is identical to the
original crop's. Masks must be pixel-identical.

Run on the VM (bash infra/azure/vm.sh run|job ...):
  python prep/kaggle_datasets.py crop [--limit N]   # -> $ROGII_DATA/kaggle_ds/train-zone/
  python prep/kaggle_datasets.py stage test|train|count   # stored zips + metadata -> $ROGII_DATA/kaggle_ds/upload-<slug>/
  python prep/kaggle_datasets.py upload test|train|count  # kaggle datasets create (private by default)
  (count = rogii-train-count, the curves-per-pixel masks of prep/count_masks.py)
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
import tifffile
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
DATA = os.environ.get("ROGII_DATA", "/data/rogii")
OUT = os.path.join(DATA, "kaggle_ds")
TRAIN = os.path.join(OUT, "train-zone")
OWNER = ""
MARGIN = 64
BATCHES = [f"b{i:02d}" for i in range(1, 13)]
SUBTITLE = "Private copy for notebooks: the competition data can't be attached"
DATASETS = {
    "test": dict(slug="rogii-test", title="ROGII test images (private copy)", src=DATA,
                 dirs=["test_images_01", "test_images_02"],
                 files=["sample_submission.csv", "metric.py", "AGENTS.md", "train_manifest.csv"]),
    "train": dict(slug="rogii-train-zone", title="ROGII train zone crops (private copy)", src=TRAIN,
                  dirs=[f"train_{k}_{b}" for b in BATCHES for k in ("images", "masks")],
                  files=["crops.csv", "README.md", "metric.py", "train_manifest.csv"]
                  + [f"train_curves_{b}.csv" for b in BATCHES]),
    # curves per pixel in the train-zone crop frame, from prep/count_masks.py (derived from the labels: private)
    "count": dict(slug="rogii-train-count", title="ROGII train curve-count masks (private copy)",
                  src=os.path.join(OUT, "train-count"), dirs=[f"train_counts_{b}" for b in BATCHES],
                  files=["count_stats.csv"]),
}
README = f"""# ROGII train zone crops: private copy, do not share

This is a private copy of the `rogii-2-wellbore-curve-tracing` training data. It exists because the
competition has no Code tab, so notebooks can't attach the competition data.

* `train_images_bXX/<id>.tif`: the scan cropped to the bounding box of the well's `zone` rectangles, plus
  {MARGIN} px on each side, clipped to the image. Pixel-lossless. RGB, RGBA and L images are deflate+predictor
  TIFF; palette and 1-bit images keep their original codec. Open with `PIL.Image.open(f).convert("RGB")`,
  as you would the originals.
* `train_masks_bXX/<id>.png`: the mask, cropped with the same box.
* `crops.csv`: `id,batch,mode,H,W,x0,y0,x1,y1`. `H,W` is the ORIGINAL size, and the crop is `[y0:y1, x0:x1]`.
  An original coordinate (x, y) maps to crop coordinate (x - x0, y - y0).
* `train_curves_bXX.csv`: unchanged, so curves and zones are in ORIGINAL coordinates. Subtract `x0, y0`.
"""


def zone_box(zone, W, H):
    q = np.asarray(json.loads(zone), float).reshape(-1, 4)
    xs, ys = q[:, [0, 2]], q[:, [1, 3]]
    x0, x1 = int(max(0, np.floor(xs.min()) - MARGIN)), int(min(W, np.ceil(xs.max()) + MARGIN))
    y0, y1 = int(max(0, np.floor(ys.min()) - MARGIN)), int(min(H, np.ceil(ys.max()) + MARGIN))
    if x1 <= x0 or y1 <= y0:  # zone entirely off the image: keep everything
        return 0, 0, W, H
    return x0, y0, x1, y1


def write_image(crop, path):
    if crop.mode in ("RGB", "RGBA", "L"):
        kw = dict(photometric="minisblack") if crop.mode == "L" else dict(photometric="rgb")
        if crop.mode == "RGBA":
            kw["extrasamples"] = ["unassalpha"]
        tifffile.imwrite(path, np.asarray(crop), compression="zlib", compressionargs={"level": 6},
                         predictor=True, rowsperstrip=32, **kw)
    elif crop.mode == "1":
        crop.save(path, format="TIFF", compression="group4")
    elif crop.mode == "P":
        crop.save(path, format="TIFF", compression="tiff_lzw")
    else:
        raise ValueError(f"unexpected image mode {crop.mode}")


def crop_one(task):
    wid, batch, zone = task
    src, msrc = f"{DATA}/train_images_{batch}/{wid}.tif", f"{DATA}/train_masks_{batch}/{wid}.png"
    dst, mdst = f"{TRAIN}/train_images_{batch}/{wid}.tif", f"{TRAIN}/train_masks_{batch}/{wid}.png"
    im = Image.open(src)
    W, H = im.size
    box = zone_box(zone, W, H)
    crop = im.crop(box)
    crop.load()
    write_image(crop, dst + ".tmp")
    back = Image.open(dst + ".tmp")
    assert back.mode == crop.mode and back.size == crop.size, f"mode/size {back.mode}{back.size} vs {crop.mode}{crop.size}"
    assert np.array_equal(np.asarray(back.convert("RGB")), np.asarray(crop.convert("RGB"))), "image pixels differ"
    os.replace(dst + ".tmp", dst)

    m = Image.open(msrc)
    m.load()
    mc = m.crop(box)
    mc.save(mdst + ".tmp", format="PNG", compress_level=6)
    mb = Image.open(mdst + ".tmp")
    assert mb.mode == mc.mode and np.array_equal(np.asarray(mb), np.asarray(mc)), "mask pixels differ"
    os.replace(mdst + ".tmp", mdst)
    on_full, on_crop = int(np.count_nonzero(np.asarray(m))), int(np.count_nonzero(np.asarray(mc)))
    return dict(id=wid, batch=batch, mode=im.mode, H=H, W=W, x0=box[0], y0=box[1], x1=box[2], y1=box[3],
                mask_size_matches=m.size == (W, H), mask_on_kept=on_crop / on_full if on_full else 1.0,
                src_bytes=os.path.getsize(src), dst_bytes=os.path.getsize(dst),
                mask_src_bytes=os.path.getsize(msrc), mask_dst_bytes=os.path.getsize(mdst))


def crop_safe(task):
    try:
        return crop_one(task)
    except Exception:
        return dict(id=task[0], batch=task[1], error=traceback.format_exc(limit=3))


def link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.link(src, dst)


def cmd_crop(a):
    tasks = []
    for b in BATCHES:
        z = pd.read_csv(f"{DATA}/train_curves_{b}.csv", usecols=["id", "zone"], dtype=str)
        tasks += [(i, b, zn) for i, zn in zip(z.id, z.zone)]
        for k in ("images", "masks"):
            os.makedirs(f"{TRAIN}/train_{k}_{b}", exist_ok=True)
    size = {t: os.path.getsize(f"{DATA}/train_images_{t[1]}/{t[0]}.tif") for t in tasks}
    tasks.sort(key=lambda t: -size[t])  # giants first, so they don't straggle at the end
    if a.limit:  # smoke: the largest, the smallest and a spread in between
        tasks = [tasks[i] for i in np.linspace(0, len(tasks) - 1, a.limit).astype(int)]
    recs, errs, t0 = [], [], time.time()
    with Pool(a.workers, maxtasksperchild=20) as pool:
        for n, r in enumerate(pool.imap_unordered(crop_safe, tasks), 1):
            (errs if "error" in r else recs).append(r)
            if n % 250 == 0 or n == len(tasks):
                print(f"{n}/{len(tasks)} wells, {time.time() - t0:.0f} s, errors {len(errs)}", flush=True)
    df = pd.DataFrame(recs).sort_values(["batch", "id"])
    if not a.limit:
        df[["id", "batch", "mode", "H", "W", "x0", "y0", "x1", "y1"]].to_csv(f"{TRAIN}/crops.csv", index=False)
        df.to_csv(f"{OUT}/crops_full_report.csv", index=False)
        for f in ["metric.py", "train_manifest.csv"] + [f"train_curves_{b}.csv" for b in BATCHES]:
            link(f"{DATA}/{f}", f"{TRAIN}/{f}")
        open(f"{TRAIN}/README.md", "w").write(README)
    print(f"modes: {df['mode'].value_counts().to_dict()}")
    print(f"images {df.src_bytes.sum() / 1e9:.2f} GB -> {df.dst_bytes.sum() / 1e9:.2f} GB, "
          f"masks {df.mask_src_bytes.sum() / 1e9:.2f} GB -> {df.mask_dst_bytes.sum() / 1e9:.2f} GB")
    print(f"mask size != image size: {(~df.mask_size_matches).sum()} wells")
    print(f"share of mask pixels inside the crop: min {df.mask_on_kept.min():.4f}, "
          f"wells < 0.99: {(df.mask_on_kept < 0.99).sum()}")
    for e in errs[:10]:
        print(f"ERROR {e['batch']}/{e['id']}:\n{e['error']}")
    if errs:
        sys.exit(f"{len(errs)} wells failed")


def zip_dir(job):
    src, dst = job
    names = sorted(os.listdir(src))
    with zipfile.ZipFile(dst + ".tmp", "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        for f in names:  # members at the root: Kaggle unpacks <dir>.zip into a folder named <dir>
            z.write(os.path.join(src, f), arcname=f)
    with zipfile.ZipFile(dst + ".tmp") as z:
        assert len(z.namelist()) == len(names), f"{dst}: {len(z.namelist())} members vs {len(names)} files"
    os.replace(dst + ".tmp", dst)
    return os.path.basename(dst), len(names), os.path.getsize(dst)


def cmd_stage(a):
    d = DATASETS[a.name]
    up = os.path.join(OUT, f"upload-{d['slug']}")
    os.makedirs(up, exist_ok=True)
    jobs = [(os.path.join(d["src"], x), os.path.join(up, x + ".zip")) for x in d["dirs"]]
    with Pool(min(len(jobs), 32)) as pool:
        for name, n, size in pool.imap_unordered(zip_dir, jobs):
            print(f"{name}: {n} files, {size / 1e9:.2f} GB", flush=True)
    for f in d["files"]:
        link(os.path.join(d["src"], f), os.path.join(up, f))
    meta = {"title": d["title"], "id": f"{OWNER}/{d['slug']}", "subtitle": SUBTITLE,
            "description": "Private copy of rogii-2-wellbore-curve-tracing competition data, for use in my own "
                           "notebooks only. Not for redistribution.", "licenses": [{"name": "unknown"}]}
    json.dump(meta, open(os.path.join(up, "dataset-metadata.json"), "w"), indent=1)
    total = sum(os.path.getsize(os.path.join(up, f)) for f in os.listdir(up))
    print(f"staged {up}: {len(os.listdir(up))} files, {total / 1e9:.2f} GB")


def cmd_upload(a):
    d = DATASETS[a.name]
    up = os.path.join(OUT, f"upload-{d['slug']}")
    t0 = time.time()
    # no --public: the CLI creates datasets private by default
    subprocess.run([sys.executable, "-m", "kaggle", "datasets", "create", "-p", up, "--dir-mode", "skip"], check=True)
    print(f"uploaded {d['slug']} in {(time.time() - t0) / 60:.1f} min", flush=True)
    subprocess.run([sys.executable, "-m", "kaggle", "datasets", "status", f"{OWNER}/{d['slug']}"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("crop")
    c.add_argument("--workers", type=int, default=62)
    c.add_argument("--limit", type=int, default=0)
    for name in ("stage", "upload"):
        sp.add_parser(name).add_argument("name", choices=sorted(DATASETS))
    a = p.parse_args()
    {"crop": cmd_crop, "stage": cmd_stage, "upload": cmd_upload}[a.cmd](a)
