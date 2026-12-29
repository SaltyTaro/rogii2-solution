"""Curve-count masks: per pixel, how many annotated curves cover it (the masks only keep the curve drawn last).

  python prep/count_masks.py check [--wells 20]    # find the drawing that reproduces the given instance masks
  python prep/count_masks.py build                 # write the count masks for every train well (zone-crop frame)

Each curve is drawn alone with PIL ImageDraw.line(width=3), parts split at null (IoU 0.95 with the competition
masks on b12; cv2.polylines reaches 0.84 at best), and the per-curve masks are summed. The sum is then restricted to
the competition mask: count = mask > 0 ? max(1, sum) : 0, so count > 0 is exactly the training foreground.
Output, in the crop frame of rogii-train-zone:
  $ROGII_DATA/kaggle_ds/train-count/train_counts_bXX/<id>.png   uint8 count (capped at 255)
Upload: python prep/kaggle_datasets.py stage count && python prep/kaggle_datasets.py upload count
"""
import argparse
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

DATA = os.environ.get("ROGII_DATA", "/data/rogii")
TRAIN = f"{DATA}/kaggle_ds/train-zone"
OUT = f"{DATA}/kaggle_ds/train-count"
THICK, LINE_TYPE = 4, cv2.LINE_8   # `check` only: the cv2 variants it compares
PIL_WIDTH = 3
ARGS = None


def parts_of(curve, x0, y0):
    """A curve's JSON points (with null gaps) -> list of int32 (n, 1, 2) arrays in the crop frame."""
    out, cur = [], []
    for p in curve + [None]:
        if p is None:
            if cur:
                out.append(np.rint(np.asarray(cur, float) - [x0, y0]).astype(np.int32).reshape(-1, 1, 2))
            cur = []
        else:
            cur.append(p)
    return out


def draw(curves, shape, x0, y0, thick, line_type, mode):
    """mode "inst": value i+1, later curves overwrite; mode "count": per-curve masks summed."""
    acc = np.zeros(shape, np.uint16 if mode == "count" else np.uint8)
    one = np.zeros(shape, np.uint8)
    for i, c in enumerate(curves):
        ps = parts_of(c, x0, y0)
        if not ps:
            continue
        if mode == "inst":
            cv2.polylines(acc, ps, False, int(i + 1), thick, line_type)
        else:
            one[:] = 0
            cv2.polylines(one, ps, False, 1, thick, line_type)
            acc += one
    return np.minimum(acc, 255).astype(np.uint8) if mode == "count" else acc


def check_one(task):
    wid, batch, x0, y0, curves = task
    curves = json.loads(curves)
    m = cv2.imread(f"{TRAIN}/train_masks_{batch}/{wid}.png", cv2.IMREAD_UNCHANGED)
    res = {}
    for thick in (2, 3, 4, 5):
        for name, lt in (("L8", cv2.LINE_8), ("L4", cv2.LINE_4), ("AA", cv2.LINE_AA)):
            d = draw(curves, m.shape, x0, y0, thick, lt, "inst")
            a, b = m > 0, d > 0
            res[f"t{thick}-{name}"] = (float((a & b).sum() / max((a | b).sum(), 1)), float((m == d).mean()))
    return wid, int(m.max()), len(curves), res


def pil_count(curves, shape, x0, y0):
    """Per-curve PIL rasters (each over its own bounding box), summed."""
    H, W = shape
    acc = np.zeros(shape, np.uint16)
    pad = PIL_WIDTH + 2
    for c in curves:
        parts, cur = [], []
        for p in c + [None]:
            if p is None:
                if len(cur) > 1:
                    parts.append(np.asarray(cur, float) - [x0, y0])
                cur = []
            else:
                cur.append(p)
        if not parts:
            continue
        allp = np.concatenate(parts)
        bx0, by0 = max(int(np.floor(allp[:, 0].min())) - pad, 0), max(int(np.floor(allp[:, 1].min())) - pad, 0)
        bx1, by1 = min(int(np.ceil(allp[:, 0].max())) + pad, W), min(int(np.ceil(allp[:, 1].max())) + pad, H)
        if bx1 <= bx0 or by1 <= by0:
            continue
        im = Image.new("L", (bx1 - bx0, by1 - by0), 0)
        dr = ImageDraw.Draw(im)
        for q in parts:
            dr.line([(x - bx0, y - by0) for x, y in q], fill=1, width=PIL_WIDTH)
        acc[by0:by1, bx0:bx1] += np.asarray(im, np.uint16)
    return acc


def build_one(task):
    wid, batch, x0, y0, curves = task
    curves = json.loads(curves)   # parsed in the worker: the main process only streams the JSON text
    m = cv2.imread(f"{TRAIN}/train_masks_{batch}/{wid}.png", cv2.IMREAD_UNCHANGED)
    raw = pil_count(curves, m.shape, x0, y0)
    c = np.where(m > 0, np.maximum(raw, 1), 0).clip(0, 255).astype(np.uint8)
    os.makedirs(f"{OUT}/train_counts_{batch}", exist_ok=True)
    cv2.imwrite(f"{OUT}/train_counts_{batch}/{wid}.png", c, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    a, b = m > 0, raw > 0
    return dict(id=wid, batch=batch, iou=float((a & b).sum() / max((a | b).sum(), 1)),
                px=int(a.sum()), px2=int((c >= 2).sum()), px3=int((c >= 3).sum()), max=int(c.max()))


def tasks(batches):
    crops = pd.read_csv(f"{TRAIN}/crops.csv", dtype={"id": str}).set_index("id")
    for b in batches:
        df = pd.read_csv(f"{TRAIN}/train_curves_{b}.csv", dtype={"id": str}, usecols=["id", "curves"])
        for wid, cj in zip(df.id, df.curves):
            yield wid, b, int(crops.loc[wid, "x0"]), int(crops.loc[wid, "y0"]), cj


def main():
    global ARGS
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["check", "build"])
    p.add_argument("--wells", type=int, default=20)
    ARGS = p.parse_args()
    if ARGS.mode == "check":
        ts = list(tasks(["b12"]))
        ts = [ts[i] for i in np.random.default_rng(0).permutation(len(ts))[:ARGS.wells]]
        with Pool(min(len(ts), 60)) as pool:
            res = pool.map(check_one, ts)
        keys = res[0][3].keys()
        for k in keys:
            print(k, "IoU fg mean %.4f min %.4f | inst exact mean %.5f" % (
                np.mean([r[3][k][0] for r in res]), np.min([r[3][k][0] for r in res]),
                np.mean([r[3][k][1] for r in res])))
        print("mask max vs n curves:", [(r[1], r[2]) for r in res][:10])
        return
    batches = [f"b{b:02d}" for b in range(1, 13)]
    with Pool(62) as pool:
        res = list(pool.imap_unordered(build_one, tasks(batches), chunksize=2))
    df = pd.DataFrame(res)
    df.to_csv(f"{OUT}/count_stats.csv", index=False)
    print(df[["iou", "px", "px2", "px3", "max"]].describe().round(4).to_string())
    print("share of fg pixels covered by >=2 curves: %.4f, >=3: %.4f" % (df.px2.sum() / df.px.sum(),
                                                                          df.px3.sum() / df.px.sum()))


if __name__ == "__main__":
    main()
