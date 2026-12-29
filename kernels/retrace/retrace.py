"""ROGII re-tracer: one curve's own pixels across a stretch of rows, given the scan and that curve's path above and
below the stretch (the anchors). AWS GPU box (infra/sky/rogii.sh retrace RUN) or the Azure VM (TEST_LOCAL=1).

Why (round 10 on the final stack, 2026-12-01): inside matched pairs the stack loses 0.031 test-mix, of which
0.011 where the trace is on a NEIGHBOURING curve's ink (contacts, crossings, shared strokes; mostly bursts shorter
than 24 samples), 0.005 in horizontal strokes it leaves out and 0.006 elsewhere. Every decoder so far links map runs
by a per-pixel embedding learned for all curves of a tile at once, and nothing after it looks at the scan again. This
model answers the narrower question at full resolution: "this curve enters here and leaves there: which ink is it in
between?" It is a learned refine.py, conditioned on one curve.

Input   4 channels: the scan crop (RGB, H x W = 256 x 512) + the anchor channel = the curve's path drawn 3 px wide in
        the top s and the bottom s rows of the crop, zero in the middle (the stretch to fill).
Output  2 logits: 0 = the anchored curve's own path over the whole crop (5 px wide), 1 = the other annotated curves.
Train   b01-b11 annotations (b12 held out, as for every decoder): crops around random curve pixels, touch_p of them
        around pixels with ANOTHER curve within touch_r px. Anchors come from the annotation with a smooth lateral
        jitter, sometimes a short lateral burst (our traces carry such errors) and sometimes only one of the two (the
        model then traces from one side: curve starts and ends). The body starts from a trained decoder's encoder +
        decoder (init; the stem gets a fourth input channel at zero), the 2-channel head is fresh.
Infer   for every curve of a submission-format file (b12: eval output in original coordinates; test: a submission),
        crops whose middle zones tile the curve's rows (infer_stride: once, or twice at half a zone), anchored on
        the curve itself. Written per well into rt_<tag>_NN.zip: <id>/meta.npy = int32 (n, 3) curve index, crop top row, crop
        left column (image frame: b12 = the zone crop, original = + crops.csv x0, y0); <id>/m_KKK.png = the middle
        zones of up to `mosaic` crops stacked vertically, uint8 P * 255, values under `floor` zeroed.
        pipeline-side decoding (stitch the middle zones along a curve, trace, compare with the curve) runs on the VM.

Inputs under KAGGLE_INPUT (the staged s3 kin/ prefix): rogii-train-zone (images, masks, crops.csv, curve CSVs),
rogii-test, the init checkpoint and the curve files named in CFG infer. Outputs in KAGGLE_OUT: resume.pt, last.pt,
best.pt, log.csv, cfg.json, viz_last.png, rt_*.zip, infer_stats.json.
"""
import io
import itertools
import json
import math
import os
import queue
import sys
import threading
import time
import zipfile
import zlib
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import tifffile
import torch
import torch.nn.functional as F
from PIL import Image

import segmentation_models_pytorch as smp

RUN = os.environ.get("RETRACE_RUN", "smoke")
LOCAL = os.environ.get("TEST_LOCAL") == "1"
BASE = dict(
    run=RUN, encoder="tu-convnext_tiny", init="embed7ct_last.pt",   # v15's model (s3 rogii/kin/weights18/)
    H=256, W=512, s_min=24, s_max=64, s_test=40,    # anchor rows: random per crop in training, s_test at inference
    batch=48, lr=3e-4, wd=1e-4, warmup_steps=500, clip_grad=1.0,
    train_hours=6.0, val_every_min=30, n_val=1024, ckpt_every_min=10, session_hours=8.6, infer_reserve_hours=2.2,
    batches=tuple(f"b{b:02d}" for b in range(1, 12)), val_batch="b12",
    bands_per_well=12, crops_per_band=6, band_h=512, shuffle_buffer=768, workers=12,
    touch_p=0.6, touch_r=4, one_sided_p=0.2, jitter=1.0, burst_p=0.15,
    pal_bilevel_weight=6.0, bilevel_p=0.25, dither_p=0.25,
    anchor_thick=3, target_thick=5, other_w=0.3,
    weights=None,            # train_hours == 0: the state dict to load (found under KAGGLE_INPUT)
    infer=(("b12", "rt_p14m_b12.csv.zip"),),   # (tag, curve file): tag b12 = zone crops of batch 12, test = test scans
    # rows between the middle zones of consecutive crops of a curve (None = half a middle zone: every row twice).
    # The final stack's b12 file needs 4.0 M crops at half a zone and its test file 10.5 M (345 M / 909 M curve-rows:
    # ~52 curves per well after slot packing), so the default is one zone = every row once.
    infer_stride=176, infer_offset=0,   # offset: the tiling starts that many rows earlier (other anchor rows)
    infer_batch=96, infer_limit=0, infer_workers=10, mosaic=256, floor=64, zip_max_bytes=0.5e9, seed=0,
    val_seed=1,              # the validation crops (the same for every model, whatever its training seed)
    ctx=0, init_rt=None, cnv_drop=0.15, cnv_dup_p=0.25, cnv_spur_p=0.15, pri_hop_p=0.4, pri_gap_p=0.15,
    pri_none_p=0.1,
)
SMOKE = dict(train_hours=0.1, val_every_min=3, n_val=128, warmup_steps=50, infer_limit=6, infer_reserve_hours=0.3,
             ckpt_every_min=2)
RTB = BASE | dict(encoder="tu-convnext_base", init="embed9bt_last.pt", lr=2e-4, seed=1, train_hours=6.0,
                  session_hours=10.1, infer_reserve_hours=3.2, infer_offset=44,
                  infer=(("b12", "rt_p14m_b12_r3.csv.zip"), ("test", "rt_p14m_test_r3.csv.zip")))
RTC = BASE | dict(ctx=1, init_rt="rt1_last.pt", lr=1e-4, warmup_steps=300, train_hours=4.5, infer_reserve_hours=2.8,
                  infer_offset=132,
                  infer=(("b12", "rt_p14g_b12_r4.csv.zip"), ("test", "rt_p14g_test_r4.csv.zip")))
CFG = dict(
    smoke=BASE | SMOKE,
    rt1=BASE,
    # inference only, with a finished run's last.pt staged under kin/ (stage name -> weights)
    rt1_test=BASE | dict(train_hours=0, weights="rt1_last.pt", infer=(("test", "rt_p14m_test.csv.zip"),)),
    # round 2: the same weights on the files that carry round 1's gated edits (retrace_edit.py), the crops shifted by
    # half a zone, so every row gets other anchor rows than in round 1
    rt1_r2=BASE | dict(train_hours=0, weights="rt1_last.pt", infer_offset=88,
                       infer=(("b12", "rt_p14m_b12_r2.csv.zip"), ("test", "rt_p14m_test_r2.csv.zip"))),
    # the same stage on the pool14n stack's final files (round 1, and round 2 on the files with round 1's edits)
    rt1_p14n=BASE | dict(train_hours=0, weights="rt1_last.pt",
                         infer=(("b12", "rt_p14n_b12.csv.zip"), ("test", "rt_p14n_test.csv.zip"))),
    rt1_p14n_r2=BASE | dict(train_hours=0, weights="rt1_last.pt", infer_offset=88,
                            infer=(("b12", "rt_p14n_b12_r2.csv.zip"), ("test", "rt_p14n_test_r2.csv.zip"))),
    # round 2 on pool14m's files with round 1 gated by round 11's "analytic experts" (experiments/stage_r11)
    rt1_r2x=BASE | dict(train_hours=0, weights="rt1_last.pt", infer_offset=88,
                        infer=(("b12", "rt_p14m_b12_r2x.csv.zip"), ("test", "rt_p14m_test_r2x.csv.zip"))),
    smoke_b=RTB | SMOKE,
    rtb=RTB,
    rt1_p14x=BASE | dict(train_hours=0, weights="rt1_last.pt", infer=(("test", "rt_p14x_test.csv.zip"),)),
    rt1_p14x_r2=BASE | dict(train_hours=0, weights="rt1_last.pt", infer_offset=88,
                            infer=(("test", "rt_p14x_test_r2.csv.zip"),)),
    rtb_p14x_r3=RTB | dict(train_hours=0, weights="rtb_last.pt", infer=(("test", "rt_p14x_test_r3.csv.zip"),)),
    rt1_p14f=BASE | dict(train_hours=0, weights="rt1_last.pt",
                         infer=(("b12full", "rt_p14f_b12.csv.zip"), ("test", "rt_p14f_test.csv.zip"))),
    rt1_p14f_r2=BASE | dict(train_hours=0, weights="rt1_last.pt", infer_offset=88,
                            infer=(("b12full", "rt_p14f_b12_r2.csv.zip"), ("test", "rt_p14f_test_r2.csv.zip"))),
    rtb_p14f_r3=RTB | dict(train_hours=0, weights="rtb_last.pt",
                           infer=(("b12full", "rt_p14f_b12_r3.csv.zip"), ("test", "rt_p14f_test_r3.csv.zip"))),
    # the neighbour-aware re-tracer (ctx=1), fine-tuned from rt1's last.pt (kin/retrace_in/rt1_last.pt), then a fourth
    # pass on the current best files: b12 = eval/rtb-emb-g (the crop chain after three passes, before the border
    # repair), test = subs/rtbg-merged (pool14g after three passes), the tiling shifted by three quarters of a zone
    smoke_c=RTC | SMOKE,
    rtc=RTC,
    rtb_p14g_r4=RTB | dict(train_hours=0, weights="rtb_last.pt", infer_offset=132,
                           infer=(("b12", "rt_p14g_b12_r4.csv.zip"), ("test", "rt_p14g_test_r4.csv.zip"))),
    rt1_p14g_r4=BASE | dict(train_hours=0, weights="rt1_last.pt", infer_offset=132,
                            infer=(("b12", "rt_p14g_b12_r4.csv.zip"), ("test", "rt_p14g_test_r4.csv.zip"))),
    rt1_p14r=BASE | dict(train_hours=0, weights="rt1_last.pt", infer=(("test", "rt_p14r_test.csv.zip"),)),
    rt1_p14r_r2=BASE | dict(train_hours=0, weights="rt1_last.pt", infer_offset=88,
                            infer=(("test", "rt_p14r_test_r2.csv.zip"),)),
    rtb_p14r_r3=RTB | dict(train_hours=0, weights="rtb_last.pt", infer=(("test", "rt_p14r_test_r3.csv.zip"),)),
)[RUN]
if LOCAL:   # a CPU dry run of every code path on the VM: two batches, a small random-init model, three wells
    CFG |= dict(encoder="resnet18", init=None, batch=4, train_hours=0.03 if CFG["train_hours"] else 0,
                val_every_min=0.6, n_val=24,
                ckpt_every_min=0.3, batches=("b11",), bands_per_well=2, crops_per_band=4, shuffle_buffer=24,
                workers=4, infer_workers=2, infer_batch=8, infer_limit=3, mosaic=64, warmup_steps=5,
                infer_reserve_hours=0.0)
if os.environ.get("ROGII_ENV") == "aws":
    CFG |= dict(session_hours=float(os.environ.get("ROGII_SESSION_H", CFG["session_hours"])))
# reproduction package: a run that is given one of the supplied checkpoints only infers with it (run/env.sh)
if "RETRACE_WEIGHTS" in os.environ:
    CFG |= dict(train_hours=0, weights=os.environ["RETRACE_WEIGHTS"])
IN = os.environ.get("KAGGLE_INPUT", "/kaggle/input")
OUT = os.environ.get("KAGGLE_OUT", "/kaggle/working")
CDIR = os.environ.get("RETRACE_CURVES", "/tmp/rogii_curves")
RESUME = os.path.join(OUT, "resume.pt")
T0 = time.time()
DEC = (256, 128, 64, 32, 16)
MODES = {"RGB": 0, "RGBA": 1, "P": 2, "1": 3, "L": 4}
Image.MAX_IMAGE_PIXELS = None
cv2.setNumThreads(1)


def log(*a):
    print(f"[{(time.time() - T0) / 60:7.1f} min]", *a, flush=True)


def find(name, root=IN):
    for d, dirs, files in os.walk(root, followlinks=True):
        if name in dirs or name in files:
            return os.path.join(d, name)
    raise FileNotFoundError(f"{name} not under {root}")


# ---------------------------------------------------------------- data (read_rows / indexed / pad_to: as unet.py)

_META = {}


def read_rows(path, r0, r1):
    """Rows [r0, r1) of a deflate+predictor strip TIFF (our zone crops) as uint8 (n, W, 3), decoding only the strips
    needed."""
    m = _META.get(path)
    if m is None:
        with tifffile.TiffFile(path) as t:
            p = t.pages[0]
            assert int(p.compression) == 8 and int(p.predictor) == 2 and p.planarconfig == 1, path
            m = (np.asarray(p.dataoffsets), np.asarray(p.databytecounts), int(p.rowsperstrip), p.shape)
        _META[path] = m
    off, cnt, rps, shape = m
    H, W = shape[:2]
    spp = shape[2] if len(shape) == 3 else 1
    s0, s1 = r0 // rps, (r1 - 1) // rps + 1
    fd = os.open(path, os.O_RDONLY)
    try:
        parts = []
        for s in range(s0, s1):
            n = min(rps, H - s * rps)
            raw = zlib.decompress(os.pread(fd, int(cnt[s]), int(off[s])))
            parts.append(np.frombuffer(raw, np.uint8)[: n * W * spp].reshape(n, W, spp))
    finally:
        os.close(fd)
    a = np.cumsum(np.concatenate(parts), axis=1, dtype=np.uint8)[r0 - s0 * rps: r1 - s0 * rps]
    return np.repeat(a, 3, axis=2) if spp == 1 else a[:, :, :3]


def indexed(path):
    """A palette or 1-bit TIFF as (index array uint8 (H, W), RGB lookup (256, 3))."""
    im = Image.open(path)
    lut = np.zeros((256, 3), np.uint8)
    if im.mode == "1":
        lut[1] = 255
        return np.asarray(im).astype(np.uint8), lut
    pal = im.getpalette()
    if im.mode != "P" or pal is None:
        raise ValueError(f"{path}: mode {im.mode}, palette {pal is not None}")
    pal = np.asarray(pal, np.uint8).reshape(-1, 3)[:256]
    lut[: len(pal)] = pal
    return np.asarray(im), lut


def pad_to(a, h, w, value):
    if a.shape[0] == h and a.shape[1] == w:
        return a
    out = np.full((h, w) + a.shape[2:], value, a.dtype)
    out[: a.shape[0], : a.shape[1]] = a
    return out


def parse_cell(cell):
    """A curves cell (JSON: a list of curves, each a list of [x, y] with null gaps) -> list of curves, each a list
    of (n, 2) float32 parts."""
    out = []
    for c in json.loads(cell) if isinstance(cell, str) else []:
        parts, cur = [], []
        for p in (c or []) + [None]:
            if p is None:
                if len(cur) > 1:
                    parts.append(np.asarray(cur, np.float32))
                cur = []
            else:
                cur.append(p)
        out.append(parts)
    return out


def parse_batch(task):
    """One batch's curve CSV -> <CDIR>/<id>.npz per well (crop frame) + [(id, zone)]."""
    path, offs = task
    df = pd.read_csv(path, usecols=["id", "curves", "zone"], dtype=str)
    zones = []
    for wid, cell, zone in zip(df.id, df.curves, df.zone):
        if wid not in offs:
            continue
        off = np.asarray(offs[wid], np.float32)
        pts, plen, cpart = [], [], []
        for parts in parse_cell(cell):
            for p in parts:
                pts.append(p - off)
                plen.append(len(p))
            cpart.append(len(parts))
        np.savez(os.path.join(CDIR, f"{wid}.npz"),
                 pts=np.concatenate(pts) if pts else np.zeros((0, 2), np.float32),
                 plen=np.asarray(plen, np.int32), cpart=np.asarray(cpart, np.int32))
        zones.append((wid, zone))
    return zones


def load_curves(wid):
    z = np.load(os.path.join(CDIR, f"{wid}.npz"))
    parts = np.split(z["pts"], np.cumsum(z["plen"])[:-1]) if len(z["plen"]) else []
    out, i = [], 0
    for k in z["cpart"]:
        out.append(parts[i:i + k])
        i += k
    return out


def prepare(train_root):
    """The wells table (crop frame: zone rectangles, paths, mode) for CFG batches + the validation batch, and each
    well's annotated curves as arrays under CDIR (parsed once per box: the 12 CSVs hold 5 GB of JSON)."""
    crops = pd.read_csv(f"{train_root}/crops.csv", dtype={"id": str})
    use = sorted(set(CFG["batches"]) | {CFG["val_batch"]})
    crops = crops[crops.batch.isin(use)].reset_index(drop=True)
    zfile = os.path.join(CDIR, "zones.csv")
    if not os.path.exists(zfile) or set(pd.read_csv(zfile, dtype=str).id) != set(crops.id):
        os.makedirs(CDIR, exist_ok=True)
        offs = {i: (x, y) for i, x, y in zip(crops.id, crops.x0, crops.y0)}
        tasks = [(f"{train_root}/train_curves_{b}.csv", offs) for b in use]
        t = time.time()
        with Pool(min(len(tasks), max(1, (os.cpu_count() or 2) - 2))) as pool:
            zones = [z for part in pool.imap_unordered(parse_batch, tasks) for z in part]
        pd.DataFrame(zones, columns=["id", "zone"]).to_csv(zfile, index=False)
        log(f"curves of {len(zones)} wells parsed in {time.time() - t:.0f} s -> {CDIR}")
    w = crops.merge(pd.read_csv(zfile, dtype=str), on="id", validate="1:1")
    w["cw"], w["ch"] = w.x1 - w.x0, w.y1 - w.y0
    rects = []
    for z, x0, y0, cw, ch in zip(w.zone, w.x0, w.y0, w.cw, w.ch):
        q = np.asarray(json.loads(z), float).reshape(-1, 4)
        r = np.stack([np.minimum(q[:, 0], q[:, 2]) - x0, np.minimum(q[:, 1], q[:, 3]) - y0,
                      np.maximum(q[:, 0], q[:, 2]) - x0, np.maximum(q[:, 1], q[:, 3]) - y0], 1)
        r = np.stack([np.clip(np.floor(r[:, 0]), 0, cw), np.clip(np.floor(r[:, 1]), 0, ch),
                      np.clip(np.ceil(r[:, 2]), 0, cw), np.clip(np.ceil(r[:, 3]), 0, ch)], 1).astype(np.int64)
        r = r[(r[:, 2] > r[:, 0]) & (r[:, 3] > r[:, 1])]
        rects.append(r if len(r) else np.array([[0, 0, cw, ch]]))
    w["rects"] = rects
    w["area"] = [float(((r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])).sum()) for r in rects]
    w["img"] = [f"{train_root}/train_images_{b}/{i}.tif" for i, b in zip(w.id, w.batch)]
    w["msk"] = [f"{train_root}/train_masks_{b}/{i}.png" for i, b in zip(w.id, w.batch)]
    return w.drop(columns="zone").reset_index(drop=True)


def clip_rows(parts, ya, yb, pad=2):
    """The stretches of polyline parts that reach rows [ya - pad, yb + pad): every vertex in the range and every
    segment that crosses it, each stretch with its end vertices just outside."""
    out = []
    for p in parts:
        y = p[:, 1]
        m = (y >= ya - pad) & (y < yb + pad)
        if len(p) > 1:
            lo, hi = np.minimum(y[:-1], y[1:]), np.maximum(y[:-1], y[1:])
            s = (lo < yb + pad) & (hi >= ya - pad)
            m[:-1] |= s
            m[1:] |= s
        if not m.any():
            continue
        if m.all():
            out.append(p)
            continue
        e = np.flatnonzero(np.diff(np.concatenate([[0], m.astype(np.int8), [0]])))
        out.extend(p[a:b] for a, b in zip(e[::2], e[1::2]) if b - a > 1)
    return out


def draw(segs, h, w, thick):
    c = np.zeros((h, w), np.uint8)
    ps = [np.rint(s).astype(np.int32) for s in segs if len(s) > 1]
    if ps:
        cv2.polylines(c, ps, False, 1, thick, cv2.LINE_8)
    return c


def touch_pixels(inst, r):
    """Curve pixels of an instance map with a pixel of ANOTHER curve within r px."""
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    a = inst.astype(np.float32)
    return (inst > 0) & (cv2.dilate(a, k) != cv2.erode(np.where(inst > 0, a, np.float32(1e9)), k))


def _wobble(rng, segs, amp):
    """A smooth lateral wobble plus an offset, as the anchors get (our traces are not the annotation)."""
    a, lam, ph = rng.uniform(0, 1.5 * amp), rng.uniform(30, 120), rng.uniform(0, 2 * np.pi)
    b = rng.normal(0, 0.7 * amp)
    return [s + np.stack([a * np.sin(2 * np.pi * s[:, 1] / lam + ph) + b, np.zeros(len(s))], 1).astype(np.float32)
            for s in segs]


def _dense(s, step=2.0):
    """A polyline resampled every `step` px (so that a stretch of rows always holds vertices to move)."""
    d = np.hypot(*np.diff(s, axis=0).T)
    c = np.concatenate([[0.0], np.cumsum(d)])
    if c[-1] <= step:
        return s
    t = np.append(np.arange(0.0, c[-1], step), c[-1])
    return np.stack([np.interp(t, c, s[:, 0]), np.interp(t, c, s[:, 1])], 1).astype(np.float32)


def _x_of_y(segs):
    p = np.concatenate(segs)
    o = np.argsort(p[:, 1], kind="stable")
    return p[o, 1], p[o, 0]


def context(rng, segs, asegs, others, H, W, st, sb):
    """(canvas, prior) of one training / validation crop (crop frame), drawn anchor_thick px wide. segs = this curve's
    annotated path, asegs = the same with the anchors' wobble, others = the other curves' paths (lists of segments)."""
    cs = []
    for o in others:
        if rng.random() >= CFG["cnv_drop"]:
            cs += _wobble(rng, o, CFG["jitter"])
    if rng.random() < CFG["cnv_dup_p"]:      # another trace on this curve's ink for a stretch
        n = int(rng.integers(10, 61))
        y0 = int(rng.integers(0, max(1, H - n)))
        cs += [s[(s[:, 1] >= y0) & (s[:, 1] < y0 + n)] for s in _wobble(rng, segs, CFG["jitter"])]
    if rng.random() < CFG["cnv_spur_p"]:     # a spurious line beside the curve
        n = int(rng.integers(40, 151))
        y0 = int(rng.integers(0, max(1, H - n)))
        dx = np.array([rng.uniform(8, 25) * rng.choice([-1, 1]), 0], np.float32)
        cs += [s[(s[:, 1] >= y0) & (s[:, 1] < y0 + n)] + dx for s in segs]
    cnv = draw([s for s in cs if len(s) > 1], H, W, CFG["anchor_thick"])
    pri = [_dense(s) for s in asegs]
    u, lo, hi = rng.random(), st, H - sb
    if u < CFG["pri_hop_p"] and hi - lo > 12:   # a stretch of the middle on the nearest neighbour, or shifted sideways
        n = int(rng.integers(10, min(61, hi - lo)))
        y0 = int(rng.integers(lo, hi - n + 1))
        ry = np.arange(y0, y0 + n, dtype=np.float32)
        ty, tx = _x_of_y(segs)
        near, best = None, 40.0
        for o in others:
            oy, ox = _x_of_y(o)
            if oy[0] > y0 or oy[-1] < y0 + n - 1:
                continue
            d = float(np.median(np.abs(np.interp(ry, oy, ox) - np.interp(ry, ty, tx))))
            if 1.0 < d < best:
                near, best = (oy, ox), d
        dx = rng.uniform(5, 15) * rng.choice([-1, 1])
        for s in pri:
            m = (s[:, 1] >= y0) & (s[:, 1] < y0 + n)
            if m.any():
                s[m, 0] = np.interp(s[m, 1], *near) if near is not None else s[m, 0] + dx
    elif u < CFG["pri_hop_p"] + CFG["pri_gap_p"] and hi - lo > 12:
        n = int(rng.integers(10, min(41, hi - lo)))
        y0 = int(rng.integers(lo, hi - n + 1))
        pri = [q for s in pri for q in (s[s[:, 1] < y0], s[s[:, 1] >= y0 + n])]
    elif u < CFG["pri_hop_p"] + CFG["pri_gap_p"] + CFG["pri_none_p"]:
        pri = [q for s in pri for q in (s[s[:, 1] < lo], s[s[:, 1] >= hi])]
    return cnv, draw([q for q in pri if len(q) > 1], H, W, CFG["anchor_thick"])


def make_crop(rows, ty, ty1, w, band, k, yc, rng, train, touch):
    """One example around row yc of curve k: (img H x W x 3, anchor, target, others, zone weight, meta) or None.
    rows = the image rows [ty, ty1); band = every curve's parts near them (crop frame of the well)."""
    H, W = CFG["H"], CFG["W"]
    st, sb = (int(v) for v in rng.integers(CFG["s_min"], CFG["s_max"] + 1, 2)) if train else (CFG["s_test"],) * 2
    cy0 = int(np.clip(yc - rng.integers(st + 4, H - sb - 4), ty, max(ty, ty1 - H)))
    segs = clip_rows(band[k], cy0, cy0 + H)
    if not segs:
        return None
    xs = np.concatenate([s[(s[:, 1] >= cy0) & (s[:, 1] < cy0 + H), 0] for s in segs])
    if len(xs) < 4:
        return None
    cx0 = int(np.clip(np.median(xs) - W / 2 + rng.uniform(-W / 5, W / 5), 0, max(0, w.cw - W)))
    off = np.array([cx0, cy0], np.float32)
    segs = [s - off for s in segs]
    tgt = draw(segs, H, W, CFG["target_thick"])
    asegs = segs
    if train:   # our traces are not the annotation: a smooth lateral wobble, sometimes a short burst off the curve
        a, lam, ph = rng.uniform(0, 1.5 * CFG["jitter"]), rng.uniform(30, 120), rng.uniform(0, 2 * np.pi)
        b = rng.normal(0, 0.7 * CFG["jitter"])
        asegs = [s + np.stack([a * np.sin(2 * np.pi * s[:, 1] / lam + ph) + b, np.zeros(len(s))], 1).astype(np.float32)
                 for s in segs]
        if rng.random() < CFG["burst_p"]:
            n = int(rng.integers(8, 21))
            y0 = rng.integers(0, max(1, st - n)) if rng.random() < 0.5 else H - sb + rng.integers(0, max(1, sb - n))
            dx = rng.uniform(4, 9) * rng.choice([-1, 1])
            for s in asegs:
                s[(s[:, 1] >= y0) & (s[:, 1] < y0 + n), 0] += dx
    anc = draw(asegs, H, W, CFG["anchor_thick"])
    anc[st:H - sb] = 0
    if train and rng.random() < CFG["one_sided_p"]:
        if rng.random() < 0.5:
            anc[:st] = 0
        else:
            anc[H - sb:] = 0
    if not anc.any():
        return None
    oth = np.zeros((H, W), np.uint8)
    others = []
    for j, c in enumerate(band):
        if j != k and c:
            sj = [s - off for s in clip_rows(c, cy0, cy0 + H) if len(s) > 1]
            if sj:
                cv2.polylines(oth, [np.rint(s).astype(np.int32) for s in sj], False, 1, CFG["target_thick"],
                              cv2.LINE_8)
                others.append(sj)
    if CFG["ctx"]:   # the errors are drawn in validation too (from its fixed rng), or the prior alone would solve it
        cnv, pri = context(rng, segs, asegs, others, H, W, st, sb)
    else:
        cnv = pri = np.zeros((H, W), np.uint8)
    wt = np.zeros((H, W), np.uint8)
    for q in w.rects:
        ya, yb = max(q[1] - cy0, 0), min(q[3] - cy0, H)
        xa, xb = max(q[0] - cx0, 0), min(q[2] - cx0, W)
        if yb > ya and xb > xa:
            wt[ya:yb, xa:xb] = 1
    img = pad_to(rows[cy0 - ty: cy0 - ty + H, cx0: cx0 + W], H, W, 255)
    if train:
        if rng.random() < 0.5:
            img, anc, tgt, oth, wt, cnv, pri, st, sb = (img[::-1], anc[::-1], tgt[::-1], oth[::-1], wt[::-1],
                                                        cnv[::-1], pri[::-1], sb, st)
        if rng.random() < 0.5:
            img, anc, tgt, oth, wt, cnv, pri = (img[:, ::-1], anc[:, ::-1], tgt[:, ::-1], oth[:, ::-1], wt[:, ::-1],
                                                cnv[:, ::-1], pri[:, ::-1])
    return (np.ascontiguousarray(img), np.ascontiguousarray(anc), np.ascontiguousarray(tgt),
            np.ascontiguousarray(oth), np.ascontiguousarray(wt), np.ascontiguousarray(cnv),
            np.ascontiguousarray(pri), np.array([st, sb, int(touch), MODES.get(w["mode"], 4)], np.int16))


def sample_well(w, rng, n_bands, per_band, train=True):
    curves = load_curves(w.id)
    if not any(curves):
        return
    inst = cv2.imread(w.msk, cv2.IMREAD_UNCHANGED)
    assert inst is not None and inst.shape == (w.ch, w.cw), (w.id, None if inst is None else inst.shape, w.ch, w.cw)
    full = lut = None
    if w["mode"] in ("P", "1"):
        full, lut = indexed(w.img)
    rects = w.rects
    area = ((rects[:, 2] - rects[:, 0]) * (rects[:, 3] - rects[:, 1])).astype(float)
    BH = CFG["band_h"]
    for _ in range(n_bands):
        r = rects[rng.choice(len(rects), p=area / area.sum())]
        ty = int(np.clip(rng.uniform(r[1], r[3]) - BH / 2, 0, max(0, w.ch - BH)))
        ty1 = min(ty + BH, w.ch)
        ib = inst[ty:ty1]
        ys, xs = np.nonzero(ib)
        if len(ys) == 0:
            continue
        rows = lut[full[ty:ty1]] if full is not None else read_rows(w.img, ty, ty1)
        tys, txs = np.nonzero(touch_pixels(ib, CFG["touch_r"]))
        band = [clip_rows(c, ty, ty1, pad=4) for c in curves]
        for _ in range(per_band):
            touch = len(tys) > 0 and rng.random() < CFG["touch_p"]
            if touch:
                i = rng.integers(len(tys))
                y, x = tys[i], txs[i]
            else:
                i = rng.integers(len(ys))
                y, x = ys[i], xs[i]
            k = int(ib[y, x]) - 1
            if k >= len(band) or not band[k]:
                continue
            item = make_crop(rows, ty, ty1, w, band, k, ty + int(y), rng, train, touch)
            if item is not None:
                yield item


class CropStream(torch.utils.data.IterableDataset):
    def __init__(self, wells, seed):
        self.wells, self.seed = wells, seed
        p = np.sqrt(wells.area.values) * np.where(wells["mode"].isin(["P", "1"]), CFG["pal_bilevel_weight"], 1.0)
        self.p = p / p.sum()

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, wi.id if wi else 0, int(time.time())])
        buf = []
        while True:
            w = self.wells.iloc[rng.choice(len(self.wells), p=self.p)]
            try:
                buf.extend(sample_well(w, rng, CFG["bands_per_well"], CFG["crops_per_band"]))
            except Exception as e:  # noqa: BLE001  one bad well must not kill the run
                print(f"sample_well {w.id}: {type(e).__name__}: {e}", flush=True)
                continue
            while len(buf) > CFG["shuffle_buffer"]:
                yield buf.pop(rng.integers(len(buf)))


def collate(items):
    return tuple(torch.from_numpy(np.stack(t)) for t in zip(*items))


def make_val(wells, n, seed):
    """n fixed validation crops from the held-out batch: exact anchors of s_test rows, no augmentation."""
    rng = np.random.default_rng(seed)
    items = []
    for i in rng.permutation(len(wells)):
        try:
            got = list(sample_well(wells.iloc[i], rng, 4, 4, train=False))
        except Exception as e:  # noqa: BLE001
            print(f"val {wells.iloc[i].id}: {type(e).__name__}: {e}", flush=True)
            continue
        items.extend(got[:12])
        if len(items) >= n:
            break
    return collate(items[:n])


# ---------------------------------------------------------------- model, augmentation, loss

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def widen_stem(model, extra=1):
    """The encoder's first convolution with `extra` more input channels, their weights zero: the same function of
    the RGB channels as before."""
    for name, mod in model.encoder.named_modules():
        if isinstance(mod, torch.nn.Conv2d) and mod.in_channels == 3:
            new = torch.nn.Conv2d(3 + extra, mod.out_channels, mod.kernel_size, mod.stride, mod.padding, mod.dilation,
                                  mod.groups, mod.bias is not None, mod.padding_mode)
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, :3] = mod.weight
                if mod.bias is not None:
                    new.bias.copy_(mod.bias)
            parent = model.encoder
            *path, leaf = name.split(".")
            for p in path:
                parent = getattr(parent, p)
            setattr(parent, leaf, new)
            return name
    raise RuntimeError("no 3-channel convolution in the encoder")


def make_model(pretrained):
    extra = 3 if CFG["ctx"] else 1
    m = smp.Unet(CFG["encoder"], encoder_weights="imagenet" if pretrained and not (CFG["init"] or CFG["init_rt"])
                 else None, in_channels=3, classes=2, decoder_channels=DEC)
    if pretrained and CFG["init_rt"]:   # a finished re-tracer, head included; its stem has fewer input channels
        stem = widen_stem(m, extra)
        sd = torch.load(find(CFG["init_rt"]), map_location="cpu")
        own = m.state_dict()
        assert set(sd) == set(own), f"{CFG['init_rt']}: keys differ from the model's"
        for k, v in sd.items():
            if v.shape != own[k].shape:   # the stem: copy its channels, the new ones stay at zero
                assert v.dim() == 4 and v.shape[0] == own[k].shape[0] and v.shape[1] < own[k].shape[1], (k, v.shape)
                w = torch.zeros_like(own[k])
                w[:, : v.shape[1]] = v
                v = w
            own[k] = v
        m.load_state_dict(own)
        log(f"stem {stem}: {3 + extra} input channels; all weights from {CFG['init_rt']}, new channels at zero")
        return m
    if pretrained and CFG["init"]:
        sd = torch.load(find(CFG["init"]), map_location="cpu")
        own = m.state_dict()
        take = {k: v for k, v in sd.items()
                if k in own and v.shape == own[k].shape and not k.startswith("segmentation_head.")}
        body = [k for k in own if not k.startswith("segmentation_head.")]
        assert len(take) == len(body), f"{CFG['init']}: {len(take)} of {len(body)} encoder / decoder tensors match"
        m.load_state_dict(take, strict=False)
        log(f"initialised encoder + decoder ({len(take)} tensors) from {CFG['init']}; fresh 2-channel head")
    stem = widen_stem(m, extra)
    log(f"stem {stem}: {3 + extra} input channels (RGB + anchor{' + canvas + prior' if CFG['ctx'] else ''})")
    return m


def to_input(x01, anc, dev):
    """RGB in [0, 1] (B, 3, H, W) + the extra channels (B, 1 or 3, H, W) in {0, 1}: anchor [, canvas, prior]."""
    x = torch.cat([(x01 - MEAN.to(dev)) / STD.to(dev), anc], 1)
    return x.contiguous(memory_format=torch.channels_last)


def chans(m):
    """The model's extra input channels from the stacked masks (anchor, target, others, weight, canvas, prior)."""
    return m[:, [0, 4, 5]] if CFG["ctx"] else m[:, :1]


def forward(model, x):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        return model(x)


def _bayer(n):
    m = np.array([[0, 2], [3, 1]])
    while m.shape[0] < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return torch.from_numpy((m + 0.5) / m.size).float()


BAYER8 = _bayer(8)


def dither(x):
    """The palette-scan look (unet.py): each channel quantised to 2-4 levels with an ordered or random threshold."""
    B, _, H, W = x.shape
    dev = x.device
    L = torch.randint(2, 5, (B, 1, 1, 1), device=dev).float()
    bayer = BAYER8.to(dev).repeat(H // 8 + 1, W // 8 + 1)[:H, :W].view(1, 1, H, W)
    t = torch.where((torch.rand(B, device=dev) < 0.5).view(B, 1, 1, 1), bayer.expand(B, 1, H, W),
                    torch.rand(B, 1, H, W, device=dev))
    return (torch.floor(x * (L - 1) + t) / (L - 1)).clamp(0, 1)


def augment(x, m):
    """GPU augmentation (unet.py's, without the flips: the sampler flips). x (B, 3, H, W) in [0, 1]; m (B, 4, H, W)
    = anchor, target, others, weight follow the rescale (nearest)."""
    B, dev = x.shape[0], x.device

    def pick(p):
        return (torch.rand(B, device=dev) < p).view(B, 1, 1, 1)

    perm = torch.stack([torch.randperm(3, device=dev) for _ in range(B)])
    x = torch.where(pick(0.3), torch.gather(x, 1, perm.view(B, 3, 1, 1).expand_as(x)), x)
    gain = 1 + 0.15 * (2 * torch.rand(B, 3, 1, 1, device=dev) - 1)
    con = 1 + 0.3 * (2 * torch.rand(B, 1, 1, 1, device=dev) - 1)
    bri = 0.1 * (2 * torch.rand(B, 1, 1, 1, device=dev) - 1)
    x = torch.where(pick(0.6), ((x * gain - 0.5) * con + 0.5 + bri).clamp(0, 1), x)
    gray = (0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:]).expand_as(x)
    x = torch.where(pick(0.2), gray, x)
    thr = 0.4 + 0.35 * torch.rand(B, 1, 1, 1, device=dev)
    x = torch.where(pick(CFG["bilevel_p"]), (gray > thr).float(), x)
    levels = torch.randint(3, 9, (B, 1, 1, 1), device=dev).float()
    x = torch.where(pick(0.1), torch.floor(x * levels) / (levels - 1).clamp(min=1), x).clamp(0, 1)
    if torch.rand(()) < 0.3:   # stroke widths vary between scans: rescale the whole batch
        s = float(0.75 + 0.5 * torch.rand(()))
        Hh, Ww = x.shape[-2:]
        x = F.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False)
        m = F.interpolate(m, scale_factor=s, mode="nearest")
        if s >= 1:
            x, m = x[..., :Hh, :Ww], m[..., :Hh, :Ww]
        else:
            pad = (0, Ww - x.shape[-1], 0, Hh - x.shape[-2])
            x, m = F.pad(x, pad, value=1.0), F.pad(m, pad)
    if CFG["dither_p"] > 0:
        x = torch.where(pick(CFG["dither_p"]), dither(x), x)
    return x, m


def loss_fn(logit, tgt, oth, wt):
    """Zone-weighted BCE + per-crop soft dice on the anchored curve, + other_w * BCE on the other curves."""
    l0, l1 = logit[:, :1].float(), logit[:, 1:2].float()
    n = wt.sum().clamp(min=1)
    bce = (F.binary_cross_entropy_with_logits(l0, tgt, reduction="none") * wt).sum() / n
    p, t = torch.sigmoid(l0) * wt, tgt * wt
    dice = (1 - (2 * (p * t).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + t.sum((1, 2, 3)) + 1)).mean()
    bo = (F.binary_cross_entropy_with_logits(l1, oth, reduction="none") * wt).sum() / n
    return bce + dice + CFG["other_w"] * bo, bce, dice, bo


def to_dev(batch, dev):
    img, anc, tgt, oth, wt, cnv, pri, meta = batch
    x = img.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    m = torch.stack([anc, tgt, oth, wt, cnv, pri], 1).to(dev, non_blocking=True).float()
    return x, m, meta


@torch.no_grad()
def validate(model, val, dev):
    """Middle-zone dice@0.5 of the anchored curve over the validation crops: all, the touch-centred ones, the palette
    / 1-bit ones, and with the bottom anchor removed (one-sided)."""
    model.eval()
    S, H = CFG["s_test"], CFG["H"]
    acc = {k: np.zeros(3) for k in ("all", "touch", "pal1", "one", "prior")}
    bces, panel = [], None
    for i in range(0, len(val[0]), 32):
        x, m, meta = to_dev(tuple(t[i:i + 32] for t in val), dev)
        anc, tgt, oth, wt = m[:, :1], m[:, 1:2], m[:, 2:3], m[:, 3:4]
        if CFG["ctx"]:   # what copying the (damaged) prior would score: the model has to beat it
            pr = F.max_pool2d(m[:, 5:6], 3, 1, 1)   # 3 px -> 5 px, the target's width
            sl = slice(S, H - S)
            acc["prior"] += np.array([float((pr * tgt * wt)[:, :, sl].sum()), float((pr * wt)[:, :, sl].sum()),
                                      float((tgt * wt)[:, :, sl].sum())])
        one = torch.cat([anc[:, :, :H - S], torch.zeros_like(anc[:, :, H - S:])], 2)
        for name, a in (("both", chans(m)), ("one", torch.cat([one, chans(m)[:, 1:]], 1))):
            logit = forward(model, to_input(x, a, dev)).float()
            p = (torch.sigmoid(logit[:, :1]) >= 0.5).float()
            sl = slice(S, H - S)
            inter = (p * tgt * wt)[:, :, sl].sum((1, 2, 3)).cpu().numpy()
            ps, ts = (p * wt)[:, :, sl].sum((1, 2, 3)).cpu().numpy(), (tgt * wt)[:, :, sl].sum((1, 2, 3)).cpu().numpy()
            trip = np.stack([inter, ps, ts], 1)
            if name == "one":
                acc["one"] += trip.sum(0)
                continue
            acc["all"] += trip.sum(0)
            acc["touch"] += trip[meta[:, 2].numpy() == 1].sum(0)
            acc["pal1"] += trip[np.isin(meta[:, 3].numpy(), (2, 3))].sum(0)
            bces.append(float(loss_fn(logit, tgt, oth, wt)[1]))
            if panel is None:
                panel = (x[:6].cpu(), anc[:6].cpu(), tgt[:6].cpu(), torch.sigmoid(logit[:6, :1]).cpu())
    model.train()
    d = {k: float(2 * v[0] / max(v[1] + v[2], 1)) for k, v in acc.items()}
    if panel is not None:   # scan | anchors on the scan | annotation | prediction, for a look at what it does
        x, a, t, p = panel
        rows = []
        for j in range(len(x)):
            im = (x[j].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            ov = im.copy()
            ov[a[j, 0].numpy() > 0] = (255, 0, 0)
            g = [np.repeat((v[j, 0].numpy() * 255).astype(np.uint8)[:, :, None], 3, 2) for v in (t, p)]
            rows.append(np.concatenate([im, ov] + g, 1))
        cv2.imwrite(f"{OUT}/viz_last.png", cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
    return dict(val_dice=d["all"], val_dice_touch=d["touch"], val_dice_pal1=d["pal1"], val_dice_one=d["one"],
                val_dice_prior=d["prior"], val_bce=float(np.mean(bces)))


def params_finite(model):
    return bool(torch.stack([torch.isfinite(t).all() for t in model.state_dict().values()
                             if t.is_floating_point()]).all())


def train(wells, dev):
    torch.manual_seed(CFG["seed"])
    state = torch.load(RESUME, map_location="cpu", weights_only=False) if os.path.exists(RESUME) else None
    model = make_model(pretrained=state is None and not LOCAL)
    if state is not None:
        model.load_state_dict(state["model"])
        log(f"resuming at step {state['step']}, {state['elapsed'] / 3600:.2f} h trained, done={state['done']}")
    model = model.to(dev).to(memory_format=torch.channels_last)
    if state is not None and state["done"]:
        model.load_state_dict(torch.load(f"{OUT}/last.pt", map_location=dev))
        return model
    cuda = dev.type == "cuda"
    tr, va = wells[wells.batch.isin(CFG["batches"])], wells[wells.batch == CFG["val_batch"]]
    val = make_val(va, CFG["n_val"], CFG["val_seed"])
    log(f"train wells {len(tr)} ({', '.join(CFG['batches'])}), val crops {len(val[0])} from {CFG['val_batch']} "
        f"(touch-centred {int(val[-1][:, 2].sum())}, palette / 1-bit {int(np.isin(val[-1][:, 3].numpy(), (2, 3)).sum())}), "
        f"batch {CFG['batch']}, crops {CFG['H']} x {CFG['W']}")
    workers = CFG["workers"]

    def loader(attempt):
        return torch.utils.data.DataLoader(
            CropStream(tr, CFG["seed"] * 1000 + attempt), batch_size=CFG["batch"], collate_fn=collate,
            num_workers=workers, pin_memory=cuda, persistent_workers=workers > 0,
            prefetch_factor=4 if workers else None)

    restarts = 0
    dl = loader(restarts)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"])
    best, rows, step, seen, elapsed0 = -1.0, [], 0, 0, 0.0
    if state is not None:
        opt.load_state_dict(state["opt"])
        best, rows, step, seen, elapsed0 = state["best"], state["rows"], state["step"], state["seen"], state["elapsed"]
    budget = CFG["train_hours"] * 3600
    stop_at = T0 + (CFG["session_hours"] - CFG["infer_reserve_hours"]) * 3600
    t_start = time.time() - elapsed0
    last_val = last_ckpt = time.time()
    seen0, t_run, wait, skipped = seen, time.time(), 0.0, 0
    agg = np.zeros(5)

    def checkpoint(done):
        if not params_finite(model):
            log(f"guard: non-finite parameters at step {step}: resume.pt not written")
            return False
        tmp = RESUME + ".tmp"
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, seen=seen,
                        elapsed=time.time() - t_start, best=best, rows=rows, done=done), tmp)
        os.replace(tmp, RESUME)
        return True

    def record(v, lr):
        nonlocal best
        rows.append(dict(step=step, minutes=(time.time() - t_start) / 60, lr=lr, **v,
                         crops_per_s=(seen - seen0) / max(time.time() - t_run, 1e-9)))
        pd.DataFrame(rows).to_csv(f"{OUT}/log.csv", index=False)
        if not params_finite(model):
            log(f"guard: non-finite parameters at step {step}: last.pt not written")
            return
        torch.save(model.state_dict(), f"{OUT}/last.pt")
        if v["val_dice_touch"] > best:
            best = v["val_dice_touch"]
            torch.save(model.state_dict(), f"{OUT}/best.pt")

    def show(v):
        return (f"middle-zone dice {v['val_dice']:.4f}, touch-centred {v['val_dice_touch']:.4f}, palette / 1-bit "
                f"{v['val_dice_pal1']:.4f}, one anchor {v['val_dice_one']:.4f}, bce {v['val_bce']:.4f} "
                f"(best touch {best:.4f})" + (f", copying the prior {v['val_dice_prior']:.4f}" if CFG["ctx"] else ""))

    it = iter(dl)
    while True:
        t_fetch = time.time()
        try:
            batch = next(it)
        except RuntimeError as e:   # a loader worker died: a new loader, not a dead run
            restarts += 1
            log(f"loader failed ({str(e)[:120]}); restart {restarts}")
            if restarts > 10:
                raise
            del it, dl
            dl = loader(restarts)
            it = iter(dl)
            continue
        wait += time.time() - t_fetch
        frac = (time.time() - t_start) / budget
        if frac >= 1 or time.time() > stop_at:
            if frac < 1:
                log(f"stopping at {frac:.2f} of the budget: the session needs the rest for inference")
            break
        lr = CFG["lr"] * min(1.0, (step + 1) / CFG["warmup_steps"]) * max(0.01, 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        x, m, _ = to_dev(batch, dev)
        x, m = augment(x, m)
        logit = forward(model, to_input(x, chans(m), dev))
        loss, bce, dice, bo = loss_fn(logit, m[:, 1:2], m[:, 2:3], m[:, 3:4])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["clip_grad"]))
        if math.isfinite(gn):
            opt.step()
        else:
            skipped += 1
            opt.zero_grad(set_to_none=True)
        step += 1
        seen += len(batch[0])
        agg += [loss.item(), bce.item(), dice.item(), bo.item(), gn if math.isfinite(gn) else 0.0]
        n_log = 1 if LOCAL else 100
        if step % n_log == 0:
            el = time.time() - t_run
            log(f"step {step} lr {lr:.2e} loss {agg[0] / n_log:.4f} (bce {agg[1] / n_log:.4f}, dice "
                f"{agg[2] / n_log:.4f}, others {agg[3] / n_log:.4f}) crops/s {(seen - seen0) / el:.1f} data-wait "
                f"{100 * wait / el:.0f}% grad-norm {agg[4] / n_log:.3g} skipped {skipped}")
            agg[:] = 0
        if time.time() - last_val > CFG["val_every_min"] * 60:
            v = validate(model, val, dev)
            last_val = time.time()
            record(v, lr)
            log(f"VAL step {step}: {show(v)}")
        if time.time() - last_ckpt > CFG["ckpt_every_min"] * 60:
            if not checkpoint(done=False) and os.path.exists(RESUME):   # broken parameters: back to the last good state
                st = torch.load(RESUME, map_location=dev, weights_only=False)
                model.load_state_dict(st["model"])
                opt.load_state_dict(st["opt"])
                log(f"guard: reloaded resume.pt (step {st['step']})")
                del st
            last_ckpt = time.time()
    del it, dl
    v = validate(model, val, dev)
    record(v, 0.0)
    checkpoint(done=True)
    log(f"training done: {step} steps, {seen} crops, final {show(v)}; {skipped} steps skipped")
    model.load_state_dict(torch.load(f"{OUT}/last.pt", map_location=dev))
    return model


# ---------------------------------------------------------------- inference

class RetraceStream(torch.utils.data.IterableDataset):
    """Per well, chunks of up to `mosaic` crops along its curves: (id, img uint8 (n, H, W, 3), anchor uint8
    (n, H, W), meta int32 (n, 3) = curve index, crop top row, crop left column, last chunk of the well?)."""

    def __init__(self, items):
        self.items = items   # (id, image path, x0, y0, curves cell)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        k, n = (wi.id, wi.num_workers) if wi else (0, 1)
        H, W, S = CFG["H"], CFG["W"], CFG["s_test"]
        M = H - 2 * S
        stride, BLOCK = CFG["infer_stride"] or M // 2, 4096
        for wid, path, x0, y0, cell in self.items[k::n]:
            try:
                a = np.asarray(Image.open(path).convert("RGB"))
                curves = parse_cell(cell)
            except Exception as e:  # noqa: BLE001
                print(f"decode {wid}: {e}", flush=True)
                yield wid, None, None, None, True
                continue
            ih, iw = a.shape[:2]
            off = np.array([x0, y0], np.float32)
            allp = [[p - off for p in parts] for parts in curves]
            G, blocks = 2048, {}

            def block(g):
                """Every curve's segments near rows [g G, (g + 1) G + H) with their x extent (ctx: the canvas)."""
                if g not in blocks:
                    out = []
                    for ps in allp:
                        sg = clip_rows(ps, g * G, (g + 1) * G + H, pad=4)
                        out.append((sg, min(float(s[:, 0].min()) for s in sg), max(float(s[:, 0].max()) for s in sg))
                                   if sg else None)
                    blocks[g] = out
                return blocks[g]

            def context_of(ci, cy0, cx0, segs):
                """(canvas, prior) of one crop: the other curves' paths and this curve's own over the whole crop."""
                o = np.array([cx0, cy0], np.float32)
                cs = []
                for j, e in enumerate(block(cy0 // G)):
                    if j == ci or e is None or e[2] < cx0 - 4 or e[1] > cx0 + W + 4:
                        continue
                    cs += [s - o for s in clip_rows(e[0], cy0, cy0 + H) if len(s) > 1]
                return draw(cs, H, W, CFG["anchor_thick"]), draw([s - o for s in segs], H, W, CFG["anchor_thick"])

            def specs():
                for ci, parts in enumerate(allp):
                    if not parts:
                        continue
                    y = np.concatenate([p[:, 1] for p in parts])
                    tops = np.arange(int(np.floor(y.min())) - M // 2 - CFG["infer_offset"], int(np.ceil(y.max())) + 1,
                                     stride) - S
                    for b0 in range(int(tops[0]), int(tops[-1]) + 1, BLOCK):   # clip the curve to a block of rows first
                        blk = clip_rows(parts, b0, b0 + BLOCK + H, pad=4)
                        if not blk:
                            continue
                        for cy0 in tops[(tops >= b0) & (tops < b0 + BLOCK)]:
                            segs = clip_rows(blk, cy0, cy0 + H)
                            if not segs:
                                continue
                            xs = np.concatenate([s[(s[:, 1] >= cy0) & (s[:, 1] < cy0 + H), 0] for s in segs])
                            if len(xs) < 2:
                                continue
                            cx0 = int(np.clip(np.median(xs) - W / 2, 0, max(0, iw - W)))
                            anc = draw([s - np.array([cx0, cy0], np.float32) for s in segs], H, W, CFG["anchor_thick"])
                            anc[S:H - S] = 0
                            if anc.any():
                                if CFG["ctx"]:
                                    anc = np.stack([anc, *context_of(ci, int(cy0), cx0, segs)])
                                yield ci, int(cy0), cx0, anc

            def chunk(ch):
                img = np.full((len(ch), H, W, 3), 255, np.uint8)
                for j, (_, cy0, cx0, _) in enumerate(ch):
                    ya, yb = max(cy0, 0), min(cy0 + H, ih)
                    if yb > ya:
                        sub = a[ya:yb, cx0:cx0 + W]
                        img[j, ya - cy0: yb - cy0, : sub.shape[1]] = sub
                return img, np.stack([c[3] for c in ch]), np.array([c[:3] for c in ch], np.int32)

            it, held = specs(), None   # one chunk is held back, so that the last one can say it is the last
            while True:
                ch = list(itertools.islice(it, CFG["mosaic"]))
                if not ch:
                    break
                if held is not None:
                    yield (wid, *chunk(held), False)
                held = ch
            if held is None:
                yield (wid, np.zeros((0, H, W, 3), np.uint8),
                       np.zeros((0, 3, H, W) if CFG["ctx"] else (0, H, W), np.uint8), np.zeros((0, 3), np.int32), True)
            else:
                yield (wid, *chunk(held), True)


def done_wells(tag):
    done = set()
    for f in sorted(os.listdir(OUT)):
        if f.startswith(f"rt_{tag}_") and f.endswith(".zip"):
            try:
                with zipfile.ZipFile(os.path.join(OUT, f)) as z:
                    done.update(n.split("/")[0] for n in z.namelist() if n.endswith("/meta.npy"))
            except zipfile.BadZipFile:
                os.remove(os.path.join(OUT, f))
    return done


def full_frames(tag):
    """The full scans of a train batch (tag b12full): <id>.tif in the tars <tag>_*.tar under the input root (as
    unet.py's full_items), extracted once to /tmp/<tag>/."""
    import glob
    import tarfile
    d = f"/tmp/{tag}"
    if not os.path.isdir(d):
        tars = sorted(glob.glob(os.path.join(os.path.dirname(find(f"{tag}_0.tar")), f"{tag}_*.tar")))
        os.makedirs(d + ".part", exist_ok=True)
        for t in tars:
            with tarfile.open(t) as tf:
                tf.extractall(d + ".part")
        os.rename(d + ".part", d)
        log(f"{tag}: extracted {len(tars)} tars to {d}")
    items = [(os.path.splitext(f)[0], os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".tif")]
    assert items, f"no .tif in {d}"
    return items


@torch.no_grad()
def infer(model, tag, name, wells, dev):
    """Re-trace every curve of the file `name` for the wells of `tag` into rt_<tag>_NN.zip."""
    sub = pd.read_csv(find(name), dtype={"id": str})
    if tag == "test":
        root = os.path.dirname(find("test_images_01"))
        paths = {os.path.splitext(f)[0]: (os.path.join(root, d, f), 0, 0)
                 for d in ("test_images_01", "test_images_02") for f in sorted(os.listdir(os.path.join(root, d)))}
    elif tag.endswith("full"):   # full scans of a train batch: the frame is the original one (offsets 0)
        paths = {i: (p, 0, 0) for i, p in full_frames(tag)}
    else:
        paths = {r.id: (r.img, r.x0, r.y0) for r in wells[wells.batch == tag].itertuples()}
    items = [(i, *paths[i], c) for i, c in zip(sub.id, sub.curves) if i in paths]
    if CFG["infer_limit"]:
        items = items[:: max(1, len(items) // CFG["infer_limit"])][: CFG["infer_limit"]]
    done = done_wells(tag)
    items = [t for t in items if t[0] not in done]
    log(f"{tag}: {len(items)} wells to re-trace from {name} ({len(done)} written by an earlier attempt)")
    model.eval()
    H, S, B = CFG["H"], CFG["s_test"], CFG["infer_batch"]
    q = queue.Queue(maxsize=8)
    stats = dict(wells=0, crops=0, failed=[], bytes=0)
    k0 = len([f for f in os.listdir(OUT) if f.startswith(f"rt_{tag}_")])

    def writer():
        k, z, held = k0, None, {}

        def close():
            if z is not None:
                z.close()
                os.replace(z.filename, z.filename[:-5])   # .part -> .zip: the S3 sync skips files being written
        while True:
            job = q.get()
            if job is None:
                break
            wid, masks, meta, last = job
            pngs, metas = held.setdefault(wid, ([], []))
            if len(masks):
                masks[masks < CFG["floor"]] = 0
                ok, png = cv2.imencode(".png", masks.reshape(-1, masks.shape[2]), [cv2.IMWRITE_PNG_COMPRESSION, 3])
                assert ok
                pngs.append(png.tobytes())
                metas.append(meta)
            if not last:
                continue
            if z is None or os.path.getsize(z.filename) > CFG["zip_max_bytes"]:
                close()
                z = zipfile.ZipFile(f"{OUT}/rt_{tag}_{k:02d}.zip.part", "w", zipfile.ZIP_STORED, allowZip64=True)
                k += 1
            bio = io.BytesIO()
            np.save(bio, np.concatenate(metas) if metas else np.zeros((0, 3), np.int32))
            z.writestr(f"{wid}/meta.npy", bio.getvalue())
            for j, p in enumerate(pngs):
                z.writestr(f"{wid}/m_{j:03d}.png", p)
                stats["bytes"] += len(p)
            stats["wells"] += 1
            stats["crops"] += sum(len(m) for m in metas)
            del held[wid]
            if stats["wells"] % 25 == 0 or stats["wells"] == len(items):
                el = time.time() - t0
                log(f"{tag}: {stats['wells']} / {len(items)} wells done, {stats['crops']} crops "
                    f"({stats['crops'] / el:.0f} / s), {stats['bytes'] / 1e9:.2f} GB")
        close()

    t0 = time.time()
    th = threading.Thread(target=writer, daemon=True)
    th.start()
    nw = CFG["infer_workers"]
    dl = torch.utils.data.DataLoader(RetraceStream(items), batch_size=None, num_workers=nw,
                                     prefetch_factor=2 if nw else None)
    for wid, img, anc, meta, last in dl:
        if img is None:
            stats["failed"].append(wid)
            continue
        img, anc, meta = (torch.as_tensor(t) for t in (img, anc, meta))
        out = []
        for i in range(0, len(img), B):
            x = img[i:i + B].to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
            a = anc[i:i + B].to(dev, non_blocking=True).float()
            if a.dim() == 3:   # the anchor alone; with ctx (n, 3, H, W) = anchor, canvas, prior
                a = a.unsqueeze(1)
            p = torch.sigmoid(forward(model, to_input(x, a, dev))[:, 0, S:H - S].float())
            out.append((p * 255).round().to(torch.uint8).cpu().numpy())
        masks = np.concatenate(out) if out else np.zeros((0, H - 2 * S, CFG["W"]), np.uint8)
        q.put((wid, masks, meta.numpy(), bool(last)))
    q.put(None)
    th.join()
    stats["minutes"] = (time.time() - t0) / 60
    log(f"{tag}: inference done, {stats['wells']} wells, {stats['crops']} crops, {len(stats['failed'])} failed, "
        f"{stats['bytes'] / 1e9:.2f} GB in {stats['minutes']:.1f} min")
    return stats


def main():
    os.makedirs(OUT, exist_ok=True)
    cuda = torch.cuda.is_available()
    dev = torch.device("cuda:0" if cuda else "cpu")
    if not cuda:
        torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = True
    log(f"RUN={RUN} LOCAL={LOCAL} dev={dev} cpus={os.cpu_count()} torch {torch.__version__} smp {smp.__version__}")
    json.dump(CFG, open(f"{OUT}/cfg.json", "w"), indent=1)
    wells = prepare(os.path.dirname(find("crops.csv")))
    log(f"wells {len(wells)}, modes {wells['mode'].value_counts().to_dict()}")
    if CFG["train_hours"] > 0:
        model = train(wells, dev)
    else:
        model = make_model(pretrained=False)
        model.load_state_dict(torch.load(find(CFG["weights"]), map_location="cpu"))
        model = model.to(dev).to(memory_format=torch.channels_last)
        log(f"loaded {CFG['weights']}")
    stats = {tag: infer(model, tag, name, wells, dev) for tag, name in CFG["infer"]}
    stats["total_minutes"] = (time.time() - T0) / 60
    json.dump(stats, open(f"{OUT}/infer_stats.json", "w"), indent=1)
    log(f"outputs: {sorted(os.listdir(OUT))}")


if __name__ == "__main__":
    try:
        main()
    except Exception:   # noqa: BLE001  never leave a dead process hanging on a loader or writer thread
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
