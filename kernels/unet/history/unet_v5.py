"""ROGII U-Net on Kaggle 2xT4: curve pixels + curves per pixel, then probability and count maps for b12 and test.

Inputs are our PRIVATE datasets (prep/kaggle_datasets.py), because the competition data can't be attached:
  rogii-train-zone   train images and masks cropped to the zone bbox, crops.csv (offsets), curve CSVs
  rogii-train-count  curves per pixel in the same crop frame (prep/count_masks.py); count > 0 == mask > 0
  rogii-test         the original test TIFFs
Train on b01-b11 and validate on b12 (RUN="holdout": train on b01-b10 and infer b11 too, so that pipeline/rescore.py
gets a second held-out batch to learn from). The loss counts only pixels inside the zone rectangles, because labels
are complete only there.

Output channels (CFG classes): 0 = P(curve pixel), as in v1-v3. v4 adds 1..3 = softmax over how many curves cover a
curve pixel (1, 2, 3+). A binary map can't show curves drawn on top of each other; in wells with 17+ curves the linker
missed 6 curves per window even on ground-truth masks. The linker uses the count map to keep k tracks on a k-curve run.

Outputs in /kaggle/working:
  best.pt, last.pt          U-Net state dicts (fp32), best = highest val dice + 0.5 * F1 of "2+ curves" pixels
  log.csv, cfg.json, infer_stats.json
  probs_b12_NN.zip          <id>.png: uint8 P(curve)*255 over the b12 ZONE CROP (original = crop + crops.csv x0,y0)
  probs_b11_NN.zip          the same for b11 (RUN="holdout" only)
  probs_test_NN.zip         <id>.png: uint8 P(curve)*255 over the full test image
  cnt_b12_NN.zip, cnt_test_NN.zip   <id>.png: uint8 most likely curve count (1..3) where the probs PNG is non-zero
Values below CFG.prob_floor are written as 0, so the PNGs compress. The outputs are zipped, because
`kernels output` downloads file by file and Kaggle rate-limits the API.

RUN="smoke" trains for minutes and infers a few wells. RUN="full" is the real run. TEST_LOCAL=1 runs the same code
on a CPU box with a tiny budget and 2 CPU ranks (used on the Azure VM before every push).

Speed (bench kernel, 2026-11-19): nn.DataParallel ran 2-5x SLOWER than one GPU on Kaggle's 2xT4 + 4 CPUs
(21 vs 46 tiles/s training, 7 vs 34 Mpx/s inference). So this runs one process per GPU: the notebook launches
torchrun on this file (/kaggle/src/script.py), training is DDP, and each rank infers its share of the wells.
"""
import datetime
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import zipfile
import zlib

import cv2
import numpy as np
import pandas as pd
import tifffile
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP

RUN = "holdout"
LOCAL = os.environ.get("TEST_LOCAL") == "1"
CFG = dict(
    run=RUN, tile=512, batch=16, lr=1e-3, wd=1e-4, warmup_steps=300, encoder="resnet34",   # batch is per rank
    weights="best.pt",   # RUN=infer: the state dict to load, found under /kaggle/input
    init=None,           # training: start from this state dict (under /kaggle/input) instead of ImageNet
    # v2 died after 7.5 h when the kernel OOM-killed a loader worker (29 GB RAM for 2 ranks x 2 workers):
    # buffers are halved, palette/1-bit scans stay 1 byte/px, and a dead worker gets its loader restarted.
    bands_per_well=16, tiles_per_band=3, shuffle_buffer=384, pal_bilevel_weight=3.0,
    train_workers=2, infer_workers=2,   # loader processes per rank (Kaggle: 4 CPUs for 2 ranks)
    infer_rows=1024, infer_overlap=64, infer_batch=2, prob_floor=8, zip_max_bytes=0.5e9, seed=0,
    ckpt_every_min=10, max_attempts=3, session_hours=11.5, infer_reserve_hours=1.25,
    max_bytes_per_px=0.12, floors=(8, 48, 128), out_budget=17e9,
    # v4 count head: channels 1..classes-1 classify a curve pixel as covered by 1, 2, 3+ curves. Its cross-entropy
    # (over curve pixels in the zone, class-weighted: overlaps are rare) is added with weight count_w.
    classes=4, count_w=0.5, count_cw=(1.0, 3.0, 4.0),
    holdout=("b12",),        # batches kept out of training (validation tiles always come from b12)
    infer_batches=("b12",),  # train batches to infer (zone crops), before the test images
    bilevel_p=0.15, dither_p=0.0,   # augmentation: thresholded 1-bit look; dithered palette look (see augment)
) | dict(
    smoke=dict(train_hours=0.15, val_every_min=3, n_val_tiles=64, infer_limit=8),
    full=dict(train_hours=9.5, val_every_min=30, n_val_tiles=256, infer_limit=0),
    infer=dict(train_hours=0, val_every_min=0, n_val_tiles=0, infer_limit=0),   # weights from a dataset
    # v2 = v1 (rogii-unet-v1, val dice 0.755 and still rising when it died) trained on at a lower LR
    finetune=dict(train_hours=9.5, val_every_min=30, n_val_tiles=256, infer_limit=0, lr=3e-4, warmup_steps=100,
                  init="best.pt"),
    # v4 = v2 weights (rogii-unet-v2, val dice 0.760) + a fresh count head. 7.5 h fits the 9.7 h of GPU quota left
    # until the weekly reset with inference (~1.1 h) and a margin.
    count=dict(train_hours=7.5, val_every_min=30, n_val_tiles=384, infer_limit=0, lr=3e-4, warmup_steps=200,
               init="best.pt"),
    # v5 = held-out run: b11 AND b12 out of training, so the piece rescorer learns from ~830 held-out wells instead
    # of 415. From ImageNet (every earlier checkpoint saw b11). Dithered-palette augmentation: on b12 the model costs
    # palette scans 0.106 and 1-bit scans 0.118 against GT masks (RGB 0.022), and test has 18 % + 19 % of them.
    # Inference: b12 ~13 min, b11 ~15 min, test ~47 min on 2 ranks; the reserve leaves a margin.
    holdout=dict(train_hours=9.0, val_every_min=30, n_val_tiles=384, infer_limit=0, infer_reserve_hours=1.75,
                 holdout=("b11", "b12"), infer_batches=("b12", "b11"), bilevel_p=0.2, dither_p=0.15),
)[RUN]
WRITTEN = [0]  # bytes of probability PNGs this rank has written, over every infer() call
if LOCAL:  # a CPU dry run of every code path
    CFG |= dict(train_hours=0.02, val_every_min=0.5, n_val_tiles=8, infer_limit=3, batch=2, tile=256,
                bands_per_well=2, shuffle_buffer=16, infer_rows=512, infer_batch=1, train_workers=0, infer_workers=0,
                ckpt_every_min=0.1)
    if RUN != "infer" and not CFG["init"]:  # loaded weights fix the encoder
        CFG["encoder"] = "resnet18"
# reproduction package: one GPU takes the tiles of both ranks
if os.environ.get("ROGII_ENV") == "aws":
    CFG["batch"] = CFG["batch"] * 2 // max(1, torch.cuda.device_count())
IN = os.environ.get("KAGGLE_INPUT", "/kaggle/input")
OUT = os.environ.get("KAGGLE_OUT", "/kaggle/working")
RESUME = os.path.join(OUT, "resume.pt")
T0 = float(os.environ.get("ROGII_T0", time.time()))   # the launcher's start, shared by the ranks
RANK = int(os.environ.get("RANK", 0))
ATTEMPT = int(os.environ.get("ROGII_ATTEMPT", 0))   # torchrun launches by the retry loop
CRASH = {k: tuple(map(int, v.split(":"))) for k, v in (c.split("@") for c in os.environ.get("ROGII_CRASH", "").split(",") if c)}


def maybe_crash(where, n):
    if RANK == 0 and CRASH.get(where) == (ATTEMPT, n):
        print(f"TEST CRASH: {where} at {n}, attempt {ATTEMPT}", flush=True)
        os._exit(1)

WORLD = int(os.environ.get("WORLD_SIZE", 1))
Image.MAX_IMAGE_PIXELS = None
cv2.setNumThreads(1)

try:
    import segmentation_models_pytorch as smp
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch"], check=True)
    import segmentation_models_pytorch as smp


def log(*a, all_ranks=False):
    if RANK == 0 or all_ranks:
        print(f"[{(time.time() - T0) / 60:7.1f} min r{RANK}]", *a, flush=True)


def find(name, root=IN):
    for d, dirs, files in os.walk(root, followlinks=True):
        if name in dirs or name in files:
            return os.path.join(d, name)
    raise FileNotFoundError(f"{name} not under {root}")


# ---------------------------------------------------------------- data

def load_wells(train_root, count_root=None):
    crops = pd.read_csv(f"{train_root}/crops.csv", dtype={"id": str})
    zones = pd.concat([pd.read_csv(f"{train_root}/train_curves_b{b:02d}.csv", usecols=["id", "zone"], dtype=str)
                       for b in range(1, 13)])
    w = crops.merge(zones, on="id", validate="1:1")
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
    if count_root:
        w["cnt"] = [f"{count_root}/train_counts_{b}/{i}.png" for i, b in zip(w.id, w.batch)]
    return w.drop(columns="zone").reset_index(drop=True)


_META = {}


def read_rows(path, r0, r1):
    """Rows [r0, r1) of a deflate+predictor strip TIFF (RGB/RGBA/L crops) as uint8 (n, W, 3), decoding only the
    strips needed. That is fast random access into crops up to 280k rows tall."""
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
    if spp == 1:
        return np.repeat(a, 3, axis=2)
    return a[:, :, :3]


def indexed(path):
    """A palette or 1-bit TIFF as (index array uint8 (H, W), RGB lookup (256, 3)): lut[idx] == convert("RGB"),
    at a third of the memory."""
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


def sample_well(w, rng, n_bands, tiles_per_band, T):
    """Yield (img uint8 TxTx3, k uint8 TxT, weight uint8 TxT) tiles centred inside the zone rectangles.
    k = curves per pixel capped at classes - 1 (0 = background), from the count mask (k > 0 is the curve mask)."""
    m = cv2.imread(w.cnt, cv2.IMREAD_UNCHANGED)
    assert m is not None and m.shape == (w.ch, w.cw), (w.id, None if m is None else m.shape, w.ch, w.cw)
    full = lut = None
    if w["mode"] in ("P", "1"):  # decoded whole, but kept at 1 byte/px; bands go through the palette
        full, lut = indexed(w.img)
    rects = w.rects
    area = ((rects[:, 2] - rects[:, 0]) * (rects[:, 3] - rects[:, 1])).astype(float)
    for _ in range(n_bands):
        r = rects[rng.choice(len(rects), p=area / area.sum())]
        ty = int(np.clip(rng.uniform(r[1], r[3]) - T / 2, 0, max(0, w.ch - T)))
        ty1 = min(ty + T, w.ch)
        rows = lut[full[ty:ty1]] if full is not None else read_rows(w.img, ty, ty1)
        cand = rects[(rects[:, 1] < ty1) & (rects[:, 3] > ty)]
        for _ in range(tiles_per_band):
            rr = cand[rng.integers(len(cand))]
            tx = int(np.clip(rng.uniform(rr[0], rr[2]) - T / 2, 0, max(0, w.cw - T)))
            img = pad_to(rows[:, tx:tx + T], T, T, 255)
            fg = pad_to(np.minimum(m[ty:ty1, tx:tx + T], CFG["classes"] - 1).astype(np.uint8), T, T, 0)
            wt = np.zeros((T, T), np.uint8)
            for q in cand:
                ya, yb = max(q[1] - ty, 0), min(q[3] - ty, ty1 - ty)
                xa, xb = max(q[0] - tx, 0), min(q[2] - tx, min(T, w.cw - tx))
                if yb > ya and xb > xa:
                    wt[ya:yb, xa:xb] = 1
            yield img, fg, wt


class TileStream(torch.utils.data.IterableDataset):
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
                buf.extend(sample_well(w, rng, CFG["bands_per_well"], CFG["tiles_per_band"], CFG["tile"]))
            except Exception as e:  # noqa: BLE001  one bad well must not kill a 9-hour run
                print(f"sample_well {w.id}: {type(e).__name__}: {e}", flush=True)
                continue
            while len(buf) > CFG["shuffle_buffer"]:
                yield buf.pop(rng.integers(len(buf)))


def collate(items):
    img, fg, wt = zip(*items)
    return torch.from_numpy(np.stack(img)), torch.from_numpy(np.stack(fg)), torch.from_numpy(np.stack(wt))


# ---------------------------------------------------------------- model, augmentation, loss

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_input(img_u8, dev):
    """uint8 (B,H,W,3) -> normalised float (B,3,H,W) on dev, channels_last (the fast layout for AMP convs)."""
    x = img_u8.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    return ((x - MEAN.to(dev)) / STD.to(dev)).contiguous(memory_format=torch.channels_last)


def make_model(pretrained, classes=None):
    return smp.Unet(CFG["encoder"], encoder_weights="imagenet" if pretrained else None, in_channels=3,
                    classes=classes or CFG["classes"])


def load_weights(model, path):
    """A state dict into model. A checkpoint with fewer output channels (v1-v3: the curve pixel only) fills the first
    channels of the head; the other channels keep their fresh initialisation."""
    sd = torch.load(path, map_location="cpu")
    own = model.state_dict()
    for k in ("segmentation_head.0.weight", "segmentation_head.0.bias"):
        if k in sd and sd[k].shape != own[k].shape:
            t = own[k].clone()
            t[: sd[k].shape[0]] = sd[k]
            sd[k] = t
            log(f"{k}: {tuple(sd[k].shape)} with the checkpoint's first channels")
    model.load_state_dict(sd)


def forward(model, x):
    with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
        return model(x)


def augment(x, y, w):
    """GPU augmentation on x in [0,1] (B,3,H,W). Covers the test shift: many more bilevel and palette scans."""
    B, dev = x.shape[0], x.device

    def pick(p):
        return (torch.rand(B, device=dev) < p).view(B, 1, 1, 1)

    f = pick(0.5)
    x, y, w = torch.where(f, x.flip(3), x), torch.where(f, y.flip(3), y), torch.where(f, w.flip(3), w)
    f = pick(0.5)
    x, y, w = torch.where(f, x.flip(2), x), torch.where(f, y.flip(2), y), torch.where(f, w.flip(2), w)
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
    if torch.rand(()) < 0.3:  # stroke widths vary between scans: rescale the whole batch
        s = float(0.75 + 0.5 * torch.rand(()))
        T = x.shape[-1]
        x = F.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False)
        y = F.interpolate(y, scale_factor=s, mode="nearest")
        w = F.interpolate(w, scale_factor=s, mode="nearest")
        if s >= 1:
            x, y, w = x[..., :T, :T], y[..., :T, :T], w[..., :T, :T]
        else:
            pad = (0, T - x.shape[-1], 0, T - x.shape[-2])
            x, y, w = F.pad(x, pad, value=1.0), F.pad(y, pad), F.pad(w, pad)
    if CFG["dither_p"] > 0:  # after the rescale, so the dither stays pixel-sized
        x = torch.where(pick(CFG["dither_p"]), dither(x), x)
    return x, y, w


def _bayer(n):
    m = np.array([[0, 2], [3, 1]])
    while m.shape[0] < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return torch.from_numpy((m + 0.5) / m.size).float()


BAYER8 = _bayer(8)


def dither(x):
    """The palette-scan look: each channel quantised to 2-4 levels (8-64 colours; test palettes use ~23) with an
    ordered (Bayer 8x8) or random threshold, so mixed ink colours become speckle. Measured on 30 train / 30 test
    palette scans: ~30 % of ink pixels have no same-colour 4-neighbour. (1-bit scans are plain thresholds: none.)"""
    B, _, H, W = x.shape
    dev = x.device
    L = torch.randint(2, 5, (B, 1, 1, 1), device=dev).float()
    bayer = BAYER8.to(dev).repeat(H // 8 + 1, W // 8 + 1)[:H, :W].view(1, 1, H, W)
    t = torch.where((torch.rand(B, device=dev) < 0.5).view(B, 1, 1, 1), bayer.expand(B, 1, H, W),
                    torch.rand(B, 1, H, W, device=dev))
    return (torch.floor(x * (L - 1) + t).clamp(max=L - 1) / (L - 1)).clamp(0, 1)


def loss_fn(logit, k, w):
    """logit (B, C, H, W): channel 0 = curve pixel; channels 1.. = how many curves (1, 2, 3+) cover a curve pixel.
    k (B, 1, H, W): curves per pixel (0 = background), capped at C - 1. w: 1 inside the zone rectangles."""
    logit = logit.float()
    y = (k > 0).float()
    l0 = logit[:, :1]
    bce = (F.binary_cross_entropy_with_logits(l0, y, reduction="none") * w).sum() / w.sum().clamp(min=1)
    p = torch.sigmoid(l0) * w
    inter = (p * y).sum((1, 2, 3))
    den = p.sum((1, 2, 3)) + (y * w).sum((1, 2, 3))
    dice = 1 - ((2 * inter + 1) / (den + 1)).mean()
    loss, ce = bce + dice, torch.zeros((), device=logit.device)
    C = logit.shape[1]
    if C > 1:
        tgt = (k[:, 0].clamp(1, C - 1) - 1).long()
        cw = torch.tensor(CFG["count_cw"][: C - 1], device=logit.device)
        wpx = (w * y)[:, 0] * cw[tgt]
        ce = (F.cross_entropy(logit[:, 1:], tgt, reduction="none") * wpx).sum() / wpx.sum().clamp(min=1)
        loss = loss + CFG["count_w"] * ce
    return loss, bce, dice, ce


# ---------------------------------------------------------------- training

def make_val(wells, n, seed):
    rng = np.random.default_rng(seed)
    tiles = []
    for i in rng.permutation(len(wells))[:n]:
        tiles.extend(sample_well(wells.iloc[i], rng, 1, 1, CFG["tile"]))
    return collate(tiles)


@torch.no_grad()
def validate(model, val, dev):
    """dice of curve pixels at 0.5, BCE, and for the count head, over curve pixels in the zone: recall, precision
    and F1 of "2+ curves" and the accuracy of the count class."""
    model.eval()
    inter = den = bce_sum = wsum = 0.0
    tp2 = t2 = p2 = acc = nfg = 0.0
    for i in range(0, len(val[0]), CFG["batch"]):
        img, kk, wt = (t[i:i + CFG["batch"]] for t in val)
        k, w = kk.to(dev).unsqueeze(1).float(), wt.to(dev).unsqueeze(1).float()
        y = (k > 0).float()
        out = forward(model, to_input(img, dev)).float()
        logit = out[:, :1]
        bce_sum += float((F.binary_cross_entropy_with_logits(logit, y, reduction="none") * w).sum())
        wsum += float(w.sum())
        p = (torch.sigmoid(logit) > 0.5).float() * w
        inter += float((p * y).sum())
        den += float(p.sum() + (y * w).sum())
        if out.shape[1] > 1:
            m = (w * y)[:, 0] > 0
            pk = out[:, 1:].argmax(1) + 1
            tk = k[:, 0].clamp(1, out.shape[1] - 1)
            tp2 += float(((pk >= 2) & (tk >= 2) & m).sum())
            t2 += float(((tk >= 2) & m).sum())
            p2 += float(((pk >= 2) & m).sum())
            acc += float(((pk == tk) & m).sum())
            nfg += float(m.sum())
    model.train()
    rec, prec = tp2 / max(t2, 1), tp2 / max(p2, 1)
    return dict(val_dice=2 * inter / max(den, 1), val_bce=bce_sum / max(wsum, 1), val_k2_rec=rec, val_k2_prec=prec,
                val_k2_f1=2 * rec * prec / max(rec + prec, 1e-9), val_k_acc=acc / max(nfg, 1),
                val_k2_share=t2 / max(nfg, 1))


def val_score(v):
    """Checkpoint selection: curve-pixel dice, plus the count head's "2+ curves" F1 when there is one."""
    return v["val_dice"] + 0.5 * v["val_k2_f1"] * (CFG["classes"] > 1)


def train(wells, dev):
    """DDP training. Rank 0 owns the clock (the LR schedule and the stop are broadcast every step, so all ranks
    take the same steps), validation and checkpoints.

    Every ckpt_every_min, rank 0 writes RESUME (model, optimizer, scaler, step, trained seconds). After a crash
    the launcher starts torchrun again, and training continues from RESUME with the LR schedule where it was.
    Training also stops when the session clock reaches the inference reserve, whatever the budget says."""
    torch.manual_seed(CFG["seed"])
    if CFG["init"]:
        path = find(CFG["init"])
        model = make_model(False)
        load_weights(model, path)
        log(f"initialised from {path}")
    else:
        model = make_model(True)
    state = torch.load(RESUME, map_location="cpu", weights_only=False) if os.path.exists(RESUME) else None
    if state is not None:
        model.load_state_dict(state["model"])
        log(f"resuming at step {state['step']}, {state['elapsed'] / 3600:.2f} h trained, done={state['done']}")
    model = model.to(dev).to(memory_format=torch.channels_last)
    if state is not None and state["done"]:  # training finished before the crash: straight to inference
        dist.barrier()
        model.load_state_dict(torch.load(f"{OUT}/best.pt", map_location=dev))
        return model
    cuda = dev.type == "cuda"
    net = DDP(model, device_ids=[dev.index] if cuda else None)
    tr, va = wells[~wells.batch.isin(CFG["holdout"])], wells[wells.batch == "b12"]
    val = make_val(va, CFG["n_val_tiles"], CFG["seed"] + 1) if RANK == 0 else None
    log(f"train wells {len(tr)} (held out: {', '.join(CFG['holdout'])}), val tiles {CFG['n_val_tiles']} from b12, "
        f"{WORLD} ranks x batch {CFG['batch']}")
    workers = CFG["train_workers"]

    def loader(attempt):
        return torch.utils.data.DataLoader(
            TileStream(tr, CFG["seed"] * 1000 + RANK * 100 + attempt + 37 * ATTEMPT),
            batch_size=CFG["batch"], collate_fn=collate, num_workers=workers, pin_memory=cuda,
            persistent_workers=workers > 0, prefetch_factor=4 if workers else None)

    restarts = 0
    dl = loader(restarts)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"])
    scaler = torch.amp.GradScaler(enabled=cuda)
    best, rows, step, seen, elapsed0 = -1.0, [], 0, 0, 0.0
    if state is not None:
        opt.load_state_dict(state["opt"])
        scaler.load_state_dict(state["scaler"])
        best, rows, step, seen, elapsed0 = state["best"], state["rows"], state["step"], state["seen"], state["elapsed"]
    budget = CFG["train_hours"] * 3600
    stop_at = T0 + (CFG["session_hours"] - CFG["infer_reserve_hours"]) * 3600   # wall clock, for the whole session
    t_start = time.time() - elapsed0          # the schedule sees trained seconds, not restarts
    last_val = last_ckpt = time.time()
    seen0, t_run, wait = seen, time.time(), 0.0
    agg = np.zeros(4)
    clock = torch.zeros(2, device=dev)

    def checkpoint(done):
        tmp = RESUME + ".tmp"
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), step=step,
                        seen=seen, elapsed=time.time() - t_start, best=best, rows=rows, done=done), tmp)
        os.replace(tmp, RESUME)

    def record(v, lr):
        nonlocal best
        rows.append(dict(step=step, minutes=(time.time() - t_start) / 60, lr=lr, **v, score=val_score(v),
                         tiles_per_s=(seen - seen0) / max(time.time() - t_run, 1e-9), attempt=ATTEMPT))
        pd.DataFrame(rows).to_csv(f"{OUT}/log.csv", index=False)
        torch.save(model.state_dict(), f"{OUT}/last.pt")
        if val_score(v) > best:
            best = val_score(v)
            torch.save(model.state_dict(), f"{OUT}/best.pt")

    def show(v):
        return (f"dice@0.5 {v['val_dice']:.4f} bce {v['val_bce']:.4f} | 2+ curves: rec {v['val_k2_rec']:.3f} "
                f"prec {v['val_k2_prec']:.3f} F1 {v['val_k2_f1']:.3f} (share {v['val_k2_share']:.3f}), "
                f"count acc {v['val_k_acc']:.3f} | score {val_score(v):.4f} (best {best:.4f})")

    it = iter(dl)
    while True:
        t_fetch = time.time()
        try:
            img, fg, wt = next(it)
        except RuntimeError as e:  # a worker died (OOM kill): a new loader, not a dead 9-hour run
            restarts += 1
            log(f"loader failed ({str(e)[:120]}); restart {restarts}", all_ranks=True)
            if restarts > 10:
                raise
            del it, dl
            dl = loader(restarts)
            it = iter(dl)
            continue
        wait += time.time() - t_fetch
        if RANK == 0:
            clock[0] = (time.time() - t_start) / budget
            clock[1] = float(time.time() > stop_at)
        else:
            clock.zero_()
        dist.all_reduce(clock)
        frac, out_of_time = float(clock[0]), float(clock[1]) > 0
        if frac >= 1 or out_of_time:
            if out_of_time:
                log(f"stopping at {frac:.2f} of the budget: the session needs the rest for inference")
            break
        lr = CFG["lr"] * min(1.0, (step + 1) / CFG["warmup_steps"]) * max(0.01, 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        x = img.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
        y = fg.to(dev, non_blocking=True).unsqueeze(1).float()   # curves per pixel; flips/nearest keep integers
        w = wt.to(dev, non_blocking=True).unsqueeze(1).float()
        x, y, w = augment(x, y, w)
        x = ((x - MEAN.to(dev)) / STD.to(dev)).contiguous(memory_format=torch.channels_last)
        loss, bce, dice, ce = loss_fn(forward(net, x), y, w)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        step += 1
        seen += len(img) * WORLD
        maybe_crash("train", step)
        agg += [loss.item(), bce.item(), dice.item(), ce.item()]
        n_log = 1 if LOCAL else 100
        if step % n_log == 0:
            el = time.time() - t_run
            log(f"step {step} lr {lr:.2e} loss {agg[0] / n_log:.4f} (count ce {agg[3] / n_log:.4f}) "
                f"tiles/s {(seen - seen0) / el:.1f} data-wait {100 * wait / el:.0f}%")
            agg[:] = 0
        if RANK == 0 and time.time() - last_val > CFG["val_every_min"] * 60:
            v = validate(model, val, dev)
            last_val = time.time()
            record(v, lr)
            log(f"VAL step {step}: {show(v)}")
        if RANK == 0 and time.time() - last_ckpt > CFG["ckpt_every_min"] * 60:
            checkpoint(done=False)
            last_ckpt = time.time()
    del it, dl  # stop this rank's loader workers before inference starts its own
    if RANK == 0:
        v = validate(model, val, dev)
        record(v, 0.0)
        checkpoint(done=True)
        log(f"training done: {step} steps, {seen} tiles, final {show(v)}")
    dist.barrier()
    model.load_state_dict(torch.load(f"{OUT}/best.pt", map_location=dev))
    return model


# ---------------------------------------------------------------- inference

class WindowStream(torch.utils.data.IterableDataset):
    """Yield (id, n_windows, H, W, r0, window uint8 (R, Wpad, 3)) over the given images, sharded by worker."""

    def __init__(self, items):
        self.items = items

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        k, n = (wi.id, wi.num_workers) if wi else (0, 1)
        R, ov = CFG["infer_rows"], CFG["infer_overlap"]
        for wid, path in self.items[k::n]:
            try:
                a = np.asarray(Image.open(path).convert("RGB"))
            except Exception as e:  # noqa: BLE001
                print(f"decode {wid}: {e}", flush=True)
                yield wid, 0, 0, 0, 0, None
                continue
            H, W = a.shape[:2]
            Wp = -(-W // 32) * 32
            Rh = min(R, -(-H // 32) * 32)
            starts = list(range(0, max(H - Rh, 0) + 1, Rh - ov))
            if starts[-1] + Rh < H:
                starts.append(H - Rh)
            for r0 in starts:
                yield wid, len(starts), H, W, r0, pad_to(a[r0:r0 + Rh], Rh, Wp, 255)


def done_wells(tag):
    """Well ids already in readable probs_<tag>_*.zip (from an earlier attempt of this session)."""
    done = set()
    for f in sorted(os.listdir(OUT)):
        if f.startswith(f"probs_{tag}_") and f.endswith(".zip"):
            try:
                with zipfile.ZipFile(os.path.join(OUT, f)) as z:
                    done.update(n[:-4] for n in z.namelist())
            except zipfile.BadZipFile:
                pass
    return done


def drop_broken_zips():
    """A crash leaves the zip it was writing without a central directory, which nothing can read. Remove it."""
    for f in sorted(os.listdir(OUT)):
        if f.startswith(("probs_", "cnt_")) and f.endswith(".zip"):
            try:
                zipfile.ZipFile(os.path.join(OUT, f)).close()
            except zipfile.BadZipFile:
                log(f"removing unreadable {f}")
                os.remove(os.path.join(OUT, f))


def infer(model, items, tag, dev):
    """Probability maps for this rank's items, into probs_<tag>_r<rank>_a<attempt>_NN.zip (new zip every
    zip_max_bytes, so a crash loses at most one). Wells already in readable zips are skipped."""
    done = done_wells(tag)
    skip = [t for t in items if t[0] in done]
    if skip:
        log(f"{tag}: {len(skip)} of this rank's wells were written by an earlier attempt; skipping them",
            all_ranks=True)
        items = [t for t in items if t[0] not in done]
    model.eval()
    torch.backends.cudnn.benchmark = False  # widths differ per well
    ov = CFG["infer_overlap"]
    q = queue.Queue(maxsize=4)
    stats = dict(wells=0, failed=[], bytes=0, pixels=0, floors={})
    budget = CFG["out_budget"] / WORLD

    def encode(prob):
        floors = CFG["floors"] if WRITTEN[0] < budget else CFG["floors"][-1:]
        for floor in floors:
            ok, png = cv2.imencode(".png", np.where(prob < floor, 0, prob).astype(np.uint8),
                                   [cv2.IMWRITE_PNG_COMPRESSION, 3])
            assert ok
            if len(png) <= CFG["max_bytes_per_px"] * prob.size:
                break
        return floor, png

    def writer():
        k, z, zc = 0, None, None
        while True:
            job = q.get()
            if job is None:
                break
            wid, prob, kmap = job
            floor, png = encode(prob)
            stats["floors"][floor] = stats["floors"].get(floor, 0) + 1
            WRITTEN[0] += len(png)
            if z is None or os.path.getsize(z.filename) > CFG["zip_max_bytes"]:
                for old in (z, zc):
                    if old:
                        old.close()
                z = zipfile.ZipFile(f"{OUT}/probs_{tag}_r{RANK}_a{ATTEMPT}_{k:02d}.zip", "w", zipfile.ZIP_STORED,
                                    allowZip64=True)
                zc = None if kmap is None else zipfile.ZipFile(f"{OUT}/cnt_{tag}_r{RANK}_a{ATTEMPT}_{k:02d}.zip", "w",
                                                               zipfile.ZIP_STORED, allowZip64=True)
                k += 1
            if kmap is not None:  # the count only where the written probability is non-zero: it compresses
                ok, cpng = cv2.imencode(".png", np.where(prob >= floor, kmap, 0).astype(np.uint8),
                                        [cv2.IMWRITE_PNG_COMPRESSION, 3])
                assert ok
                zc.writestr(f"{wid}.png", cpng.tobytes())
                WRITTEN[0] += len(cpng)
                stats["cnt_bytes"] = stats.get("cnt_bytes", 0) + len(cpng)
            z.writestr(f"{wid}.png", png.tobytes())   # after the count: a well in probs_ has its count too
            stats["bytes"] += len(png)
        for old in (z, zc):
            if old:
                old.close()

    th = threading.Thread(target=writer)
    th.start()
    workers = CFG["infer_workers"]
    dl = torch.utils.data.DataLoader(WindowStream(items), batch_size=None, num_workers=workers,
                                     prefetch_factor=2 if workers else None)
    bufs, kbufs, pend, got = {}, {}, {}, {}
    t = time.time()
    counts = CFG["classes"] > 1

    def run(wid):
        if not pend[wid]:
            return
        H, W = bufs[wid].shape
        x = torch.stack([torch.as_tensor(p[1]) for p in pend[wid]])  # DataLoader turns arrays into tensors
        with torch.no_grad():
            out = forward(model, to_input(x, dev)).float()
            pr = (torch.sigmoid(out[:, 0]) * 255).round().to(torch.uint8).cpu().numpy()
            kk = (out[:, 1:].argmax(1) + 1).to(torch.uint8).cpu().numpy() if counts else None
        for i, ((r0, _), p) in enumerate(zip(pend[wid], pr)):
            a = r0 + ov // 2 if r0 > 0 else 0
            b = min(r0 + p.shape[0] - ov // 2 if r0 + p.shape[0] < H else H, H)
            bufs[wid][a:b] = p[a - r0: b - r0, :W]
            if counts:
                kbufs[wid][a:b] = kk[i][a - r0: b - r0, :W]
        pend[wid] = []

    for wid, nwin, H, W, r0, win in dl:
        if win is None:
            stats["failed"].append(wid)
            continue
        if wid not in bufs:
            bufs[wid], pend[wid], got[wid] = np.zeros((H, W), np.uint8), [], 0
            if counts:
                kbufs[wid] = np.zeros((H, W), np.uint8)
        pend[wid].append((r0, win))
        got[wid] += 1
        if len(pend[wid]) >= CFG["infer_batch"] or got[wid] == nwin:
            run(wid)
        if got[wid] == nwin:
            prob = bufs.pop(wid)
            stats["wells"] += 1
            stats["pixels"] += prob.size
            q.put((wid, prob, kbufs.pop(wid) if counts else None))
            maybe_crash("infer", stats["wells"])
            del pend[wid], got[wid]
            if stats["wells"] % 50 == 0:
                log(f"{tag}: {stats['wells']}/{len(items)} wells, "
                    f"{stats['pixels'] / (time.time() - t) / 1e6:.1f} Mpx/s", all_ranks=True)
    q.put(None)
    th.join()
    stats["seconds"] = time.time() - t
    stats["mpx_per_s"] = stats["pixels"] / max(stats["seconds"], 1e-9) / 1e6
    stats["bytes_per_mpx"] = stats["bytes"] / max(stats["pixels"], 1) * 1e6
    log(f"{tag}: {stats['wells']} wells done, failed {len(stats['failed'])}, {stats['mpx_per_s']:.1f} Mpx/s, "
        f"{stats['bytes'] / 1e9:.2f} GB written, wells per floor {stats['floors']}", all_ranks=True)
    return stats


def spread(items, n):
    """n items spread over the size range (smallest, largest, between), for the smoke run."""
    if not n or n >= len(items):
        return items
    s = sorted(items, key=lambda t: os.path.getsize(t[1]))
    if LOCAL:  # CPU inference: the smallest only
        return s[:n]
    return [s[i] for i in np.linspace(0, len(s) - 1, n).astype(int)]


def by_size(items):
    """Largest first, so that dealing round-robin to the ranks balances the work and no giant is left for last."""
    return sorted(items, key=lambda t: -os.path.getsize(t[1]))


def rank_main():
    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo", timeout=datetime.timedelta(hours=3))
    dev = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}") if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(dev)
    else:
        torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = True
    log(f"RUN={RUN} LOCAL={LOCAL} world={WORLD} dev={dev} cpus={os.cpu_count()} torch {torch.__version__} "
        f"smp {smp.__version__}")
    train_root = os.path.dirname(find("crops.csv"))
    test_root = os.path.dirname(find("test_images_01"))
    count_root = os.path.dirname(find("train_counts_b01")) if RUN != "infer" else None
    cache = "/tmp/rogii_wells.pkl"
    if RANK == 0:
        wells = load_wells(train_root, count_root)
        wells.to_pickle(cache)
        log(f"wells {len(wells)}, modes {wells['mode'].value_counts().to_dict()}")
    dist.barrier()
    if RANK != 0:
        wells = pd.read_pickle(cache)
    if RUN == "infer":
        path = find(CFG["weights"])
        CFG["classes"] = int(torch.load(path, map_location="cpu")["segmentation_head.0.weight"].shape[0])
        model = make_model(False)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model = model.to(dev).to(memory_format=torch.channels_last)
        log(f"loaded {path}")
    else:
        model = train(wells, dev)
    test = [(os.path.splitext(f)[0], os.path.join(test_root, d, f))
            for d in ("test_images_01", "test_images_02") for f in sorted(os.listdir(os.path.join(test_root, d)))]
    stats = dict(rank=RANK)
    for b in CFG["infer_batches"]:
        items = [(r.id, r.img) for r in wells[wells.batch == b].itertuples()]
        stats[b] = infer(model, by_size(spread(items, CFG["infer_limit"]))[RANK::WORLD], b, dev)
    stats["test"] = infer(model, by_size(spread(test, CFG["infer_limit"]))[RANK::WORLD], "test", dev)
    stats["total_minutes"] = (time.time() - T0) / 60
    json.dump(stats, open(f"{OUT}/infer_stats_r{RANK}.json", "w"), indent=1)
    log("rank done", json.dumps({k: v for k, v in stats.items() if k != "failed"}, default=str)[:300],
        all_ranks=True)
    dist.destroy_process_group()


def launch():
    """The notebook process: start one rank per GPU with torchrun on this file, then merge the ranks' stats."""
    os.makedirs(OUT, exist_ok=True)
    world = 2 if LOCAL else max(1, torch.cuda.device_count())
    script = os.path.abspath(__file__) if "__file__" in globals() else "/kaggle/src/script.py"
    json.dump(CFG, open(f"{OUT}/cfg.json", "w"), indent=1)
    for attempt in range(CFG["max_attempts"]):
        drop_broken_zips()
        log(f"attempt {attempt}: launching {world} ranks: torchrun {script}")
        r = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                            f"--nproc_per_node={world}", script],
                           env=dict(os.environ, ROGII_T0=str(T0), ROGII_ATTEMPT=str(attempt)))
        left_h = (T0 + CFG["session_hours"] * 3600 - time.time()) / 3600
        log(f"attempt {attempt}: ranks exited with {r.returncode}; {left_h:.2f} h left in the session")
        if r.returncode == 0 or left_h < 0.5:
            break
    drop_broken_zips()
    parts = [json.load(open(f"{OUT}/infer_stats_r{k}.json")) for k in range(world)
             if os.path.exists(f"{OUT}/infer_stats_r{k}.json")]
    json.dump(parts, open(f"{OUT}/infer_stats.json", "w"), indent=1)
    log(f"outputs: {sorted(os.listdir(OUT))}")
    if r.returncode:
        raise SystemExit(f"torchrun failed with exit code {r.returncode} after {attempt + 1} attempts")


if __name__ == "__main__":
    if "LOCAL_RANK" in os.environ:
        rank_main()
    else:
        launch()
