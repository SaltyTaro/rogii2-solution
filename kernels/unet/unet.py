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

RUN="selftrain" (v6, 2026-11-22): v5's weights (rogii-unet-v4: b01-b10, b11 + b12 held out) trained on with ~35 % of the
tiles from pseudo-labelled TEST palette / 1-bit scans (rogii-test-pseudo, prep/pseudo_labels.py: consensus of the
v3/v4/v5 maps; 1 = curve, 0 = background, 255 = ignored by the loss; the count head is not trained on them).

RUN="embed" (v7, 2026-11-23): v5's weights + an EMBEDDING head (emb_dim channels after the classes) on the decoder
output, trained with a discriminative loss on the instance masks (train_masks: value = 1 + curve index): pixels of one
curve pulled within emb_dv of their mean, means of different curves pushed 2 * emb_dd apart. Why: on b12 our maps +
the true curve identity score 0.904 against 0.831 for the whole pipeline (experiments/idoracle.py); the linker's
missing input is which curve a pixel belongs to. Tiles are tile_h x tile tall (1,024 = one inference window), so the
loss asks for one embedding per curve over a whole window. Embeddings are written per RUN (a row's contiguous
stretch of P(curve) >= emb_floor / 255) on every emb_every-th row: emb_<tag>_*.zip holds <id>.npz with y (int32),
x0, x1 (int16, inclusive) and vals (n, emb_dim) uint8 = the run's mean embedding * emb_q + 128. Per pixel it would
be ~30 GB for b11 + b12 + test; per run on every 2nd row ~4 GB.
RUN="embed_smoke" is the same code with a minutes-long budget and a few wells.

RUN="embsplit" (v8): inference only, with v7's weights (dataset rogii-unet-v6), and the table's runs CUT where the pixel
embedding changes (emb_split_tau): a run of the map that holds two touching curves gets one entry per curve instead of
one mixed mean. Cut before x where |e[x+1] - e[x-2]| > emb_split_tau and is a local maximum, inside a run of >= 4 px.
Why: on b12 the identity decoder (pipeline/link.py method=group) loses most in 9+-curve wells, where such shared runs
carry mixed identities (simulated: experiments/embsim.py --table-split with link.py emb_split=1).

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

import io

import cv2
import numpy as np
import pandas as pd
import tifffile
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP

RUN = os.environ.get("ROGII_RUN", "embsplit")
LOCAL = os.environ.get("TEST_LOCAL") == "1"
# v7: v5 weights (rogii-unet-v4: b01-b10) + the embedding head. 1,024 x 512 tiles at batch 8 = the same pixels per
# step as 512 x 512 at 16. Inference also writes the sparse embeddings (~+30 % time): reserve 2.4 h.
EMBED = dict(train_hours=5.5, val_every_min=30, n_val_tiles=192, infer_limit=0, infer_reserve_hours=2.4,
             lr=3e-4, warmup_steps=200, init="best.pt", holdout=("b11", "b12"), infer_batches=("b12", "b11"),
             bilevel_p=0.2, dither_p=0.15, tile_h=1024, batch=8, shuffle_buffer=192, emb_dim=8, emb_w=0.25,
             infer_order=("b12", "test", "b11"))   # test before b11: if anything runs short, b11 is what is lost
NEWFAM = EMBED | dict(init=None, emb_head="wide", head_lr_mult=1.0, emb_split_tau=0.75, pal_bilevel_weight=6.0,
                      bilevel_p=0.25, dither_p=0.25, holdout=("b12",), infer_batches=("b12",), infer_order=None,
                      amp_dtype="bf16", clip_grad=1.0, guard=True, infer_from="last")
SMOKE = dict(train_hours=0.08, val_every_min=2, n_val_tiles=16, infer_limit=4, infer_reserve_hours=0.3,
             warmup_steps=50)   # ~5 min of training at the real tile size and batch, then last.pt inference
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
    pseudo_p=0.0,            # share of training draws from the pseudo-labelled test wells (RUN=selftrain)
    pinst=None, pinst_p=0.0, pinst_half=None,
    tile_h=None,             # tile height (None = tile: square)
    # v7 embedding head: emb_dim channels after the classes (0 = none), discriminative loss weight emb_w, pull
    # margin emb_dv, push margin emb_dd, at most emb_px sampled curve pixels per tile; written where P >= emb_floor/255
    emb_dim=0, emb_w=0.0, emb_dv=0.5, emb_dd=1.5, emb_px=2048, emb_floor=128, emb_q=24.0, emb_score_w=0.5,
    # touch-focused sampling (training only): this share of a tile's emb_px pixels is drawn from curve pixels with
    # ANOTHER curve's pixel within emb_touch_r px (where decoders hop between curves); the rest uniformly
    emb_touch=0.0, emb_touch_r=4,
    # copy-paste contacts (training only; paste_curves): per tile with this probability one labelled curve of another
    # tile of the batch (at least paste_min_px pixels) is pasted onto one of the tile's own curves (+- paste_jitter px)
    paste_p=0.0, paste_min_px=200, paste_jitter=12,
    emb_budget_share=0.97,   # embeddings stop once a rank has written this share of its out_budget
    emb_every=2,             # embeddings on rows that are multiples of this (test: ~3.6 GB at 2, per run)
    emb_split_tau=0.0,       # > 0: cut runs where the pixel embedding jumps by more than this (RUN=embsplit)
    emb_head="small", emb_taps=(1, 2, 3), emb_mid=32,   # "wide": WideHeads (deeper decoder features in the embedding)
    head_lr_mult=1.0,        # LR multiplier for the wide head's fresh `mid` block
    infer_order=None,        # tags in inference order (None: infer_batches, then "test")
    amp_dtype="fp16", clip_grad=0.0, guard=False, guard_every=200, guard_reloads=3, test_nan_at=0,
    # the weights a training run infers with: "best" (best.pt, picked by val_score) or "last" (last.pt, the final
    # finite state). embed9bt's best.pt came at 90 min on a dice peak with the embedding still young (val emb loss
    # 0.462 vs 0.397 at the end): its decoder scored b12 0.8199 from best.pt and 0.8349 from last.pt.
    infer_from="best",
    hx=False, stop_frac=1.0,
)
RUNS = dict(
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
    # v6 = v5 + self-training on test palette / 1-bit scans. 5 h + ~1.3 h inference fits the 19.6 h left this week.
    selftrain=dict(train_hours=5.0, val_every_min=30, n_val_tiles=384, infer_limit=0, infer_reserve_hours=1.75,
                   lr=3e-4, warmup_steps=100, init="best.pt", holdout=("b11", "b12"), infer_batches=("b12", "b11"),
                   bilevel_p=0.2, dither_p=0.15, pseudo_p=0.35),
    embed=EMBED,
    embed_smoke=EMBED | dict(train_hours=0.25, val_every_min=5, n_val_tiles=32, infer_limit=6, infer_reserve_hours=1.0),
    # v8 = v7's weights (rogii-unet-v6), inference only, runs split at embedding jumps; ~2 GPU h
    embsplit=dict(train_hours=0, val_every_min=0, n_val_tiles=0, infer_limit=0, holdout=("b11", "b12"),
                  infer_batches=("b12", "b11"), infer_order=("b12", "test", "b11"), emb_split_tau=0.75),
    embed2=EMBED | dict(train_hours=6.5, infer_reserve_hours=2.0, lr=2e-4, warmup_steps=200, emb_split_tau=0.75),
    embed2t=EMBED | dict(train_hours=6.5, infer_reserve_hours=2.0, lr=2e-4, warmup_steps=200, emb_split_tau=0.75,
                         tile_h=2048, batch=4, emb_w=0.75, emb_px=4096, shuffle_buffer=96),
    embed3=EMBED | dict(init="embed2_best.pt", train_hours=8.0, infer_reserve_hours=1.2, lr=1e-4, warmup_steps=200,
                        emb_split_tau=0.75, holdout=("b12",), infer_batches=("b12",), infer_order=None),
    embed3t=EMBED | dict(init="embed2t_best.pt", train_hours=8.0, infer_reserve_hours=1.2, lr=1e-4, warmup_steps=200,
                         emb_split_tau=0.75, tile_h=2048, batch=4, emb_w=0.75, emb_px=4096, shuffle_buffer=96,
                         holdout=("b12",), infer_batches=("b12",), infer_order=None),
    embed4tw=EMBED | dict(init="embed3t_best.pt", emb_head="wide", head_lr_mult=5.0, train_hours=8.0,
                          infer_reserve_hours=1.2, lr=1e-4, warmup_steps=300, emb_split_tau=0.75, tile_h=2048,
                          batch=4, emb_w=0.75, emb_px=4096, shuffle_buffer=96, holdout=("b12",),
                          infer_batches=("b12",), infer_order=None),
    embed4w=EMBED | dict(init="embed3_best.pt", emb_head="wide", head_lr_mult=5.0, train_hours=8.0,
                         infer_reserve_hours=1.2, lr=1e-4, warmup_steps=300, emb_split_tau=0.75, holdout=("b12",),
                         infer_batches=("b12",), infer_order=None),   # the same on embed3's best.pt (1,024-row tiles)
    embed5w=EMBED | dict(init="embed4w_last.pt", emb_head="wide", head_lr_mult=1.0, train_hours=8.0,
                         infer_reserve_hours=1.2, lr=1e-4, warmup_steps=300, emb_split_tau=0.75, emb_touch=0.5,
                         holdout=("b12",), infer_batches=("b12",), infer_order=None),
    embed5tw=EMBED | dict(init="embed4tw_last.pt", emb_head="wide", head_lr_mult=1.0, train_hours=8.0,
                          infer_reserve_hours=1.2, lr=1e-4, warmup_steps=300, emb_split_tau=0.75, emb_touch=0.5,
                          tile_h=2048, batch=4, emb_w=0.75, emb_px=4096, shuffle_buffer=96, holdout=("b12",),
                          infer_batches=("b12",), infer_order=None),
    embed6c=EMBED | dict(encoder="tu-convnext_tiny", init=None, emb_head="wide", head_lr_mult=1.0, train_hours=7.0,
                         infer_reserve_hours=1.9, lr=5e-4, warmup_steps=1000, emb_split_tau=0.75, holdout=("b12",),
                         infer_batches=("b12",), infer_order=None),
    aws_smoke_c=EMBED | dict(encoder="tu-convnext_tiny", init=None, emb_head="wide", head_lr_mult=1.0,
                             train_hours=0.08, val_every_min=2, n_val_tiles=16, infer_limit=4, infer_reserve_hours=0.3,
                             lr=5e-4, warmup_steps=50, emb_split_tau=0.75, holdout=("b12",), infer_batches=("b12",),
                             infer_order=None),
    embed7c=EMBED | dict(encoder="tu-convnext_tiny", init="embed6c_best.pt", emb_head="wide", head_lr_mult=1.0,
                         train_hours=7.0, infer_reserve_hours=1.9, lr=2.5e-4, warmup_steps=500, emb_split_tau=0.75,
                         holdout=("b12",), infer_batches=("b12",), infer_order=None,
                         amp_dtype="bf16", clip_grad=1.0, guard=True),
    aws_smoke_c2=EMBED | dict(encoder="tu-convnext_tiny", init="embed6c_best.pt", emb_head="wide", head_lr_mult=1.0,
                              train_hours=0.08, val_every_min=2, n_val_tiles=16, infer_limit=4,
                              infer_reserve_hours=0.3, lr=2.5e-4, warmup_steps=50, emb_split_tau=0.75,
                              holdout=("b12",), infer_batches=("b12",), infer_order=None,
                              amp_dtype="bf16", clip_grad=1.0, guard=True, guard_every=50, ckpt_every_min=1,
                              test_nan_at=310),
    embed7ct=EMBED | dict(encoder="tu-convnext_tiny", init="embed7c_best.pt", emb_head="wide", head_lr_mult=1.0,
                          train_hours=7.0, infer_reserve_hours=1.9, lr=1.5e-4, warmup_steps=500, emb_split_tau=0.75,
                          tile_h=2048, batch=4, emb_w=0.75, emb_px=4096, shuffle_buffer=96, holdout=("b12",),
                          infer_batches=("b12",), infer_order=None, amp_dtype="bf16", clip_grad=1.0, guard=True),
    aws_smoke_c7t=EMBED | dict(encoder="tu-convnext_tiny", init="embed7c_best.pt", emb_head="wide", head_lr_mult=1.0,
                               train_hours=0.08, val_every_min=2, n_val_tiles=16, infer_limit=4,
                               infer_reserve_hours=0.3, lr=1.5e-4, warmup_steps=50, emb_split_tau=0.75, tile_h=2048,
                               batch=4, emb_w=0.75, emb_px=4096, shuffle_buffer=96, holdout=("b12",),
                               infer_batches=("b12",), infer_order=None, amp_dtype="bf16", clip_grad=1.0, guard=True),
    embed8s=EMBED | dict(encoder="tu-convnext_small", init=None, emb_head="wide", head_lr_mult=1.0, train_hours=7.0,
                         infer_reserve_hours=1.9, lr=5e-4, warmup_steps=1000, emb_split_tau=0.75,
                         pal_bilevel_weight=6.0, bilevel_p=0.25, dither_p=0.25, holdout=("b12",),
                         infer_batches=("b12",), infer_order=None, amp_dtype="bf16", clip_grad=1.0, guard=True),
    aws_smoke_s8=EMBED | dict(encoder="tu-convnext_small", init=None, emb_head="wide", head_lr_mult=1.0,
                              train_hours=0.08, val_every_min=2, n_val_tiles=16, infer_limit=4,
                              infer_reserve_hours=0.3, lr=5e-4, warmup_steps=50, emb_split_tau=0.75,
                              pal_bilevel_weight=6.0, bilevel_p=0.25, dither_p=0.25, holdout=("b12",),
                              infer_batches=("b12",), infer_order=None, amp_dtype="bf16", clip_grad=1.0, guard=True),
    embed9st=EMBED | dict(encoder="tu-convnext_small", init="embed8s_best.pt", emb_head="wide", head_lr_mult=1.0,
                          train_hours=7.0, infer_reserve_hours=1.9, lr=1.5e-4, warmup_steps=500, emb_split_tau=0.75,
                          tile_h=2048, batch=4, emb_w=0.75, emb_px=4096, shuffle_buffer=96, pal_bilevel_weight=6.0,
                          bilevel_p=0.25, dither_p=0.25, holdout=("b12",), infer_batches=("b12",), infer_order=None,
                          amp_dtype="bf16", clip_grad=1.0, guard=True),
    aws_smoke_s9t=EMBED | dict(encoder="tu-convnext_small", init="embed8s_best.pt", emb_head="wide", head_lr_mult=1.0,
                               train_hours=0.08, val_every_min=2, n_val_tiles=16, infer_limit=4,
                               infer_reserve_hours=0.3, lr=1.5e-4, warmup_steps=50, emb_split_tau=0.75, tile_h=2048,
                               batch=4, emb_w=0.75, emb_px=4096, shuffle_buffer=96, pal_bilevel_weight=6.0,
                               bilevel_p=0.25, dither_p=0.25, holdout=("b12",), infer_batches=("b12",),
                               infer_order=None, amp_dtype="bf16", clip_grad=1.0, guard=True),
    embed8b=EMBED | dict(encoder="tu-convnext_base", init=None, emb_head="wide", head_lr_mult=1.0, train_hours=6.8,
                         infer_reserve_hours=2.2, lr=4e-4, warmup_steps=1000, emb_split_tau=0.75,
                         pal_bilevel_weight=6.0, bilevel_p=0.25, dither_p=0.25, holdout=("b12",),
                         infer_batches=("b12",), infer_order=None, amp_dtype="bf16", clip_grad=1.0, guard=True),
    aws_smoke_b8=EMBED | dict(encoder="tu-convnext_base", init=None, emb_head="wide", head_lr_mult=1.0,
                              train_hours=0.08, val_every_min=2, n_val_tiles=16, infer_limit=4,
                              infer_reserve_hours=0.3, lr=4e-4, warmup_steps=50, emb_split_tau=0.75,
                              pal_bilevel_weight=6.0, bilevel_p=0.25, dither_p=0.25, holdout=("b12",),
                              infer_batches=("b12",), infer_order=None, amp_dtype="bf16", clip_grad=1.0, guard=True),
    embed9bt=EMBED | dict(encoder="tu-convnext_base", init="embed8b_best.pt", emb_head="wide", head_lr_mult=1.0,
                          train_hours=6.8, infer_reserve_hours=2.2, lr=1.5e-4, warmup_steps=500, emb_split_tau=0.75,
                          tile_h=2048, batch=4, emb_w=0.75, emb_px=4096, shuffle_buffer=96, pal_bilevel_weight=6.0,
                          bilevel_p=0.25, dither_p=0.25, holdout=("b12",), infer_batches=("b12",), infer_order=None,
                          amp_dtype="bf16", clip_grad=1.0, guard=True),
    embed12bp=EMBED | dict(encoder="tu-convnext_base", init="embed9bt_last.pt", emb_head="wide", head_lr_mult=1.0,
                           train_hours=5.0, infer_reserve_hours=2.6, lr=1e-4, warmup_steps=300, emb_split_tau=0.75,
                           tile_h=2048, batch=4, emb_w=0.75, emb_px=4096, shuffle_buffer=96, pal_bilevel_weight=6.0,
                           bilevel_p=0.25, dither_p=0.25, holdout=("b12",), infer_batches=("b12",),
                           infer_order=("b12full", "test"), amp_dtype="bf16", clip_grad=1.0, guard=True,
                           infer_from="last", paste_p=0.5, emb_touch=0.5),
    embed12tp=EMBED | dict(encoder="tu-convnext_tiny", init="embed7ct_best.pt", emb_head="wide", head_lr_mult=1.0,
                           train_hours=5.0, infer_reserve_hours=2.2, lr=1e-4, warmup_steps=300, emb_split_tau=0.75,
                           tile_h=2048, batch=4, emb_w=0.75, emb_px=4096, shuffle_buffer=96, holdout=("b12",),
                           infer_batches=("b12",), infer_order=("b12full", "test"), amp_dtype="bf16", clip_grad=1.0,
                           guard=True, infer_from="last", paste_p=0.5, emb_touch=0.5),
    st13a=EMBED | dict(encoder="tu-convnext_base", init="embed9bt_last.pt", emb_head="wide", head_lr_mult=1.0,
                       train_hours=3.5, infer_reserve_hours=2.6, lr=1e-4, warmup_steps=300, emb_split_tau=0.75,
                       tile_h=2048, batch=4, emb_w=0.75, emb_px=4096, shuffle_buffer=96, pal_bilevel_weight=6.0,
                       bilevel_p=0.25, dither_p=0.25, holdout=("b12",), infer_batches=("b12",),
                       infer_order=("b12full", "test"), amp_dtype="bf16", clip_grad=1.0, guard=True,
                       infer_from="last", pinst="pinst13", pinst_p=0.4, pinst_half="A"),
    aws_smoke_pinst=EMBED | dict(encoder="tu-convnext_base", init="embed9bt_last.pt", emb_head="wide",
                                 head_lr_mult=1.0, train_hours=0.08, val_every_min=2, n_val_tiles=16, infer_limit=4,
                                 infer_reserve_hours=0.3, lr=1e-4, warmup_steps=50, emb_split_tau=0.75, tile_h=2048,
                                 batch=4, emb_w=0.75, emb_px=4096, shuffle_buffer=24, pal_bilevel_weight=6.0,
                                 bilevel_p=0.25, dither_p=0.25, holdout=("b12",), infer_batches=("b12",),
                                 infer_order=("b12full", "test"), amp_dtype="bf16", clip_grad=1.0, guard=True,
                                 infer_from="last", pinst="pinst13", pinst_p=0.5, pinst_half="A"),
    aws_smoke_b12p=EMBED | dict(encoder="tu-convnext_base", init="embed9bt_last.pt", emb_head="wide", head_lr_mult=1.0,
                                train_hours=0.08, val_every_min=2, n_val_tiles=16, infer_limit=4,
                                infer_reserve_hours=0.3, lr=1e-4, warmup_steps=50, emb_split_tau=0.75, tile_h=2048,
                                batch=4, emb_w=0.75, emb_px=4096, shuffle_buffer=96, pal_bilevel_weight=6.0,
                                bilevel_p=0.25, dither_p=0.25, holdout=("b12",), infer_batches=("b12",),
                                infer_order=("b12full", "test"), amp_dtype="bf16", clip_grad=1.0, guard=True,
                                infer_from="last", paste_p=0.5, emb_touch=0.5),
    aws_smoke_b9t=EMBED | dict(encoder="tu-convnext_base", init="embed8b_best.pt", emb_head="wide", head_lr_mult=1.0,
                               train_hours=0.08, val_every_min=2, n_val_tiles=16, infer_limit=4,
                               infer_reserve_hours=0.3, lr=1.5e-4, warmup_steps=50, emb_split_tau=0.75, tile_h=2048,
                               batch=4, emb_w=0.75, emb_px=4096, shuffle_buffer=96, pal_bilevel_weight=6.0,
                               bilevel_p=0.25, dither_p=0.25, holdout=("b12",), infer_batches=("b12",),
                               infer_order=None, amp_dtype="bf16", clip_grad=1.0, guard=True),
    aws_smoke_t=EMBED | dict(init="embed4w_last.pt", emb_head="wide", head_lr_mult=1.0, train_hours=0.08,
                             val_every_min=2, n_val_tiles=16, infer_limit=4, infer_reserve_hours=0.3, lr=1e-4,
                             warmup_steps=50, emb_split_tau=0.75, emb_touch=0.5, holdout=("b12",),
                             infer_batches=("b12",), infer_order=None),
    infer_e3last=dict(train_hours=0, val_every_min=0, n_val_tiles=0, infer_limit=0, holdout=("b12",),
                      infer_batches=("b12",), infer_order=None, emb_split_tau=0.75, weights="embed3_last.pt"),
    infer_e3tlast=dict(train_hours=0, val_every_min=0, n_val_tiles=0, infer_limit=0, holdout=("b12",),
                       infer_batches=("b12",), infer_order=None, emb_split_tau=0.75, weights="embed3t_last.pt"),
    infer_e4wlast=dict(train_hours=0, val_every_min=0, n_val_tiles=0, infer_limit=0, holdout=("b12",),
                       infer_batches=("b12",), infer_order=None, emb_split_tau=0.75, weights="embed4w_last.pt"),
    infer_e4twlast=dict(train_hours=0, val_every_min=0, n_val_tiles=0, infer_limit=0, holdout=("b12",),
                        infer_batches=("b12",), infer_order=None, emb_split_tau=0.75, weights="embed4tw_last.pt"),
    infer_e9btlast=dict(train_hours=0, val_every_min=0, n_val_tiles=0, infer_limit=0, holdout=("b12",),
                        infer_batches=("b12",), infer_order=None, emb_split_tau=0.75, encoder="tu-convnext_base",
                        amp_dtype="bf16", infer_reserve_hours=2.2, weights="embed9bt_last.pt"),
    infer_e9btlast_full=dict(train_hours=0, val_every_min=0, n_val_tiles=0, infer_limit=0, holdout=("b12",),
                             infer_batches=("b12",), infer_order=("b12full",), emb_split_tau=0.75,
                             encoder="tu-convnext_base", amp_dtype="bf16", infer_reserve_hours=2.2,
                             weights="embed9bt_last.pt"),
    embed10tq=EMBED | dict(encoder="tu-convnext_tiny", init="embed7ct_last.pt", emb_head="wide", head_lr_mult=1.0,
                           train_hours=7.0, infer_reserve_hours=1.9, lr=1e-4, warmup_steps=500, emb_split_tau=0.75,
                           tile_h=4096, batch=2, emb_w=0.75, emb_px=8192, shuffle_buffer=48, holdout=("b12",),
                           infer_batches=("b12",), infer_order=None, amp_dtype="bf16", clip_grad=1.0, guard=True,
                           infer_from="last"),
    embed10sq=EMBED | dict(encoder="tu-convnext_small", init="embed9st_last.pt", emb_head="wide", head_lr_mult=1.0,
                           train_hours=7.0, infer_reserve_hours=1.9, lr=1e-4, warmup_steps=500, emb_split_tau=0.75,
                           tile_h=4096, batch=2, emb_w=0.75, emb_px=8192, shuffle_buffer=48, pal_bilevel_weight=6.0,
                           bilevel_p=0.25, dither_p=0.25, holdout=("b12",), infer_batches=("b12",), infer_order=None,
                           amp_dtype="bf16", clip_grad=1.0, guard=True, infer_from="last"),
    embed10bq=EMBED | dict(encoder="tu-convnext_base", init="embed9bt_last.pt", emb_head="wide", head_lr_mult=1.0,
                           train_hours=6.8, infer_reserve_hours=2.2, lr=1e-4, warmup_steps=500, emb_split_tau=0.75,
                           tile_h=4096, batch=2, emb_w=0.75, emb_px=8192, shuffle_buffer=48, pal_bilevel_weight=6.0,
                           bilevel_p=0.25, dither_p=0.25, holdout=("b12",), infer_batches=("b12",), infer_order=None,
                           amp_dtype="bf16", clip_grad=1.0, guard=True, infer_from="last"),
    # their smoke twins (~5 min of training at the real tile size and batch: GPU memory, init, val, last.pt inference)
    aws_smoke_t10q=EMBED | dict(encoder="tu-convnext_tiny", init="embed7ct_last.pt", emb_head="wide",
                                head_lr_mult=1.0, train_hours=0.08, val_every_min=2, n_val_tiles=16, infer_limit=4,
                                infer_reserve_hours=0.3, lr=1e-4, warmup_steps=50, emb_split_tau=0.75, tile_h=4096,
                                batch=2, emb_w=0.75, emb_px=8192, shuffle_buffer=48, holdout=("b12",),
                                infer_batches=("b12",), infer_order=None, amp_dtype="bf16", clip_grad=1.0, guard=True,
                                infer_from="last"),
    aws_smoke_s10q=EMBED | dict(encoder="tu-convnext_small", init="embed9st_last.pt", emb_head="wide",
                                head_lr_mult=1.0, train_hours=0.08, val_every_min=2, n_val_tiles=16, infer_limit=4,
                                infer_reserve_hours=0.3, lr=1e-4, warmup_steps=50, emb_split_tau=0.75, tile_h=4096,
                                batch=2, emb_w=0.75, emb_px=8192, shuffle_buffer=48, pal_bilevel_weight=6.0,
                                bilevel_p=0.25, dither_p=0.25, holdout=("b12",), infer_batches=("b12",),
                                infer_order=None, amp_dtype="bf16", clip_grad=1.0, guard=True, infer_from="last"),
    aws_smoke_b10q=EMBED | dict(encoder="tu-convnext_base", init="embed9bt_last.pt", emb_head="wide",
                                head_lr_mult=1.0, train_hours=0.08, val_every_min=2, n_val_tiles=16, infer_limit=4,
                                infer_reserve_hours=0.3, lr=1e-4, warmup_steps=50, emb_split_tau=0.75, tile_h=4096,
                                batch=2, emb_w=0.75, emb_px=8192, shuffle_buffer=48, pal_bilevel_weight=6.0,
                                bilevel_p=0.25, dither_p=0.25, holdout=("b12",), infer_batches=("b12",),
                                infer_order=None, amp_dtype="bf16", clip_grad=1.0, guard=True, infer_from="last"),
    # new encoder families (see NEWFAM): EfficientNetV2-M (a CNN of MBConv / fused-MBConv blocks, timm
    # tf_efficientnetv2_m) and SegFormer's MiT-b2 (a transformer: overlapping patch embeddings, efficient global
    # attention; smp's mit_b2). AdamW weight decay 0.01 for the transformer (1e-4 elsewhere).
    embed11e=NEWFAM | dict(encoder="tu-tf_efficientnetv2_m", train_hours=7.0, infer_reserve_hours=1.9, lr=5e-4,
                           warmup_steps=1000),
    aws_smoke_e11=NEWFAM | dict(encoder="tu-tf_efficientnetv2_m", lr=5e-4) | SMOKE,
    embed11m=NEWFAM | dict(encoder="mit_b2", train_hours=7.0, infer_reserve_hours=2.8, lr=3e-4, warmup_steps=1500,
                           wd=0.01),
    aws_smoke_m11=NEWFAM | dict(encoder="mit_b2", lr=3e-4, wd=0.01) | SMOKE,
    infer_m11last=dict(train_hours=0, val_every_min=0, n_val_tiles=0, infer_limit=0, holdout=("b12",),
                       infer_batches=("b12",), infer_order=None, emb_split_tau=0.75, encoder="mit_b2",
                       amp_dtype="bf16", infer_reserve_hours=2.8, weights="embed11m_last.pt"),
    aws_smoke_w=EMBED | dict(init="embed3t_best.pt", emb_head="wide", head_lr_mult=5.0, train_hours=0.08,
                             val_every_min=2, n_val_tiles=16, infer_limit=4, infer_reserve_hours=0.3, lr=1e-4,
                             warmup_steps=50, emb_split_tau=0.75, tile_h=2048, batch=4, emb_w=0.75, emb_px=4096,
                             shuffle_buffer=96, holdout=("b12",), infer_batches=("b12",), infer_order=None),
    aws_smoke=EMBED | dict(train_hours=0.08, val_every_min=2, n_val_tiles=16, infer_limit=4, infer_reserve_hours=0.3,
                           lr=2e-4, emb_split_tau=0.75),
)
HX = dict(hx=True, holdout=("hx", "b12"), infer_batches=("hx", "b12"), infer_order=("hx", "b12"), infer_from="last")
NUM = dict(amp_dtype="bf16", clip_grad=1.0, guard=True)
RUNS |= dict(
    h6c=RUNS["embed6c"] | HX | NUM | dict(stop_frac=0.5),            # v13: embed6c's 210-min checkpoint
    h7c=RUNS["embed7c"] | HX | dict(init="h6c_last.pt"),             # v14
    h7ct=RUNS["embed7ct"] | HX | dict(init="h7c_last.pt"),           # v15
    h8s=RUNS["embed8s"] | HX,                                        # v16
    h9st=RUNS["embed9st"] | HX | dict(init="h8s_last.pt"),           # v17
    h8b=RUNS["embed8b"] | HX,                                        # v18
    h9bt=RUNS["embed9bt"] | HX | dict(init="h8b_last.pt"),           # v19l
    hres=dict(train_hours=8.0, val_every_min=30, n_val_tiles=256, infer_limit=0) | HX,
    hcnt=dict(train_hours=3.3, val_every_min=30, n_val_tiles=384, infer_limit=0, lr=3e-4, warmup_steps=200,
              init="hres_last.pt") | HX,
)
FULL = dict(train_hours=0, val_every_min=0, n_val_tiles=0, infer_limit=0, holdout=("b12",), infer_batches=("b12",),
            infer_order=("b12full",), emb_split_tau=0.75)
RUNS |= dict(
    infer_full_v3=FULL | dict(weights="unet_v2_best.pt"),          # ResNet34 (dataset rogii-unet-v2): the v3 maps
    infer_full_v4=FULL | dict(weights="unet_v3_best.pt"),          # + count classes (rogii-unet-v3): the v4 maps
    infer_full_v13=FULL | dict(encoder="tu-convnext_tiny", weights="embed6c_best.pt"),          # fp16, as embed6c ran
    infer_full_v14=FULL | dict(encoder="tu-convnext_tiny", amp_dtype="bf16", weights="embed7c_best.pt"),
    infer_full_v15=FULL | dict(encoder="tu-convnext_tiny", amp_dtype="bf16", weights="embed7ct_best.pt"),
    infer_full_v16=FULL | dict(encoder="tu-convnext_small", amp_dtype="bf16", weights="embed8s_best.pt"),
    infer_full_v17=FULL | dict(encoder="tu-convnext_small", amp_dtype="bf16", weights="embed9st_best.pt"),
    infer_full_v18=FULL | dict(encoder="tu-convnext_base", amp_dtype="bf16", infer_reserve_hours=2.2,
                               weights="embed8b_best.pt"),
    infer_full_v9a=FULL | dict(weights="embed2_best.pt"),
    infer_full_v9b=FULL | dict(weights="embed2t_best.pt"),
    infer_full_v10a=FULL | dict(weights="embed3_final_best.pt"),
    infer_full_v10b=FULL | dict(weights="embed3t_final_best.pt"),
)
RUNS |= {f"infer_fullh_{v}": RUNS[h] | FULL | dict(hx=False, infer_order=("hxfull",), weights=f"{h}_last.pt")
         for v, h in dict(v3="hres", v4="hcnt", v13="h6c", v14="h7c", v15="h7ct", v16="h8s", v17="h9st", v18="h8b",
                          v19l="h9bt").items()}
RUNS["hx_smoke"] = RUNS["h6c"] | SMOKE   # ~2.5 min of training (stop_frac), then last.pt inference of 4 + 4 wells
RUNS["st13b"] = RUNS["st13a"] | dict(pinst_half="B")   # self-training, the other half of the test wells
RUNS["local_pinst"] = RUNS["aws_smoke_pinst"] | dict(init=None, infer_order=("b12", "test"), pinst="pinst13s")   # TEST_LOCAL=1 dry run (resnet18, no weights)
CFG |= RUNS[RUN]
INFER_ONLY = RUN in ("infer", "embsplit") or RUN.startswith("infer_") or "ROGII_WEIGHTS" in os.environ   # weights from a dataset, no training
WRITTEN = [0]  # bytes of probability PNGs this rank has written, over every infer() call
if LOCAL:  # a CPU dry run of every code path
    CFG |= dict(train_hours=0.02, val_every_min=0.5, n_val_tiles=8, infer_limit=3, batch=2, tile=256,
                bands_per_well=2, shuffle_buffer=16, infer_rows=512, infer_batch=1, train_workers=0, infer_workers=0,
                ckpt_every_min=0.1, tile_h=512 if CFG["tile_h"] else None, guard_every=5)
    if not INFER_ONLY and not CFG["init"]:  # loaded weights fix the encoder
        CFG["encoder"] = "resnet18"
if os.environ.get("ROGII_ENV") == "aws":   # infra/sky/aws_unet.sh: GPUs on one box, 16 vCPU, a 200 GB disk
    CFG |= dict(batch=CFG["batch"] * 2 // max(1, torch.cuda.device_count()),
                train_workers=int(os.environ.get("ROGII_WORKERS", "10")),
                infer_workers=int(os.environ.get("ROGII_INFER_WORKERS", "10")),
                infer_batch=int(os.environ.get("ROGII_INFER_BATCH", "6")),
                session_hours=float(os.environ.get("ROGII_SESSION_H", CFG["session_hours"])))
# reproduction package: a run that is given one of the supplied checkpoints only infers with it (run/env.sh)
if "ROGII_WEIGHTS" in os.environ:
    CFG |= dict(train_hours=0, weights=os.environ["ROGII_WEIGHTS"])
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
    if CFG["hx"]:   # the files keep their real batch folders; only the batch label moves
        hx = w.batch.isin(["b10", "b11"]) | (w["mode"].isin(["P", "1"]) & ~w.batch.isin(["b10", "b11", "b12"])
                                             & w.id.str[-1].isin(list("012")))
        w.loc[hx, "batch"] = "hx"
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


def tile_hw():
    return (CFG["tile_h"] or CFG["tile"]), CFG["tile"]


def sample_well(w, rng, n_bands, tiles_per_band, T=None):
    """Yield (img uint8 THxTWx3, k uint8 THxTW, weight uint8 THxTW, 0, inst) tiles centred inside the zone rectangles.
    k = curves per pixel capped at classes - 1 (0 = background), from the count mask (k > 0 is the curve mask).
    inst (emb_dim > 0): uint8 curve instance (1 + index in the well's curves, 0 = none; overlaps: the later curve),
    from train_masks; None without an embedding head."""
    TH, TW = tile_hw()
    m = cv2.imread(w.cnt, cv2.IMREAD_UNCHANGED)
    assert m is not None and m.shape == (w.ch, w.cw), (w.id, None if m is None else m.shape, w.ch, w.cw)
    inst = None
    if CFG["emb_dim"]:
        inst = cv2.imread(w.msk, cv2.IMREAD_UNCHANGED)
        assert inst is not None and inst.shape == (w.ch, w.cw), (w.id, None if inst is None else inst.shape)
        if inst.dtype != np.uint8:   # > 255 curves: the extra ones are ignored
            inst = np.where(inst > 255, 0, inst).astype(np.uint8)
    full = lut = None
    if w["mode"] in ("P", "1"):  # decoded whole, but kept at 1 byte/px; bands go through the palette
        full, lut = indexed(w.img)
    rects = w.rects
    area = ((rects[:, 2] - rects[:, 0]) * (rects[:, 3] - rects[:, 1])).astype(float)
    for _ in range(n_bands):
        r = rects[rng.choice(len(rects), p=area / area.sum())]
        ty = int(np.clip(rng.uniform(r[1], r[3]) - TH / 2, 0, max(0, w.ch - TH)))
        ty1 = min(ty + TH, w.ch)
        rows = lut[full[ty:ty1]] if full is not None else read_rows(w.img, ty, ty1)
        cand = rects[(rects[:, 1] < ty1) & (rects[:, 3] > ty)]
        for _ in range(tiles_per_band):
            rr = cand[rng.integers(len(cand))]
            tx = int(np.clip(rng.uniform(rr[0], rr[2]) - TW / 2, 0, max(0, w.cw - TW)))
            img = pad_to(rows[:, tx:tx + TW], TH, TW, 255)
            fg = pad_to(np.minimum(m[ty:ty1, tx:tx + TW], CFG["classes"] - 1).astype(np.uint8), TH, TW, 0)
            wt = np.zeros((TH, TW), np.uint8)
            for q in cand:
                ya, yb = max(q[1] - ty, 0), min(q[3] - ty, ty1 - ty)
                xa, xb = max(q[0] - tx, 0), min(q[2] - tx, min(TW, w.cw - tx))
                if yb > ya and xb > xa:
                    wt[ya:yb, xa:xb] = 1
            it = None if inst is None else pad_to(inst[ty:ty1, tx:tx + TW], TH, TW, 0)
            yield img, fg, wt, 0, it


def load_pseudo(test_root):
    """Pseudo-labelled test wells (rogii-test-pseudo): id, mode, H, W, pos + mask and image paths."""
    root = os.path.dirname(find("pseudo.csv"))
    mdir = os.path.join(root, "test_pseudo")
    if not os.path.isdir(mdir):
        mdir = find("test_pseudo")
    p = pd.read_csv(os.path.join(root, "pseudo.csv"), dtype={"id": str})
    imgs = {os.path.splitext(f)[0]: os.path.join(test_root, d, f)
            for d in ("test_images_01", "test_images_02") for f in os.listdir(os.path.join(test_root, d))}
    p["img"] = p.id.map(imgs)
    p["msk"] = [os.path.join(mdir, f"{i}.png") for i in p.id]
    p = p[p.img.notna() & p.msk.map(os.path.exists)].reset_index(drop=True)
    return p


def load_pinst(tag, half):
    """Pseudo-instance test wells (prep/pseudo_inst.py): tars <tag>_*.tar under the input root, extracted once to
    /tmp/<tag>/ by rank 0. Rows in load_wells' layout (batch "tp", one rectangle = the whole scan), half `half`."""
    import glob
    import tarfile
    d = f"/tmp/{tag}"
    if RANK == 0 and not os.path.isdir(d):
        tars = sorted(glob.glob(os.path.join(os.path.dirname(find(f"{tag}_0.tar")), f"{tag}_*.tar")))
        os.makedirs(d + ".part", exist_ok=True)
        for t in tars:
            with tarfile.open(t) as tf:
                tf.extractall(d + ".part")
        os.rename(d + ".part", d)
        log(f"{tag}: extracted {len(tars)} tars to {d}")
    while not os.path.isdir(d):
        time.sleep(5)
    p = pd.read_csv(f"{d}/pinst.csv", dtype={"id": str})
    if half:
        p = p[p.half == half]
    p = p[p.curve_px > 0].reset_index(drop=True)
    p["batch"], p["x0"], p["y0"], p["x1"], p["y1"] = "tp", 0, 0, p.W, p.H
    p["cw"], p["ch"] = p.W, p.H
    p["rects"] = [np.array([[0, 0, w, h]], np.int64) for w, h in zip(p.W, p.H)]
    p["area"] = (p.W * p.H).astype(float)
    p["img"] = [f"{d}/images/{i}.tif" for i in p.id]
    p["msk"] = [f"{d}/masks/{i}.png" for i in p.id]
    p["cnt"] = [f"{d}/counts/{i}.png" for i in p.id]
    missing = [f for f in list(p.img) + list(p.msk) + list(p.cnt) if not os.path.exists(f)]
    assert not missing, f"{len(missing)} pinst files missing, e.g. {missing[:3]}"
    return p


def sample_pseudo(w, rng, n_bands, tiles_per_band, T):
    """Tiles of a pseudo-labelled test well, centred near confident curve pixels: (img, k, weight, 1, inst) with
    k = 1 on pseudo curve pixels and weight 0 where the label is 255 (ignored); inst all 0 (no identity known).
    Square T x T tiles: RUN=selftrain only."""
    m = cv2.imread(w.msk, cv2.IMREAD_UNCHANGED)
    full, lut = indexed(w.img)
    assert m is not None and m.shape == full.shape, (w.id, None if m is None else m.shape, full.shape)
    H, W = m.shape
    rows = np.flatnonzero((m == 1).any(1))
    if len(rows) == 0:
        return
    for _ in range(n_bands):
        cy = int(rows[rng.integers(len(rows))])
        ty = int(np.clip(cy - rng.integers(T // 4, 3 * T // 4), 0, max(0, H - T)))
        ty1 = min(ty + T, H)
        band = m[ty:ty1]
        _, xs = np.nonzero(band == 1)
        for _ in range(tiles_per_band):
            cx = int(xs[rng.integers(len(xs))]) if len(xs) else int(rng.integers(W))
            tx = int(np.clip(cx - rng.integers(T // 4, 3 * T // 4), 0, max(0, W - T)))
            lab = band[:, tx:tx + T]
            img = pad_to(lut[full[ty:ty1, tx:tx + T]], T, T, 255)
            k = pad_to((lab == 1).astype(np.uint8), T, T, 0)
            wt = pad_to((lab != 255).astype(np.uint8), T, T, 0)
            yield img, k, wt, 1, (np.zeros((T, T), np.uint8) if CFG["emb_dim"] else None)


class TileStream(torch.utils.data.IterableDataset):
    def __init__(self, wells, seed, pseudo=None, pin=None):
        self.wells, self.seed, self.pseudo, self.pin = wells, seed, pseudo, pin
        p = np.sqrt(wells.area.values) * np.where(wells["mode"].isin(["P", "1"]), CFG["pal_bilevel_weight"], 1.0)
        self.p = p / p.sum()
        if pseudo is not None and len(pseudo):
            q = np.sqrt(pseudo.pos.values.astype(float))
            self.q = q / q.sum()
        if pin is not None and len(pin):
            r = np.sqrt(pin.area.values) * np.where(pin["mode"].isin(["P", "1"]), CFG["pal_bilevel_weight"], 1.0)
            self.r = r / r.sum()

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, wi.id if wi else 0, int(time.time())])
        buf = []
        while True:
            if self.pin is not None and len(self.pin) and rng.random() < CFG["pinst_p"]:
                w = self.pin.iloc[rng.choice(len(self.pin), p=self.r)]
                gen = sample_well
            elif self.pseudo is not None and len(self.pseudo) and rng.random() < CFG["pseudo_p"]:
                w = self.pseudo.iloc[rng.choice(len(self.pseudo), p=self.q)]
                gen = sample_pseudo
            else:
                w = self.wells.iloc[rng.choice(len(self.wells), p=self.p)]
                gen = sample_well
            try:
                buf.extend(gen(w, rng, CFG["bands_per_well"], CFG["tiles_per_band"], CFG["tile"]))
            except Exception as e:  # noqa: BLE001  one bad well must not kill a 9-hour run
                print(f"sample_well {w.id}: {type(e).__name__}: {e}", flush=True)
                continue
            while len(buf) > CFG["shuffle_buffer"]:
                yield buf.pop(rng.integers(len(buf)))


def collate(items):
    img, fg, wt, ps, inst = zip(*items)
    return (torch.from_numpy(np.stack(img)), torch.from_numpy(np.stack(fg)), torch.from_numpy(np.stack(wt)),
            torch.tensor(ps, dtype=torch.float32),
            None if inst[0] is None else torch.from_numpy(np.stack(inst)))


# ---------------------------------------------------------------- model, augmentation, loss

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_input(img_u8, dev):
    """uint8 (B,H,W,3) -> normalised float (B,3,H,W) on dev, channels_last (the fast layout for AMP convs)."""
    x = img_u8.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    return ((x - MEAN.to(dev)) / STD.to(dev)).contiguous(memory_format=torch.channels_last)


class TwoHeads(torch.nn.Module):
    """smp's segmentation head (classes channels) plus an embedding head on the same decoder output: the model
    returns classes + E channels, the embedding last."""

    def __init__(self, seg, cin, E):
        super().__init__()
        self.seg = seg
        self.emb = torch.nn.Sequential(torch.nn.Conv2d(cin, 32, 3, padding=1), torch.nn.BatchNorm2d(32),
                                       torch.nn.ReLU(inplace=True), torch.nn.Conv2d(32, E, 1))

    def forward(self, d):
        return torch.cat([self.seg(d), self.emb(d)], 1)


DEC = (256, 128, 64, 32, 16)   # smp.Unet's decoder channels (its default): block i runs at 1/2^(4-i) resolution


class WideHeads(TwoHeads):
    """TwoHeads whose embedding head also sees deeper decoder features (CFG emb_head="wide"): the outputs of decoder
    blocks emb_taps (default 1, 2, 3: 128, 64, 32 channels at 1/8, 1/4, 1/2 resolution; kept by forward hooks, so the
    state dict keys stay the same), upsampled to 1/2 resolution, through `mid` (3x3 conv, emb_mid channels), upsampled
    again and fed to the first embedding conv next to the full-resolution decoder output (16 channels). load_weights
    starts that conv's weights on the mid channels at zero: a small head's checkpoint is the same function at step 0.
    Why: the small head reads only the decoder's last 16 channels (train embedding loss ~0.44 vs val 0.49 on embed3:
    capacity-bound rather than overfitting)."""

    def __init__(self, seg, cin, E, blocks, taps, mid):
        super().__init__(seg, cin, E)
        self.taps, self._feats = tuple(taps), {}
        for i in self.taps:
            blocks[i].register_forward_hook(self._keep(i))
        self.mid = torch.nn.Sequential(torch.nn.Conv2d(sum(DEC[i] for i in self.taps), mid, 3, padding=1),
                                       torch.nn.BatchNorm2d(mid), torch.nn.ReLU(inplace=True))
        self.emb[0] = torch.nn.Conv2d(cin + mid, 32, 3, padding=1)

    def _keep(self, i):
        def hook(module, inputs, output):
            self._feats[i] = output
        return hook

    def forward(self, d):
        h2 = (d.shape[2] // 2, d.shape[3] // 2)
        f = [F.interpolate(self._feats.pop(i), size=h2, mode="bilinear", align_corners=False) for i in self.taps]
        m = F.interpolate(self.mid(torch.cat(f, 1)), size=d.shape[2:], mode="bilinear", align_corners=False)
        return torch.cat([self.seg(d), self.emb(torch.cat([d, m], 1))], 1)


def make_model(pretrained, classes=None):
    m = smp.Unet(CFG["encoder"], encoder_weights="imagenet" if pretrained else None, in_channels=3,
                 classes=classes or CFG["classes"], decoder_channels=DEC)
    if CFG["emb_dim"]:
        seg, cin = m.segmentation_head, m.segmentation_head[0].in_channels
        if CFG["emb_head"] == "wide":
            m.segmentation_head = WideHeads(seg, cin, CFG["emb_dim"], m.decoder.blocks, CFG["emb_taps"],
                                            CFG["emb_mid"])
        else:
            m.segmentation_head = TwoHeads(seg, cin, CFG["emb_dim"])
    return m


def load_weights(model, path):
    """A state dict into model. A checkpoint with fewer output channels (v1-v3: the curve pixel only) fills the first
    channels of the head; the other channels keep their fresh initialisation. A checkpoint without the embedding
    head (v1-v6) goes into TwoHeads.seg, and the embedding head starts fresh."""
    sd = torch.load(path, map_location="cpu")
    own = model.state_dict()
    two = "segmentation_head.seg.0.weight" in own
    if two and "segmentation_head.0.weight" in sd:
        sd = {("segmentation_head.seg." + k[len("segmentation_head."):] if k.startswith("segmentation_head.") else k): v
              for k, v in sd.items()}
    head = "segmentation_head.seg.0." if two else "segmentation_head.0."
    for k in (head + "weight", head + "bias"):
        if k in sd and sd[k].shape != own[k].shape:
            t = own[k].clone()
            t[: sd[k].shape[0]] = sd[k]
            sd[k] = t
            log(f"{k}: {tuple(sd[k].shape)} with the checkpoint's first channels")
    k = "segmentation_head.emb.0.weight"   # a small head's checkpoint into WideHeads: zero weights on the mid channels
    if "segmentation_head.mid.0.weight" in own and k in sd and sd[k].shape != own[k].shape:
        t = torch.zeros_like(own[k])
        t[:, : sd[k].shape[1]] = sd[k]
        log(f"{k}: {tuple(t.shape)}, the checkpoint's {sd[k].shape[1]} input channels + zeros on the mid channels")
        sd[k] = t
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected or any(not k.startswith(("segmentation_head.emb.", "segmentation_head.mid.")) for k in missing):
        raise RuntimeError(f"{path}: missing {missing}, unexpected {unexpected}")
    if missing:
        log(f"fresh (not in {os.path.basename(path)}): {len(missing)} embedding-head tensors")


def forward(model, x):
    dtype = torch.bfloat16 if CFG["amp_dtype"] == "bf16" else torch.float16
    with torch.autocast("cuda", dtype=dtype, enabled=x.is_cuda):
        return model(x)


OOM = getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError
X_OVERLAP = 256   # columns shared by the two halves of a window that is split in x (a multiple of 32)


def oom_safe(fwd, x, stats, depth=0):
    """fwd(x) for a batch of inference windows x (B, R, W, 3; W a multiple of 32) -> (B, C, R, W), surviving CUDA
    out-of-memory errors. embed11m (MiT-b2: the attention of a window grows with W^2) died on its first test well:
    2,976 px wide, 6 windows, 12.7 GB for one softmax while 20.7 GB of the GPU were reserved but unallocated (the
    cache of the training tiles and of 415 b12 wells of other widths), and its writer thread then kept the dead
    process alive until the TTL. Steps: free the cache and retry; the batch in halves; one window in two x halves
    that share X_OVERLAP columns, each kept up to the middle of the overlap. The recovery runs outside the except
    blocks, which would keep the failed forward's tensors alive."""
    try:
        return fwd(x)
    except OOM:
        pass
    stats["oom"] = stats.get("oom", 0) + 1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if depth == 0:
        try:
            return fwd(x)
        except OOM:
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    B, W = x.shape[0], x.shape[2]
    if B > 1:
        stats["oom_halved"] = stats.get("oom_halved", 0) + 1
        return torch.cat([oom_safe(fwd, x[:B // 2], stats, depth + 1), oom_safe(fwd, x[B // 2:], stats, depth + 1)])
    if W < 4 * X_OVERLAP:
        raise RuntimeError(f"out of memory on a single window of {x.shape[1]} x {W} px")
    stats["oom_xsplit"] = stats.get("oom_xsplit", 0) + 1
    mid, h = (W // 2) // 32 * 32, X_OVERLAP // 2
    left = oom_safe(fwd, x[:, :, :mid + h], stats, depth + 1)[..., :mid]
    right = oom_safe(fwd, x[:, :, mid - h:], stats, depth + 1)[..., h:]
    return torch.cat([left, right], dim=-1)


def params_finite(model):
    """True when every floating-point parameter and buffer (BatchNorm statistics too) is finite. One device sync."""
    flags = [torch.isfinite(t).all() for t in model.state_dict().values() if t.is_floating_point()]
    return bool(torch.stack(flags).all())


def augment(x, y, w, inst=None):
    """GPU augmentation on x in [0,1] (B,3,H,W). Covers the test shift: many more bilevel and palette scans.
    y, w and inst (B,1,H,W float, or None) follow the flips and the rescale (nearest)."""
    B, dev = x.shape[0], x.device
    if inst is None:
        inst = torch.zeros_like(y)

    def pick(p):
        return (torch.rand(B, device=dev) < p).view(B, 1, 1, 1)

    for dim in (3, 2):
        f = pick(0.5)
        x, y, w, inst = (torch.where(f, t.flip(dim), t) for t in (x, y, w, inst))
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
        Hh, Ww = x.shape[-2:]
        x = F.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False)
        y, w, inst = (F.interpolate(t, scale_factor=s, mode="nearest") for t in (y, w, inst))
        if s >= 1:
            x, y, w, inst = (t[..., :Hh, :Ww] for t in (x, y, w, inst))
        else:
            pad = (0, Ww - x.shape[-1], 0, Hh - x.shape[-2])
            x, y, w, inst = F.pad(x, pad, value=1.0), F.pad(y, pad), F.pad(w, pad), F.pad(inst, pad)
    if CFG["dither_p"] > 0:  # after the rescale, so the dither stays pixel-sized
        x = torch.where(pick(CFG["dither_p"]), dither(x), x)
    return x, y, w, inst


def paste_curves(x, y, w, inst):
    """Copy-paste contact augmentation (2026-12-12; CFG paste_p > 0, training only, before augment). Per tile with
    probability paste_p, one labelled curve of ANOTHER tile in the batch is drawn over this tile, shifted sideways onto
    one of this tile's own curves (+- paste_jitter px), so real ink touches or crosses them while the identity of every
    pixel stays known. Where the two overlap the pasted curve wins, as the annotation's later curve does: its pixels
    take a new instance id, the count map gains one curve there, and the zone weight is set on them. On grey tiles the
    ink becomes its luminance, on bilevel (0 / 1) tiles a threshold of it. x (B,3,H,W) in [0,1]; y, w, inst (B,1,H,W)
    float. Returns new tensors (the inputs are not modified)."""
    B, _, H, W = x.shape
    if B < 2:
        return x, y, w, inst
    x, y, w, inst = x.clone(), y.clone(), w.clone(), inst.clone()
    C, J = CFG["classes"], int(CFG["paste_jitter"])
    for b in range(B):
        if float(torch.rand(())) >= CFG["paste_p"]:
            continue
        d = (b + 1 + int(torch.randint(B - 1, ()))) % B          # a donor tile other than b
        ids_d, ids_t = torch.unique(inst[d, 0]), torch.unique(inst[b, 0])
        ids_d, ids_t = ids_d[ids_d > 0], ids_t[ids_t > 0]
        if ids_d.numel() == 0 or ids_t.numel() == 0:
            continue
        m = inst[d, 0] == ids_d[int(torch.randint(ids_d.numel(), ()))]
        cols_d = m.nonzero()[:, 1]
        if cols_d.numel() < CFG["paste_min_px"]:
            continue
        cols_t = (inst[b, 0] == ids_t[int(torch.randint(ids_t.numel(), ()))]).nonzero()[:, 1]
        s = int(round(float(cols_t.float().mean() - cols_d.float().mean()))) + int(torch.randint(-J, J + 1, ()))
        if abs(s) >= W:
            continue
        m, ink = torch.roll(m, s, dims=1), torch.roll(x[d], s, dims=2)
        if s > 0:
            m[:, :s] = False
        elif s < 0:
            m[:, W + s:] = False
        if not bool(m.any()):
            continue
        # the label band is ~4 px wide, thin ink fills only part of it: draw only the donor's INK pixels (dark or
        # coloured), not its background, or a 1-bit donor leaves a pale ghost stroke; the labels take the whole band
        lum_d = 0.299 * ink[0] + 0.587 * ink[1] + 0.114 * ink[2]
        draw = m & ((lum_d < 0.8) | ((ink.max(0).values - ink.min(0).values) > 0.25))
        xt = x[b]
        if float((xt.max(0).values - xt.min(0).values).max()) < 0.02:          # a grey tile
            lum = lum_d
            if float(((xt > 0.02) & (xt < 0.98)).float().mean()) < 0.001:     # bilevel
                lum = (lum > 0.5).float()
            ink = lum.expand(3, H, W)
        x[b] = torch.where(draw, ink, xt)
        y[b, 0] = torch.where(m, (y[b, 0] + 1).clamp(max=C - 1), y[b, 0])
        inst[b, 0] = torch.where(m, inst[b, 0].max() + 1, inst[b, 0])
        w[b, 0] = torch.where(m, torch.ones_like(w[b, 0]), w[b, 0])
    return x, y, w, inst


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


def emb_pixels(valid, n_max):
    """Flat indices of up to n_max valid pixels (random when there are more)."""
    idx = torch.nonzero(valid.flatten(), as_tuple=False).squeeze(1)
    if idx.numel() > n_max:
        idx = idx[torch.randperm(idx.numel(), device=idx.device)[:n_max]]
    return idx


def touch_mask(inst, r):
    """(B, H, W) bool: labelled pixels with a DIFFERENT curve's labelled pixel within r px (square window)."""
    x = inst.float().unsqueeze(1)                    # 0 = background
    big = torch.full_like(x, float(inst.max()) + 1.0)
    mx = F.max_pool2d(x, 2 * r + 1, stride=1, padding=r)
    mn = -F.max_pool2d(-torch.where(x > 0, x, big), 2 * r + 1, stride=1, padding=r)
    return ((mx != mn) & (x > 0)).squeeze(1)


def disc_loss(emb, inst, valid, sample=True):
    """Discriminative loss (De Brabandere et al. 2017) per tile, averaged over tiles with labelled curve pixels.
    emb (B, E, H, W) float32, inst (B, H, W) long, valid (B, H, W) bool. Returns (loss, nearest-mean accuracy
    numerator, denominator); the accuracy counts pixels of tiles with >= 2 curves whose own curve's mean is the
    nearest one (what a linker asks of an embedding)."""
    dv, dd = CFG["emb_dv"], CFG["emb_dd"]
    B, E = emb.shape[:2]
    # a zero that is still in the graph: with no labelled pixel in a batch, the embedding head must get a (zero)
    # gradient anyway, or DDP waits for it forever
    total, nb, hit, cnt_px = emb.sum() * 0.0, 0, 0.0, 0.0
    touch = touch_mask(inst, CFG["emb_touch_r"]) & valid if sample and CFG["emb_touch"] > 0 else None
    for b in range(B):
        if touch is not None:
            it = emb_pixels(touch[b], int(CFG["emb_px"] * CFG["emb_touch"]))
            idx = torch.cat([it, emb_pixels(valid[b], CFG["emb_px"] - it.numel())])
        else:
            idx = emb_pixels(valid[b], CFG["emb_px"] if sample else 1 << 30)
        if idx.numel() < 2:
            continue
        e = emb[b].flatten(1)[:, idx].T
        u, li = torch.unique(inst[b].flatten()[idx], return_inverse=True)
        C = len(u)
        n = torch.bincount(li, minlength=C).float()
        mu = torch.zeros(C, E, device=e.device).index_add_(0, li, e) / n[:, None]
        pull = torch.clamp((e - mu[li]).norm(dim=1) - dv, min=0) ** 2
        lv = (torch.zeros(C, device=e.device).index_add_(0, li, pull) / n).mean()
        ld = emb.new_zeros(())
        if C > 1:
            dm = torch.cdist(mu, mu)
            off = ~torch.eye(C, dtype=torch.bool, device=e.device)
            ld = (torch.clamp(2 * dd - dm[off], min=0) ** 2).mean()
            hit += float((torch.cdist(e, mu).argmin(1) == li).sum())
            cnt_px += float(len(li))
        total = total + lv + ld + 0.001 * mu.norm(dim=1).mean()
        nb += 1
    return total / max(nb, 1), hit, cnt_px


def loss_fn(logit, k, w, ps=None, inst=None):
    """logit (B, C + E, H, W): channel 0 = curve pixel; channels 1..C-1 = how many curves (1, 2, 3+) cover a curve
    pixel; channels C.. = the embedding (emb_dim > 0). k (B, 1, H, W): curves per pixel (0 = background), capped at
    C - 1. w: 1 inside the zone rectangles (pseudo tiles: 1 where labelled). ps (B,): 1 for a pseudo-labelled tile,
    whose count head gets no loss. inst (B, H, W) long: curve instance (0 = none), for the embedding loss."""
    logit = logit.float()
    y = (k > 0).float()
    l0 = logit[:, :1]
    bce = (F.binary_cross_entropy_with_logits(l0, y, reduction="none") * w).sum() / w.sum().clamp(min=1)
    p = torch.sigmoid(l0) * w
    inter = (p * y).sum((1, 2, 3))
    den = p.sum((1, 2, 3)) + (y * w).sum((1, 2, 3))
    dice = 1 - ((2 * inter + 1) / (den + 1)).mean()
    loss, ce, em = bce + dice, torch.zeros((), device=logit.device), torch.zeros((), device=logit.device)
    C = CFG["classes"]
    if C > 1:
        tgt = (k[:, 0].clamp(1, C - 1) - 1).long()
        cw = torch.tensor(CFG["count_cw"][: C - 1], device=logit.device)
        wpx = (w * y)[:, 0] * cw[tgt]
        if ps is not None:
            wpx = wpx * (1 - ps.to(wpx.device)).view(-1, 1, 1)
        ce = (F.cross_entropy(logit[:, 1:C], tgt, reduction="none") * wpx).sum() / wpx.sum().clamp(min=1)
        loss = loss + CFG["count_w"] * ce
    if CFG["emb_dim"] and inst is not None:
        valid = (inst > 0) & (w[:, 0] > 0) & (k[:, 0] > 0)
        em, _, _ = disc_loss(logit[:, C:C + CFG["emb_dim"]], inst, valid)
        loss = loss + CFG["emb_w"] * em
    return loss, bce, dice, ce, em


# ---------------------------------------------------------------- training

def make_val(wells, n, seed):
    rng = np.random.default_rng(seed)
    tiles = []
    for i in rng.permutation(len(wells))[:n]:
        tiles.extend(sample_well(wells.iloc[i], rng, 1, 1))
    return collate(tiles)


@torch.no_grad()
def validate(model, val, dev):
    """dice of curve pixels at 0.5, BCE, and for the count head, over curve pixels in the zone: recall, precision
    and F1 of "2+ curves" and the accuracy of the count class. With an embedding head: the discriminative loss and
    the nearest-mean accuracy over all labelled curve pixels of tiles with >= 2 curves."""
    model.eval()
    inter = den = bce_sum = wsum = 0.0
    tp2 = t2 = p2 = acc = nfg = 0.0
    em_sum = em_n = hit = npx = 0.0
    C = CFG["classes"]
    for i in range(0, len(val[0]), CFG["batch"]):
        img, kk, wt = (t[i:i + CFG["batch"]] for t in val[:3])
        k, w = kk.to(dev).unsqueeze(1).float(), wt.to(dev).unsqueeze(1).float()
        y = (k > 0).float()
        out = forward(model, to_input(img, dev)).float()
        logit = out[:, :1]
        bce_sum += float((F.binary_cross_entropy_with_logits(logit, y, reduction="none") * w).sum())
        wsum += float(w.sum())
        p = (torch.sigmoid(logit) > 0.5).float() * w
        inter += float((p * y).sum())
        den += float(p.sum() + (y * w).sum())
        if C > 1:
            m = (w * y)[:, 0] > 0
            pk = out[:, 1:C].argmax(1) + 1
            tk = k[:, 0].clamp(1, C - 1)
            tp2 += float(((pk >= 2) & (tk >= 2) & m).sum())
            t2 += float(((tk >= 2) & m).sum())
            p2 += float(((pk >= 2) & m).sum())
            acc += float(((pk == tk) & m).sum())
            nfg += float(m.sum())
        if CFG["emb_dim"] and val[4] is not None:
            inst = val[4][i:i + CFG["batch"]].to(dev).long()
            valid = (inst > 0) & (w[:, 0] > 0) & (k[:, 0] > 0)
            el, h, n = disc_loss(out[:, C:C + CFG["emb_dim"]], inst, valid, sample=False)
            em_sum, em_n, hit, npx = em_sum + float(el) * len(img), em_n + len(img), hit + h, npx + n
    model.train()
    rec, prec = tp2 / max(t2, 1), tp2 / max(p2, 1)
    v = dict(val_dice=2 * inter / max(den, 1), val_bce=bce_sum / max(wsum, 1), val_k2_rec=rec, val_k2_prec=prec,
             val_k2_f1=2 * rec * prec / max(rec + prec, 1e-9), val_k_acc=acc / max(nfg, 1),
             val_k2_share=t2 / max(nfg, 1))
    if CFG["emb_dim"]:
        v |= dict(val_emb_loss=em_sum / max(em_n, 1), val_emb_acc=hit / max(npx, 1))
    return v


def infer_weights():
    """The checkpoint a training run infers with (CFG infer_from): last.pt when asked for and present, else best.pt."""
    last = f"{OUT}/last.pt"
    return last if CFG["infer_from"] == "last" and os.path.exists(last) else f"{OUT}/best.pt"


def val_score(v):
    """Checkpoint selection: curve-pixel dice, plus the count head's "2+ curves" F1 when there is one, plus the
    embedding's nearest-mean accuracy (weight emb_score_w) when there is one."""
    return (v["val_dice"] + 0.5 * v["val_k2_f1"] * (CFG["classes"] > 1)
            + CFG["emb_score_w"] * v.get("val_emb_acc", 0.0))


def train(wells, dev, pseudo=None, pin=None):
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
        model.load_state_dict(torch.load(infer_weights(), map_location=dev))
        log(f"inference weights: {infer_weights()}")
        return model
    cuda = dev.type == "cuda"
    net = DDP(model, device_ids=[dev.index] if cuda else None)
    tr, va = wells[~wells.batch.isin(CFG["holdout"])], wells[wells.batch == "b12"]
    val = make_val(va, CFG["n_val_tiles"], CFG["seed"] + 1) if RANK == 0 else None
    log(f"train wells {len(tr)} (held out: {', '.join(CFG['holdout'])}), val tiles {CFG['n_val_tiles']} from b12, "
        f"{WORLD} ranks x batch {CFG['batch']}; pseudo-labelled test wells "
        f"{0 if pseudo is None else len(pseudo)} at draw share {CFG['pseudo_p']}; pseudo-instance test wells "
        f"{0 if pin is None else len(pin)} (half {CFG['pinst_half']}) at draw share {CFG['pinst_p']}")
    workers = CFG["train_workers"]

    def loader(attempt):
        return torch.utils.data.DataLoader(
            TileStream(tr, CFG["seed"] * 1000 + RANK * 100 + attempt + 37 * ATTEMPT, pseudo, pin),
            batch_size=CFG["batch"], collate_fn=collate, num_workers=workers, pin_memory=cuda,
            persistent_workers=workers > 0, prefetch_factor=4 if workers else None)

    restarts = 0
    dl = loader(restarts)
    fresh = [p for n, p in model.named_parameters() if n.startswith("segmentation_head.mid.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("segmentation_head.mid.")]
    groups = [dict(params=rest, lr_mult=1.0)] + ([dict(params=fresh, lr_mult=CFG["head_lr_mult"])] if fresh else [])
    opt = torch.optim.AdamW(groups, lr=CFG["lr"], weight_decay=CFG["wd"])
    scaler = torch.amp.GradScaler(enabled=cuda and CFG["amp_dtype"] == "fp16")   # bf16 needs no loss scaling
    best, rows, step, seen, elapsed0 = -1.0, [], 0, 0, 0.0
    if state is not None:
        opt.load_state_dict(state["opt"])
        scaler.load_state_dict(state["scaler"])
        best, rows, step, seen, elapsed0 = state["best"], state["rows"], state["step"], state["seen"], state["elapsed"]
    if CFG["guard"] and RANK == 0 and not os.path.exists(f"{OUT}/best.pt"):
        torch.save(model.state_dict(), f"{OUT}/best.pt")   # the starting weights, in case training yields nothing
    lr_scale, reloads, skipped = 1.0, 0, 0   # guard state
    nan_at = int(os.environ.get("ROGII_NAN_AT", CFG["test_nan_at"]))
    budget = CFG["train_hours"] * 3600
    stop_at = T0 + (CFG["session_hours"] - CFG["infer_reserve_hours"]) * 3600   # wall clock, for the whole session
    t_start = time.time() - elapsed0          # the schedule sees trained seconds, not restarts
    last_val = last_ckpt = time.time()
    seen0, t_run, wait = seen, time.time(), 0.0
    agg = np.zeros(6)
    clock = torch.zeros(2, device=dev)

    def checkpoint(done):
        if CFG["guard"] and not params_finite(model):   # never replace the last good state with a broken one
            log(f"guard: non-finite parameters at step {step}: resume.pt not written")
            return
        tmp = RESUME + ".tmp"
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), step=step,
                        seen=seen, elapsed=time.time() - t_start, best=best, rows=rows, done=done), tmp)
        os.replace(tmp, RESUME)

    def record(v, lr):
        nonlocal best
        rows.append(dict(step=step, minutes=(time.time() - t_start) / 60, lr=lr, **v, score=val_score(v),
                         tiles_per_s=(seen - seen0) / max(time.time() - t_run, 1e-9), attempt=ATTEMPT))
        pd.DataFrame(rows).to_csv(f"{OUT}/log.csv", index=False)
        if CFG["guard"] and not params_finite(model):
            log(f"guard: non-finite parameters at step {step}: last.pt / best.pt not written")
            return
        torch.save(model.state_dict(), f"{OUT}/last.pt")
        if val_score(v) > best:
            best = val_score(v)
            torch.save(model.state_dict(), f"{OUT}/best.pt")

    def show(v):
        emb = (f" | embedding: loss {v['val_emb_loss']:.4f}, nearest-mean acc {v['val_emb_acc']:.4f}"
               if "val_emb_acc" in v else "")
        return (f"dice@0.5 {v['val_dice']:.4f} bce {v['val_bce']:.4f} | 2+ curves: rec {v['val_k2_rec']:.3f} "
                f"prec {v['val_k2_prec']:.3f} F1 {v['val_k2_f1']:.3f} (share {v['val_k2_share']:.3f}), "
                f"count acc {v['val_k_acc']:.3f}{emb} | score {val_score(v):.4f} (best {best:.4f})")

    it = iter(dl)
    while True:
        t_fetch = time.time()
        try:
            img, fg, wt, ps, inst = next(it)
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
        if frac >= CFG["stop_frac"] or out_of_time:
            if out_of_time:
                log(f"stopping at {frac:.2f} of the budget: the session needs the rest for inference")
            break
        lr = (CFG["lr"] * lr_scale * min(1.0, (step + 1) / CFG["warmup_steps"])
              * max(0.01, 0.5 * (1 + math.cos(math.pi * frac))))
        for g in opt.param_groups:
            g["lr"] = lr * g.get("lr_mult", 1.0)
        x = img.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
        y = fg.to(dev, non_blocking=True).unsqueeze(1).float()   # curves per pixel; flips/nearest keep integers
        w = wt.to(dev, non_blocking=True).unsqueeze(1).float()
        ins = None if inst is None else inst.to(dev, non_blocking=True).unsqueeze(1).float()
        if ins is not None and CFG["paste_p"] > 0:
            x, y, w, ins = paste_curves(x, y, w, ins)
        x, y, w, ins = augment(x, y, w, ins)
        x = ((x - MEAN.to(dev)) / STD.to(dev)).contiguous(memory_format=torch.channels_last)
        loss, bce, dice, ce, em = loss_fn(forward(net, x), y, w, ps,
                                          None if inst is None else ins[:, 0].round().long())
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        gn = 0.0
        if CFG["clip_grad"] > 0 or CFG["guard"]:
            scaler.unscale_(opt)   # a no-op when the scaler is off (bf16, CPU)
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["clip_grad"] or float("inf")))
        if CFG["guard"] and not math.isfinite(gn):   # all-reduced gradients: every rank decides the same
            skipped += 1
            opt.zero_grad(set_to_none=True)
            scaler.update()   # fp16: backs the scale off, as a skipped scaler.step would
        else:
            scaler.step(opt)
            scaler.update()
        step += 1
        seen += len(img) * WORLD
        maybe_crash("train", step)
        if nan_at and step == nan_at and ATTEMPT == 0:   # test hook: the guard must recover from this
            with torch.no_grad():
                next(model.parameters()).fill_(float("nan"))
            log(f"test hook: a parameter poisoned at step {step}", all_ranks=True)
        if CFG["guard"] and step % CFG["guard_every"] == 0 and not params_finite(model):
            reloads += 1   # parameters are identical on every rank (DDP), so every rank takes this branch
            if reloads > CFG["guard_reloads"] or not os.path.exists(RESUME):
                log(f"guard: non-finite parameters at step {step} (reload {reloads}): training stops, inference "
                    f"uses best.pt", all_ranks=True)
                break
            st = torch.load(RESUME, map_location=dev, weights_only=False)
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            scaler.load_state_dict(st["scaler"])
            lr_scale *= 0.5
            log(f"guard: non-finite parameters at step {step}: reloaded resume.pt (step {st['step']}), LR x "
                f"{lr_scale:g}, reload {reloads} of {CFG['guard_reloads']}", all_ranks=True)
            del st
            agg[:] = 0
            continue
        agg += [loss.item(), bce.item(), dice.item(), ce.item(), float(em), gn]
        n_log = 1 if LOCAL else 100
        if step % n_log == 0:
            el = time.time() - t_run
            log(f"step {step} lr {lr:.2e} loss {agg[0] / n_log:.4f} (count ce {agg[3] / n_log:.4f}, "
                f"embedding {agg[4] / n_log:.4f}) tiles/s {(seen - seen0) / el:.1f} data-wait {100 * wait / el:.0f}%"
                + (f" grad-norm {agg[5] / n_log:.3g} skipped {skipped}" if CFG["guard"] or CFG["clip_grad"] > 0
                   else ""))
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
        log(f"training done: {step} steps, {seen} tiles, final {show(v)}"
            + (f" | guard: {skipped} steps skipped, {reloads} reloads" if CFG["guard"] else ""))
    dist.barrier()
    model.load_state_dict(torch.load(infer_weights(), map_location=dev))
    log(f"inference weights: {infer_weights()}")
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
        if f.startswith(("probs_", "cnt_", "emb_")) and f.endswith(".zip"):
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
    if dev.type == "cuda":
        torch.cuda.empty_cache()   # the blocks cached for training tiles / the last tag's widths (see oom_safe)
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
        k, z, zc, ze = 0, None, None, None
        while True:
            job = q.get()
            if job is None:
                break
            wid, prob, kmap, ev = job
            floor, png = encode(prob)
            stats["floors"][floor] = stats["floors"].get(floor, 0) + 1
            WRITTEN[0] += len(png)
            if z is None or os.path.getsize(z.filename) > CFG["zip_max_bytes"]:
                for old in (z, zc, ze):
                    if old:
                        old.close()
                z = zipfile.ZipFile(f"{OUT}/probs_{tag}_r{RANK}_a{ATTEMPT}_{k:02d}.zip", "w", zipfile.ZIP_STORED,
                                    allowZip64=True)
                zc = ze = None   # opened when first needed, with the same number as this probs zip
                kz = k
                k += 1
            if kmap is not None and zc is None:
                zc = zipfile.ZipFile(f"{OUT}/cnt_{tag}_r{RANK}_a{ATTEMPT}_{kz:02d}.zip", "w", zipfile.ZIP_STORED,
                                     allowZip64=True)
            if ev is not None and ze is None:
                ze = zipfile.ZipFile(f"{OUT}/emb_{tag}_r{RANK}_a{ATTEMPT}_{kz:02d}.zip", "w", zipfile.ZIP_STORED,
                                     allowZip64=True)
            if ev is not None:  # one row per run: y int32, x0, x1 int16 (inclusive), vals (n, E) uint8
                bio = io.BytesIO()
                np.savez_compressed(bio, y=ev[0], x0=ev[1], x1=ev[2], vals=ev[3])
                ze.writestr(f"{wid}.npz", bio.getvalue())
                WRITTEN[0] += bio.tell()
                stats["emb_bytes"] = stats.get("emb_bytes", 0) + bio.tell()
                stats["emb_px"] = stats.get("emb_px", 0) + len(ev[0])
            if kmap is not None:  # the count only where the written probability is non-zero: it compresses
                ok, cpng = cv2.imencode(".png", np.where(prob >= floor, kmap, 0).astype(np.uint8),
                                        [cv2.IMWRITE_PNG_COMPRESSION, 3])
                assert ok
                zc.writestr(f"{wid}.png", cpng.tobytes())
                WRITTEN[0] += len(cpng)
                stats["cnt_bytes"] = stats.get("cnt_bytes", 0) + len(cpng)
            z.writestr(f"{wid}.png", png.tobytes())   # last: a well in probs_ has its count and embedding too
            stats["bytes"] += len(png)
        for old in (z, zc, ze):
            if old:
                old.close()

    th = threading.Thread(target=writer, daemon=True)   # daemon: a crash of the main thread must end the process
    th.start()
    workers = CFG["infer_workers"]
    dl = torch.utils.data.DataLoader(WindowStream(items), batch_size=None, num_workers=workers,
                                     prefetch_factor=2 if workers else None)
    bufs, kbufs, ebufs, elast, pend, got = {}, {}, {}, {}, {}, {}
    t = time.time()
    C, E = CFG["classes"], CFG["emb_dim"]
    counts = C > 1

    def run(wid):
        if not pend[wid]:
            return
        H, W = bufs[wid].shape
        x = torch.stack([torch.as_tensor(p[1]) for p in pend[wid]])  # DataLoader turns arrays into tensors
        with torch.no_grad():
            out = oom_safe(lambda u: forward(model, to_input(u, dev)).float(), x, stats)
            prt = (torch.sigmoid(out[:, 0]) * 255).round().to(torch.uint8)
            pr = prt.cpu().numpy()
            kk = (out[:, 1:C].argmax(1) + 1).to(torch.uint8).cpu().numpy() if counts else None
        for i, ((r0, _), p) in enumerate(zip(pend[wid], pr)):
            a = r0 + ov // 2 if r0 > 0 else 0
            b = min(r0 + p.shape[0] - ov // 2 if r0 + p.shape[0] < H else H, H)
            bufs[wid][a:b] = p[a - r0: b - r0, :W]
            if counts:
                kbufs[wid][a:b] = kk[i][a - r0: b - r0, :W]
            if E:  # per run of P >= emb_floor/255 on every emb_every-th row: its mean embedding (one per run)
                a_e = max(a, elast[wid])   # the last window is shifted up to fit and overlaps: rows once only
                elast[wid] = max(elast[wid], b)
                rr = torch.arange(a_e - r0, b - r0, device=prt.device)
                rr = rr[(rr + r0) % CFG["emb_every"] == 0]
                if len(rr):
                    m = prt[i, rr, :W] >= CFG["emb_floor"]
                    z0 = torch.zeros_like(m[:, :1])
                    cut = torch.zeros_like(m)   # a new run starts at x (the pixel embedding jumps between x-1, x)
                    tau = CFG["emb_split_tau"]
                    if tau > 0 and W >= 4:
                        e = out[i, C:C + E][:, rr, :W]
                        D = torch.zeros(m.shape, device=m.device)
                        D[:, 2:W - 1] = (e[:, :, 3:W] - e[:, :, 0:W - 3]).norm(dim=0)   # |e[x+1] - e[x-2]|
                        inside = torch.zeros_like(m)
                        inside[:, 2:W - 1] = m[:, 0:W - 3] & m[:, 1:W - 2] & m[:, 2:W - 1] & m[:, 3:W]
                        Dl = torch.cat([torch.zeros_like(D[:, :1]), D[:, :-1]], 1)
                        Dr = torch.cat([D[:, 1:], torch.zeros_like(D[:, :1])], 1)
                        cut = inside & (D > tau) & (D >= Dl) & (D > Dr)
                        stats["emb_cuts"] = stats.get("emb_cuts", 0) + int(cut.sum())
                    sy, sx = torch.nonzero(m & (~torch.cat([z0, m[:, :-1]], 1) | cut), as_tuple=True)   # starts
                    ey, ex = torch.nonzero(m & (~torch.cat([m[:, 1:], z0], 1) | torch.cat([cut[:, 1:], z0], 1)),
                                           as_tuple=True)    # run ends (incl.)
                    cs = torch.cumsum(out[i, C:C + E][:, rr, :W] * m, dim=2)   # row-major: k-th start <-> k-th end
                    lo = torch.where((sx > 0).unsqueeze(0), cs[:, sy, (sx - 1).clamp(min=0)], torch.zeros_like(cs[:, sy, sx]))
                    mean = (cs[:, ey, ex] - lo) / (ex - sx + 1).float()
                    q = (mean * CFG["emb_q"] + 128).round()
                    stats["emb_clipped"] = stats.get("emb_clipped", 0) + int(((q < 1) | (q > 255)).sum())
                    stats["emb_vals"] = stats.get("emb_vals", 0) + q.numel()
                    q8 = q.clamp(1, 255).to(torch.uint8).T.contiguous()
                    ebufs[wid].append(((rr[sy] + r0).to(torch.int32).cpu().numpy(), sx.to(torch.int16).cpu().numpy(),
                                       ex.to(torch.int16).cpu().numpy(), q8.cpu().numpy()))
        pend[wid] = []

    for wid, nwin, H, W, r0, win in dl:
        if win is None:
            stats["failed"].append(wid)
            continue
        if wid not in bufs:
            bufs[wid], pend[wid], got[wid] = np.zeros((H, W), np.uint8), [], 0
            if counts:
                kbufs[wid] = np.zeros((H, W), np.uint8)
            if E:
                ebufs[wid], elast[wid] = [], 0
        pend[wid].append((r0, win))
        got[wid] += 1
        if len(pend[wid]) >= CFG["infer_batch"] or got[wid] == nwin:
            run(wid)
        if got[wid] == nwin:
            prob = bufs.pop(wid)
            stats["wells"] += 1
            stats["pixels"] += prob.size
            ev = None
            if E:
                parts = ebufs.pop(wid)
                elast.pop(wid)
                if WRITTEN[0] > budget * CFG["emb_budget_share"]:   # never let embeddings fill /kaggle/working
                    stats["emb_skipped"] = stats.get("emb_skipped", 0) + 1
                    parts = None
            if E and parts is not None:
                ev = (np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, np.int32),
                      np.concatenate([p[1] for p in parts]) if parts else np.zeros(0, np.int16),
                      np.concatenate([p[2] for p in parts]) if parts else np.zeros(0, np.int16),
                      np.concatenate([p[3] for p in parts]) if parts else np.zeros((0, E), np.uint8))
            q.put((wid, prob, kbufs.pop(wid) if counts else None, ev))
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
        f"{stats['bytes'] / 1e9:.2f} GB written, wells per floor {stats['floors']}"
        + (f", out-of-memory batches {stats['oom']} (halved {stats.get('oom_halved', 0)}, split in x "
           f"{stats.get('oom_xsplit', 0)})" if stats.get("oom") else ""), all_ranks=True)
    return stats


def spread(items, n):
    """n items spread over the size range (smallest, largest, between), for the smoke run."""
    if not n or n >= len(items):
        return items
    s = sorted(items, key=lambda t: os.path.getsize(t[1]))
    if LOCAL:  # CPU inference: the smallest only
        return s[:n]
    return [s[i] for i in np.linspace(0, len(s) - 1, n).astype(int)]


def full_items(tag):
    """The full frames of a train batch (tag b12full): <id>.tif in tars <tag>_*.tar under the input root, extracted
    once to /tmp/<tag>/ by rank 0 (a recovered job on a new box extracts again)."""
    import glob
    import tarfile
    d = f"/tmp/{tag}"
    if RANK == 0 and not os.path.isdir(d):
        tars = sorted(glob.glob(os.path.join(os.path.dirname(find(f"{tag}_0.tar")), f"{tag}_*.tar")))
        os.makedirs(d + ".part", exist_ok=True)
        for t in tars:
            with tarfile.open(t) as tf:
                tf.extractall(d + ".part")
        os.rename(d + ".part", d)
        log(f"{tag}: extracted {len(tars)} tars to {d}")
    while not os.path.isdir(d):
        time.sleep(5)
    items = [(os.path.splitext(f)[0], os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".tif")]
    assert items, f"no .tif in {d}"
    return items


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
    count_root = os.path.dirname(find("train_counts_b01")) if not INFER_ONLY else None
    cache = "/tmp/rogii_wells.pkl"
    if RANK == 0:
        wells = load_wells(train_root, count_root)
        wells.to_pickle(cache)
        log(f"wells {len(wells)}, modes {wells['mode'].value_counts().to_dict()}")
    dist.barrier()
    if RANK != 0:
        wells = pd.read_pickle(cache)
    if INFER_ONLY:
        path = find(CFG["weights"])
        sd = torch.load(path, map_location="cpu")
        if "segmentation_head.seg.0.weight" in sd:   # v7+: segmentation head + embedding head
            CFG["classes"] = int(sd["segmentation_head.seg.0.weight"].shape[0])
            CFG["emb_dim"] = int(sd["segmentation_head.emb.3.weight"].shape[0])
            if "segmentation_head.mid.0.weight" in sd:   # a WideHeads checkpoint
                CFG["emb_head"], CFG["emb_mid"] = "wide", int(sd["segmentation_head.mid.0.weight"].shape[0])
        else:
            CFG["classes"] = int(sd["segmentation_head.0.weight"].shape[0])
        model = make_model(False)
        model.load_state_dict(sd)
        model = model.to(dev).to(memory_format=torch.channels_last)
        log(f"loaded {path}")
    else:
        pseudo = load_pseudo(test_root) if CFG["pseudo_p"] > 0 else None
        if pseudo is not None:
            log(f"pseudo-labelled test wells: {len(pseudo)}, modes {pseudo['mode'].value_counts().to_dict()}")
        pin = load_pinst(CFG["pinst"], CFG["pinst_half"]) if CFG["pinst"] and CFG["pinst_p"] > 0 else None
        if pin is not None:
            log(f"pseudo-instance test wells ({CFG['pinst']}, half {CFG['pinst_half']}): {len(pin)}, modes "
                f"{pin['mode'].value_counts().to_dict()}")
        model = train(wells, dev, pseudo, pin)
    test = [(os.path.splitext(f)[0], os.path.join(test_root, d, f))
            for d in ("test_images_01", "test_images_02") for f in sorted(os.listdir(os.path.join(test_root, d)))]
    stats = dict(rank=RANK)
    for tag in CFG["infer_order"] or (*CFG["infer_batches"], "test"):
        items = (test if tag == "test" else full_items(tag) if tag.endswith("full")
                 else [(r.id, r.img) for r in wells[wells.batch == tag].itertuples()])
        stats[tag] = infer(model, by_size(spread(items, CFG["infer_limit"]))[RANK::WORLD], tag, dev)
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
        try:
            rank_main()
        except Exception:   # noqa: BLE001  never leave a dead rank hanging on a loader or writer thread
            import traceback
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
    else:
        launch()
