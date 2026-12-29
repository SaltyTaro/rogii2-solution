"""Separate long narrow curves from grid rules using continuity across rows."""

import argparse
import copy
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import upright
import wells as w
from panel_net import Up, Residual, conv


def context(a, b):
    return nn.Sequential(
        conv(a, b, 3, 2),
        Residual(b),
        nn.Conv2d(b, b, (3, 7), padding=(1, 3), bias=False),
        nn.BatchNorm2d(b),
        nn.SiLU(),
    )


class Upright(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.entry = nn.Sequential(conv(2 * (upright.C + 2), c), Residual(c))
        self.enc1 = context(c, 2 * c)
        self.enc2 = context(2 * c, 3 * c)
        self.enc3 = nn.Sequential(
            context(3 * c, 4 * c), Residual(4 * c), Residual(4 * c)
        )
        self.up2 = Up(4 * c, 3 * c)
        self.up1 = Up(3 * c, 2 * c)
        self.up0 = Up(2 * c, c)
        self.along = nn.Sequential(
            nn.Conv1d(2 * c, c, 5, padding=2, bias=False),
            nn.BatchNorm1d(c),
            nn.SiLU(),
            nn.Conv1d(c, 2 * c, 3, padding=1),
        )
        self.out = nn.Conv2d(c, 6, 1)

    def forward(self, x):
        n, r, b, _ = x.shape
        packed = x.reshape(n, r, b // 2, -1).permute(0, 3, 1, 2)
        a = self.entry(packed)
        v = self.enc1(a)
        k = self.enc2(v)
        y = self.up0(self.up1(self.up2(self.enc3(k), k), v), a)
        stats = torch.cat((y.mean(2), y.amax(2)), 1)
        gain, bias = self.along(stats).unsqueeze(2).chunk(2, 1)
        z = self.out(y * (1.0 + 0.7 * gain.tanh()) + bias)
        return z.permute(0, 2, 3, 1).reshape(n, r, b, 3)


def raw(x, meta):
    left, _, width, _, _, _, start, end = meta[:8]
    loc = (left + np.arange(int(width)) - start) / (end - start)
    border = np.minimum(loc, 1 - loc) * (end - start)
    coord = np.stack((loc, border / 42.0), 1).clip(0, 1)
    return np.concatenate(
        (x, np.broadcast_to((255 * coord).astype(np.uint8), (*x.shape[:2], 2))), -1
    )


def data(root, limit):
    pieces = []
    keys = []
    weight = []
    table = pd.read_csv(
        w.DATA / "kaggle_ds/train-zone/crops.csv", dtype={"id": str}
    ).set_index("id")
    for item in sorted(root.glob("*.npz"))[:limit]:
        with np.load(item) as d:
            tag = str(d["tag"])
            if tag not in {f"b{i:02d}" for i in range(1, 12)}:
                raise ValueError("Unexpected training file")
            k = item.stem
            keys.append(k)
            mode = table.at[k, "mode"]
            for i, row in enumerate(d["meta"]):
                x = raw(d[f"x{i}"], row)
                y = d[f"y{i}"]
                pieces.append((x, y))
                weight.append(
                    (3.6 if mode in ("P", "1", "L") else 1.0)
                    * (min(x.shape[1], 700) / 350) ** 0.25
                )
    return pieces, keys, np.cumsum(np.array(weight) / sum(weight))


def batches(pieces, cdf, a):
    rng = np.random.default_rng(a.seed)
    n, b, r = a.batch, a.span, a.rows
    while True:
        x = np.zeros((n, r, b, upright.C + 2), np.uint8)
        y = np.zeros((n, r, b, 4), np.uint8)
        for j, k in enumerate(np.searchsorted(cdf, rng.random(n))):
            im, lab = pieces[k]
            start = rng.integers(im.shape[0] - r + 1)
            wid = im.shape[1]
            off = rng.integers(min(0, wid - b) - 12, max(0, wid - b) + 13)
            m = max(0, -off)
            stop = min(b, wid - off)
            x[j, :, m:stop] = im[start : start + r, off + m : off + stop]
            y[j, :, m:stop] = lab[start : start + r, off + m : off + stop]
        x = torch.from_numpy(x)
        y = torch.from_numpy(y)
        if rng.random() < 0.5:
            x = x.flip(1)
            y = y.flip(1)
        if rng.random() < 0.5:
            x = x.flip(2)
            y = y.flip(2)
            x[..., -2] = 255 - x[..., -2]
        yield x, y


def normalize(x):
    return x.float().div_(127.5).sub_(1.0)


def loss(pred, y):
    lab = y.float() / 255.0
    target = lab[..., :3]
    weight = lab[..., 3]
    coef = pred.new_tensor([1.0, 0.57, 1.0])
    bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
    score = pred.sigmoid()
    joint = (score * target * weight[..., None]).sum((1, 2))
    scale = ((score + target) * weight[..., None]).sum((1, 2))
    dice = (2 * joint + 1.0) / (scale + 1.0)
    objective = (bce * weight[..., None] * coef).mean() - 0.012 * (dice * coef).mean()
    return objective, dice.mean(0)


def fit(a):
    torch.manual_seed(a.seed)
    model = Upright(a.width).to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, fused=True, weight_decay=0.017)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, total_steps=a.steps, pct_start=0.09
    )
    start = time.monotonic()
    pieces, names, cdf = data(a.root, a.limit)
    if not len(pieces):
        raise ValueError("No training data")
    print(
        f"{len(pieces)} tiles from {len(names)} wells in {time.monotonic() - start:.1f}s"
    )
    sampler = batches(pieces, cdf, a)
    stats = []
    for step in range(1, a.steps + 1):
        x, y = next(sampler)
        opt.zero_grad(set_to_none=True)
        err, dice = loss(model(normalize(x)), y)
        err.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        scheduler.step()
        with torch.no_grad():
            for p, z in zip(ema.state_dict().values(), model.state_dict().values()):
                if p.is_floating_point():
                    p.lerp_(z, max(0.009, 1 / step))
        stats.append((err.item(), *dice.detach().tolist()))
        if step in (1, 20, 100, a.steps) or step % 500 == 0:
            z = np.mean(stats, 0)
            if not np.isfinite(z).all():
                raise ValueError("Nonfinite objective")
            print(
                f"{step:5}/{a.steps} stats {z.round(4)} in {time.monotonic() - start:.1f}s"
            )
            stats.clear()
        if step % 2500 == 0 or step == a.steps:
            tmp = a.model.with_suffix(".tmp")
            torch.save(
                dict(
                    train=names,
                    state=ema.state_dict(),
                    width=a.width,
                    span=a.span,
                    rows=a.rows,
                    batch=a.batch,
                    steps=step,
                    threads=a.threads,
                    seed=a.seed,
                    lr=a.lr,
                ),
                tmp,
            )
            tmp.replace(a.model)


@torch.inference_mode()
def predict(model, arr, a):
    # Overlap neighbouring crops. Downweight predictions near artificial borders.
    rows, width = arr.shape[:2]
    h, b = a.rows, a.span
    nr = max(1, int(np.ceil((rows - h) / (h - 32))) + 1)
    nc = max(1, int(np.ceil((width - b) / (b - 56))) + 1)
    full = torch.zeros((max(h, rows), max(b, width), 3))
    count = torch.zeros_like(full[:, :, :1])

    def window(n, p):
        u = torch.arange(n, dtype=torch.float32) + 1
        return (torch.minimum(u, n + 1 - u) / p).clamp(0.05, 1)

    wgt = (window(h, 16)[:, None] * window(b, 32)[None, :])[..., None]
    x = torch.zeros((*full.shape[:2], arr.shape[-1]), dtype=torch.uint8)
    x[:rows, :width] = torch.from_numpy(arr)
    tiles = [
        (i, j)
        for i in np.linspace(0, len(full) - h, nr, dtype=int)
        for j in np.linspace(0, full.size(1) - b, nc, dtype=int)
    ]
    for start in range(0, len(tiles), a.batch):
        offsets = tiles[start : start + a.batch]
        block = normalize(torch.stack([x[i : i + h, j : j + b] for i, j in offsets]))
        p = model(block).sigmoid()
        if a.views == 2:
            y = block.flip((1, 2))
            y[..., -2].neg_()
            p = 0.5 * (p + model(y).sigmoid().flip((1, 2)))
        for (i, j), prob in zip(offsets, p):
            full[i : i + h, j : j + b] += prob * wgt
            count[i : i + h, j : j + b] += wgt
    z = (full / count)[:rows, :width]
    if not z.isfinite().all():
        raise ArithmeticError("Invalid probabilities")
    return (z * 255.0).round().byte().numpy()


def infer(a):
    start = time.monotonic()
    check = torch.load(a.model, map_location="cpu", weights_only=True)
    model = Upright(check["width"]).to(memory_format=torch.channels_last)
    model.load_state_dict(check["state"])
    model.eval()
    files = sorted(a.root.glob("*.npz"))[: a.limit]
    if set(p.stem for p in files) & set(check["train"]):
        raise ValueError("Overlapping wells")
    a.out.mkdir(parents=True, exist_ok=True)
    n = 0
    for j, p in enumerate(files, 1):
        if (a.out / p.name).is_file():
            continue
        with np.load(p) as d:
            m = d["meta"]
            scores = {}
            for i, row in enumerate(m):
                scores[f"p{i}"] = predict(model, raw(d[f"x{i}"], row), a)
            n += len(m)
            np.savez(a.out / p.name, meta=m, **scores)
        if j % 50 == 0 or j == len(files):
            print(f"{j} wells {n} tracks in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--batch", type=int, default=18)
    p.add_argument("--width", type=int, default=20)
    p.add_argument("--steps", type=int, default=21500)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--span", type=int, default=272)
    p.add_argument("--rows", type=int, default=80)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--seed", type=int, default=19594)
    p.add_argument("--views", type=int, choices=[1, 2], default=2)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.out:
        infer(args)
    else:
        fit(args)
