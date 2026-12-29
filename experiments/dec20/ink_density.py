"""Predict annotation density from the width, colour and spacing of ink columns."""

import argparse
from pathlib import Path
import time
from zlib import crc32

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from depth_columns import C, BLOCK
import wells as w

W = 256


def conv(ci, co, stride=1):
    return nn.Sequential(
        nn.Conv2d(ci, co, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(co),
        nn.SiLU(),
    )


class Inks(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = conv(C, 16)
        self.b = nn.Sequential(conv(16, 24, (1, 2)), conv(24, 24))
        self.c = nn.Sequential(conv(24, 40, 2), conv(40, 40))
        self.d = nn.Sequential(conv(40, 64, 2), conv(64, 64))
        self.e = nn.Sequential(conv(64, 80, (1, 2)), conv(80, 96), conv(96, 80))
        self.u = conv(80 + 64, 48)
        self.v = conv(48 + 40, 32)
        self.w = conv(32 + 24, 24)
        self.end = nn.Sequential(conv(24 + 16, 16), nn.Conv2d(16, 3, 1))

    def forward(self, x):
        def up(y, skip):
            return torch.cat(
                [F.interpolate(y, size=skip.shape[-2:], mode="nearest"), skip], 1
            )

        z = self.a(x.permute(0, 3, 1, 2).float() / 90.0)
        a = self.b(z)
        b = self.c(a)
        c = self.d(b)
        d = self.e(c)
        u = self.u(up(d, c))
        v = self.v(up(u, b))
        m = self.w(up(v, a))
        return self.end(up(m, z)).float().permute(0, 2, 3, 1) - 3.6


def loss(z, y):
    y = y.float() / 255.0
    mask = y[:, :, :, 0]
    truth = y[:, :, :, 1:]
    # Penalize spurious vertical bands even when predicting low probabilities.
    bce = F.binary_cross_entropy_with_logits(z, truth, reduction="none")
    bce = (bce * z.new_tensor([1.0, 1.0, 0.35])).sum(3)
    error = ((z[:, :, :, 1].sigmoid() - truth[:, :, :, 1]) * mask).sum(2)
    return (bce * mask).sum() / (1.0 + mask.sum()) * 8.0 + 0.012 * F.smooth_l1_loss(
        error, torch.zeros_like(error)
    )


def load(path):
    roster = pd.read_csv(
        w.DATA / "kaggle_ds/train-zone/crops.csv", dtype=str
    ).set_index("id")
    keys = []
    bank = []
    for file in sorted(path.glob("????????.npz")):
        key = file.stem
        if roster.loc[key, "batch"] not in {f"b{i:02d}" for i in range(1, 12)}:
            raise ValueError(f"Unexpected fit data for {key}")
        with np.load(file) as f:
            array = f["x"]
        if array.ndim != 4 or array.shape[-1] != C + 4:
            raise ValueError(file)
        for q in array:
            x = np.flatnonzero(q[:, :, C].max(0) > 0)
            if len(x) < 40:
                continue
            # Select horizontal crops with a substantial labelled portion.
            lo = max(0, min(q.shape[1] - W, int(x.min()) - W // 2))
            hi = max(0, min(q.shape[1] - W, int(x.max()) - W // 2))
            bank.append((q, lo, max(lo, hi)))
            keys.append(key)
    return bank, np.asarray(keys)


def batch(bank, idx, rng, aug):
    v = np.zeros((len(idx), BLOCK, W, C + 4), np.uint8)
    for i, k in enumerate(idx):
        a, lft, rgt = bank[k]
        j = rng.integers(lft, rgt + 1)
        v[i, :, : min(a.shape[1], W)] = a[:, j : j + W]
    if aug:
        if rng.random() < 0.5:
            v = v[:, ::-1]
        if rng.random() < 0.5:
            v = v[:, :, ::-1]
    return torch.from_numpy(v[:, :, :, :C].copy()), torch.from_numpy(
        v[:, :, :, C:].copy()
    )


@torch.no_grad()
def evaluate(net, bank, va, args):
    net.eval()
    rng = np.random.default_rng(200248)
    metrics = np.zeros(4)
    vals = []
    for idx in np.array_split(va, max(1, int(np.ceil(len(va) / args.batch)))):
        x, y = batch(bank, idx, rng, False)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=args.bf16):
            z = net(x)
        vals.append(loss(z, y).item())
        valid = y[:, :, :, 0] > 0
        truth = (y[:, :, :, 2] > 175) & valid
        hit = (z[:, :, :, 1] > 0.45) & valid
        metrics += np.array(
            [
                hit.sum().item(),
                truth.sum().item(),
                (truth & hit).sum().item(),
                valid.sum().item(),
            ]
        )
    return np.r_[
        np.mean(vals), metrics[2] / max(1, metrics[0]), metrics[2] / max(1, metrics[1])
    ]


def fit(args):
    t = time.monotonic()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed + 1)
    bank, keys = load(args.source)
    mask = np.array([crc32(k.encode()) % 17 == 3 for k in keys])
    tr, va = np.flatnonzero(~mask), np.flatnonzero(mask)
    if len(tr) < args.batch or not len(va):
        raise ValueError("Insufficient training or validation wells")
    net = Inks().to(memory_format=torch.channels_last)
    print(
        len(tr),
        len(va),
        "blocks in",
        np.unique(keys).size,
        "wells",
        round(time.monotonic() - t, 2),
        "s",
    )
    optim = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim,
        max_lr=0.003,
        total_steps=args.steps,
        pct_start=0.12,
        div_factor=8,
        final_div_factor=15,
    )
    stats = []
    net.train()
    for i in range(1, args.steps + 1):
        idx = rng.choice(tr, args.batch)
        x, y = batch(bank, idx, rng, True)
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=args.bf16):
            z = net(x)
        obj = loss(z, y)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0, error_if_nonfinite=True)
        optim.step()
        sched.step()
        stats.append(obj.item())
        if i in (10, 40) or i % 100 == 0:
            print(
                f"{i} train {np.mean(stats[-100:]):.5f} in {time.monotonic() - t:.1f}s"
            )
        if i % 500 == 0 or i == args.steps:
            score = evaluate(net, bank, va, args)
            print(f"valid {score.round(5)}")
            if not np.isfinite(score).all():
                raise ValueError("Non-finite validation")
            temp = args.model.with_suffix(".tmp")
            torch.save(
                dict(wells=sorted(set(keys.tolist())), model=net.state_dict(), step=i),
                temp,
            )
            temp.replace(args.model)
            net.train()


@torch.no_grad()
def infer(args):
    t = time.monotonic()
    model = torch.load(args.model, weights_only=True, map_location="cpu")
    train = set(model["wells"])
    net = Inks().to(memory_format=torch.channels_last)
    net.load_state_dict(model["model"])
    net.eval()
    args.out.mkdir(exist_ok=True, parents=True)
    files = sorted(args.source.glob("????????.npz"))
    for j, file in enumerate(files, 1):
        if file.stem in train:
            raise ValueError("Training and inference overlap")
        with np.load(file) as a:
            x = torch.from_numpy(a["x"])[None]
        h, wid = x.shape[1:3]
        x = F.pad(x, (0, 0, 0, -wid % 16, 0, -h % 4))
        votes = []
        for dims in ((), (2,), (1,), (1, 2))[: args.views]:
            z = x.flip(dims) if dims else x
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=args.bf16):
                p = net(z).sigmoid()
            votes.append(p.flip(dims) if dims else p)
        avg = torch.stack(votes).mean(0)[0, :h, :wid]
        if not torch.isfinite(avg).all():
            raise ValueError(file)
        np.save(args.out / (file.stem + ".npy"), avg.numpy().astype("f2"))
        if j % 100 == 0 or j == len(files):
            print(f"{j} of {len(files)} in {time.monotonic() - t:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, default=200241)
    p.add_argument("--views", type=int, choices=[1, 2, 4], default=4)
    p.add_argument("--threads", type=int, default=18)
    p.add_argument("--steps", type=int, default=4400)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--bf16", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if args.out:
        infer(args)
    else:
        fit(args)
