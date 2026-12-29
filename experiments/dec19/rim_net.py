"""Classify a scale transition from two aligned patches of the printed log."""

import argparse
import copy
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


def conv(a, b, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, s, k // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branch = nn.Sequential(
            conv(channels, channels),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.branch[-1].weight, 0.4)

    def forward(self, x):
        return F.silu(x + self.branch(x))


def model():
    return nn.Sequential(
        conv(8, 24, 3, 2),
        conv(24, 24),
        conv(24, 36, 3, 2),
        Residual(36),
        conv(36, 60, 3, 2),
        Residual(60),
        Residual(60),
        conv(60, 80, 3, 2),
        Residual(80),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Dropout(0.12),
        nn.Linear(80, 1),
    ).to(memory_format=torch.channels_last)


def data(root):
    paths = sorted(root.glob("*.npz"))
    pieces, labels = [], []
    for k in paths:
        with np.load(k) as z:
            pieces.append(z["data"])
            labels.append(z["meta"][:, 3])
    X = torch.from_numpy(np.concatenate(pieces))
    Y = torch.from_numpy(np.concatenate(labels))
    return X, Y


def features(x, fx, fy, dy=0, h1=0, h2=0):
    # Include evidence relative to the typical ink density of each column.
    z = 1.0 - x.float() / 255.0
    if fy:
        z = z.flip(1)
    if fx:
        z = z.flip(2).roll(3, 3)
    if dy:
        z = z.roll(dy, 1)
    if h1 or h2:
        z = torch.cat([z[..., :3].roll(h1, 2), z[..., 3:].roll(h2, 2)], 3)
    gray = z.view(*z.shape[:-1], 2, 3).mean(-1)
    diff = gray - gray.mean(1, keepdim=True)
    return torch.cat([2.5 * z - 0.55, 3.2 * diff], -1).permute(0, 3, 1, 2)


def train(a):
    t = time.monotonic()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed + 1)
    x, y = data(a.root)
    y = y.float().view(-1, 1)
    if not ((y == 1) | (y == 0)).all():
        raise ValueError("Invalid training target")
    print(f"{len(y):,} examples, {y.mean().item():.4f} positive")
    net = model()
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.018, fused=True)
    per = (len(y) + a.batch - 1) // a.batch
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.003, epochs=a.epochs, steps_per_epoch=per, pct_start=0.10
    )
    n = 0
    for epoch in range(a.epochs):
        losses = []
        for ids in torch.randperm(len(y)).split(a.batch):
            xi = x.index_select(0, ids)
            yi = y.index_select(0, ids)
            fx, fy = rng.random(2) < 0.5
            dy, h1, h2 = rng.integers(-1, 2, size=3)
            xb = features(xi, fx, fy, int(dy), int(h1), int(h2))
            if rng.random() < 0.5:
                xb = xb * rng.uniform(0.8, 1.12) + rng.uniform(-0.10, 0.10)
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(net(xb), yi)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
            opt.step()
            sch.step()
            n += 1
            with torch.no_grad():
                for m, v in zip(ema.state_dict().values(), net.state_dict().values()):
                    if m.is_floating_point():
                        m.lerp_(v, max(0.013, 1 / n))
            losses.append(loss.item())
            if n in (1, 50, 200):
                print(
                    f"Step {n}/{per} {np.mean(losses):.5f} {time.monotonic() - t:.1f}s"
                )
        if not np.isfinite(losses).all():
            raise ArithmeticError("Training diverged")
        print(f"Epoch {epoch + 1} {np.mean(losses):.5f} {time.monotonic() - t:.1f}s")
        temp = a.model.with_suffix(".pt.tmp")
        torch.save(
            dict(
                state=ema.state_dict(),
                epoch=epoch + 1,
                batch=a.batch,
                threads=a.threads,
                seed=a.seed,
            ),
            temp,
        )
        temp.replace(a.model)


@torch.inference_mode()
def classify(a):
    t = time.monotonic()
    net = model()
    weights = torch.load(a.model, map_location="cpu", weights_only=True)
    net.load_state_dict(weights["state"])
    net.eval()
    x, index = data(a.root)
    index = index.long().numpy()
    if not np.array_equal(np.sort(index), np.arange(len(index))):
        raise ValueError("Unexpected order or missing rows")
    out = []
    for xi in x.split(a.batch):
        probs = []
        for fx, fy in [(False, False), (True, True), (True, False), (False, True)]:
            probs.append(net(features(xi, fx, fy)).sigmoid().flatten())
        out.append(torch.stack(probs, dim=1))
    y = torch.cat(out).numpy()[index.argsort()]
    df = pd.DataFrame(dict(rim=y.mean(1), sd=y.std(1)))
    df.to_parquet(a.pred, index=False)
    print(f"{len(df)} rows, epoch {weights['epoch']}, {time.monotonic() - t:.1f}s")
    print(df.describe().round(4))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--pred", type=Path)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=19100)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.pred:
        classify(args)
    else:
        train(args)
