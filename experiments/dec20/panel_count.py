"""Predict the number and spatial density of annotated pens from the print alone."""

import argparse
from pathlib import Path
import time
from zlib import crc32

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from read_panels import W, H, C, CAP

K = 10


def block(x, y, s=1, k=3):
    return nn.Sequential(
        nn.Conv2d(x, y, k, stride=s, padding=(k - 1) // 2, bias=False),
        nn.BatchNorm2d(y),
        nn.SiLU(),
    )


class Count(nn.Module):
    def __init__(self):
        super().__init__()
        self.s1 = nn.Sequential(block(8, 16, 2, 4), block(16, 24, 2, 4), block(24, 32))
        self.s2 = nn.Sequential(block(32, 48, 2), block(48, 48))
        self.s3 = nn.Sequential(
            block(48, 64, 2), block(64, 64), block(64, 80, 2), block(80, 96)
        )
        self.fuse = nn.Sequential(
            block(80, 32), nn.Conv2d(32, 4, 1), nn.PixelShuffle(2)
        )
        self.spatial = nn.Sequential(nn.Conv2d(96, 96, 1), nn.SiLU())
        self.final = nn.Sequential(
            nn.Linear(96 * 3 + 1, 112),
            nn.BatchNorm1d(112),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(112, 2 * K),
        )

    def forward(self, x, wide):
        x = x.permute(0, 3, 1, 2).float()
        x = (
            x
            * x.new_tensor(
                [1 / 78.0, 1 / 78.0, 1 / 78.0, 1 / 170.0, 1 / 170.0, 1 / 170.0]
            )[None, :, None, None]
        )
        u = torch.linspace(-1.0, 1.0, W, dtype=x.dtype, device=x.device)
        a = wide[:, None, None, None].expand(-1, 1, H, W)
        b = u[None, None, None, :].expand(len(x), 1, H, W)
        v = torch.cat([x, a, b], 1).contiguous(memory_format=torch.channels_last)
        y = self.s1(v)
        w = self.s2(y)
        im = self.fuse(
            torch.cat([y, F.interpolate(w, size=y.shape[-2:], mode="nearest")], 1)
        )
        density = F.softplus(im.float().squeeze(1) - 3.5)
        z = self.spatial(self.s3(w))
        both = torch.cat(
            [
                z.mean((2, 3)),
                z.amax((2, 3)),
                z.amax(2).mean(2),
                (density.sum(2).mean(1, keepdim=True) - 2.0) * 0.5,
            ],
            dim=1,
        )
        return self.final(both).float().reshape(len(x), 2, K), density


def target(labels):
    # Average over four depths. A pen contributes unit total mass where present.
    b = len(labels)
    y = labels.int().transpose(1, 2)
    ok = y >= 0
    flat = y.long().clamp(min=0) // 16
    hist = torch.zeros(b, H * 2, W // 2)
    hist.scatter_add_(2, flat, ok.float())
    return hist.reshape(b, H // 2, 4, W // 2).mean(2)


def objective(z, d, c, g):
    count = F.cross_entropy(z.flatten(0, 1), c.flatten(), label_smoothing=0.004)
    diff = (
        z.softmax(2).cumsum(2)
        - (torch.arange(K)[None, None, :] >= c[:, :, None]).float()
    )
    ordinal = (diff**2).sum(2).mean()
    poiss = (d - g * torch.log(d + 1.0e-6)).sum(2).mean()
    row = F.smooth_l1_loss(d.sum(2), g.sum(2), beta=0.3)
    profile = F.smooth_l1_loss(d.sum(2).mean(1), g.sum(2).mean(1), beta=0.3)
    return count + 0.21 * ordinal + 0.154 * poiss + 0.15 * row + 0.38 * profile


def data(path, training):
    t = time.monotonic()
    m = pd.read_parquet(path / "panels.parquet")
    if training and not set(m.batch).issubset({f"b{i:02d}" for i in range(1, 12)}):
        raise ValueError("Expected original training wells")
    x = np.empty((len(m), H, W, C), np.uint8)
    if training:
        y = np.empty((len(m), CAP, 2 * H), np.int16)
    for key, g in m.groupby("id", sort=False):
        with np.load(path / (key + ".npz")) as a:
            idx = g.index
            if idx[-1] - idx[0] + 1 != len(idx):
                raise ValueError(key)
            x[idx[0] : idx[-1] + 1] = a["x"]
            if training:
                y[idx[0] : idx[-1] + 1] = a["y"]
    print(
        f"Loaded {len(m)} intervals from {m.id.nunique()} wells in {time.monotonic() - t:.1f}s"
    )
    wide = torch.tensor(np.log((m.r - m.l).values / 400), dtype=torch.float32)
    labels = torch.tensor(m[["count", "visible"]].to_numpy(), dtype=torch.long).clamp(
        0, K - 1
    )
    return (
        m,
        torch.from_numpy(x),
        wide,
        labels,
        torch.from_numpy(y) if training else None,
    )


@torch.no_grad()
def evaluate(net, state, ix, a, save=False):
    _, x, wide, labels, y = state
    net.eval()
    out = []
    dens = []
    metrics = []
    for b in range(0, len(ix), a.batch):
        rows = ix[b : b + a.batch]
        v = x[rows]
        z = wide[rows]
        yp = 0.0
        dp = 0.0
        for t in range(a.views if save else 1):
            dims = [i + 1 for i in range(2) if t & (1 << i)]
            inp = v.flip(dims) if dims else v
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=a.bf16):
                logit, field = net(inp, z)
            yp = yp + logit.softmax(2)
            dp = dp + (field.flip(dims) if dims else field)
        yp = yp / (a.views if save else 1)
        dp = dp / (a.views if save else 1)
        out.append(yp.numpy())
        if save:
            dens.append(dp.numpy().astype(np.float16))
        else:
            tgt = target(y[rows])
            metrics.append(
                torch.stack(
                    [
                        abs(dp.sum(2).mean(1) - tgt.sum(2).mean(1)),
                        torch.abs(dp - tgt).sum(2).mean(1),
                    ],
                    dim=1,
                ).numpy()
            )
    out = np.concatenate(out)
    if save:
        return out, np.concatenate(dens)
    lab = labels[ix].numpy()
    acc = np.mean(out.argmax(2) == lab, 0)
    score = np.mean(np.log(np.take_along_axis(out, lab[:, :, None], axis=2) + 1.0e-8))
    return np.r_[acc, score, np.concatenate(metrics).mean(0)]


def train(a, held_out=None):
    t = time.monotonic()
    torch.manual_seed(200970)
    rng = np.random.default_rng(200971)
    state = data(a.source, True)
    m, x, w, labels, y = state
    if held_out is None:
        valid = m.id.map(lambda k: crc32(k.encode()) % 16 == 3).values
    else:
        valid = m.id.isin(held_out).values
        if not valid.any() or valid.all() or set(m.id[valid]) != set(held_out):
            raise ValueError("Incomplete validation split")
    tr = np.flatnonzero(~valid)
    va = np.flatnonzero(valid)
    net = Count().to(memory_format=torch.channels_last)
    print(len(tr), len(va), "train and validation")
    optim = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.011)
    steps = len(tr) // a.batch if not a.steps else a.steps
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim,
        max_lr=0.003,
        total_steps=steps * a.epochs,
        pct_start=0.12,
        div_factor=8.0,
        final_div_factor=18.0,
    )
    for epoch in range(a.epochs):
        net.train()
        order = rng.permutation(tr)
        losses = []
        for i in range(steps):
            idx = order[i * a.batch : (i + 1) * a.batch]
            v = x[idx]
            g = target(y[idx])
            dims = [j for j in (1, 2) if rng.random() < 0.5]
            if dims:
                v = v.flip(dims)
                g = g.flip(dims)
            z = w[idx] + torch.randn(len(idx)) * 0.07
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=a.bf16):
                yp, dp = net(v, z)
            loss = objective(yp, dp, labels[idx], g)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
            optim.step()
            sched.step()
            losses.append(loss.item())
            if (i + 1) % 250 == 0 or (epoch == 0 and i in (9, 49)):
                print(
                    f"{epoch + 1} {i + 1}/{steps} {np.mean(losses[-150:]):.5f} {time.monotonic() - t:.1f}s"
                )
        perf = evaluate(net, state, va, a)
        print(
            f"Epoch {epoch + 1} {np.mean(losses):.5f} valid {np.round(perf, 5)} {time.monotonic() - t:.1f}s"
        )
        if not np.isfinite(perf).all():
            raise ValueError("Non-finite predictions")
        tmp = a.model.with_suffix(".tmp")
        torch.save(
            {
                "model": net.state_dict(),
                "wells": sorted(m.id.unique()),
                "epoch": epoch + 1,
            },
            tmp,
        )
        tmp.replace(a.model)
    return net, state, va


def infer(a):
    t = time.monotonic()
    state = data(a.source, False)
    m = state[0]
    val = torch.load(a.model, map_location="cpu", weights_only=True)
    if set(val["wells"]) & set(m.id):
        raise ValueError("Overlapping training wells")
    net = Count().to(memory_format=torch.channels_last)
    net.load_state_dict(val["model"])
    p, d = evaluate(net, state, np.arange(len(m)), a, True)
    if not np.isfinite(p).all() or not np.isfinite(d).all():
        raise ValueError("Non-finite inference")
    m = m.drop(columns=["count", "visible", "mass"])
    pred = {
        f"{name}{j}": p[:, i, j] for i, name in enumerate(["n", "v"]) for j in range(K)
    }
    m = pd.concat([m, pd.DataFrame(pred)], axis=1)
    m["expected"] = d.astype(np.float32).sum(2).mean(1)
    m.to_parquet(a.out.with_suffix(".parquet"), index=False)
    np.save(a.out.with_suffix(".npy"), d)
    print(f"Epoch {val['epoch']} inference in {time.monotonic() - t:.1f}s")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--batch", type=int, default=92)
    p.add_argument("--views", type=int, choices=(1, 2, 4), default=4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--steps", type=int)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if a.out:
        infer(a)
    else:
        train(a)


if __name__ == "__main__":
    main()
