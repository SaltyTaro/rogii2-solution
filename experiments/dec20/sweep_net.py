"""Predict the cost and benefit of shortening a horizontal reversal."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import hinge_net as train
import sweep as sw
from sides_net import layer

COUNT = len(sw.DIST)
FEATURES = 16 + COUNT * 6
SPAN = torch.tensor(3.8 * sw.DIST, dtype=torch.float32)[None, :, None]


class Detector(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.patch = nn.Sequential(
            layer(4 * sw.CHANNEL, c),
            layer(c, c),
            layer(c, c * 2, stride=(2, 2)),
            layer(c * 2, c * 2),
            layer(c * 2, 12, k=(1, 1)),
            nn.Flatten(),
        )
        self.extra = nn.Sequential(
            nn.BatchNorm1d(FEATURES), nn.Linear(FEATURES, 96), nn.SiLU()
        )
        self.head = nn.Sequential(
            nn.Linear(12 * 3 * 4 + 96, 160),
            nn.BatchNorm1d(160),
            nn.SiLU(),
            nn.Linear(160, 112),
            nn.SiLU(),
            nn.Linear(112, 6 * COUNT),
        )
        nn.init.constant_(self.head[-1].bias, -3.2)

    def forward(self, x, meta):
        x = (
            x.reshape(len(x), 6, 2, 8, 2 * sw.CHANNEL)
            .transpose(2, 3)
            .reshape(len(x), 6, 8, 4 * sw.CHANNEL)
        )
        y = self.patch(x.permute(0, 3, 1, 2))
        q = torch.cat([y, self.extra(meta.float())], 1)
        out = self.head(q).reshape(len(q), COUNT, 6)
        return F.pad(out, (0, 0, 1, 0))


def model(width):
    return Detector(width).to(memory_format=torch.channels_last)


def trainset(root, keys):
    bundle = []
    for k in keys:
        with np.load(root / (k + ".npz")) as d:
            valid = d["valid"]
            take = valid.any(1)
            if not take.any():
                continue
            x = d["x"][take]
            m = d["meta"][take]
            t = np.concatenate([d["target"][take], valid[take, :, None]], 2)
            bundle.append((x, m, t))
    return [torch.from_numpy(np.concatenate(group)) for group in zip(*bundle)]


def flip(x, m):
    a = m.clone()
    a[:, 1].neg_()
    a[:, 8:16] = m[:, 8:16].reshape(-1, 2, 2, 2).flip(2).reshape(-1, 8)
    a[:, 16:] = (
        m[:, 16:].reshape(-1, COUNT, 6)[:, :, [0, 2, 1, 4, 3, 5]].reshape(-1, 6 * COUNT)
    )
    pic = x.flip(1).roll(1, 1)
    pic[:, 0] = pic[:, 1]
    return pic, a


def loss(pred, t):
    y = t.float()
    valid = y[:, :, 2:3]
    xy = y[:, :, :2]
    z = xy.sum(2, keepdim=True)
    target = torch.cat(
        [
            xy.clamp_min(0) / SPAN,
            (-xy).clamp_min(0) / SPAN,
            (z >= 0.25).float(),
            (z <= -0.25).float(),
        ],
        2,
    )
    err = F.binary_cross_entropy_with_logits(
        pred[:, 1:], target.clamp_max(1.0), reduction="none"
    )
    return (
        err * err.new_tensor([1.15, 1.0, 1.15, 1.0, 0.22, 0.16]) * valid
    ).sum() / valid.sum().clamp_min(1.0)


def setup():
    train.N = COUNT + 1
    train.RANGE = torch.cat([torch.ones((1, 1, 1)), SPAN], 1)
    train.MIRROR = list(range(COUNT))
    train.model = model
    train.trainset = trainset
    train.flip = flip
    train.objective = loss


def infer(a, models, keys):
    import time

    t = time.monotonic()
    n = 0
    with torch.inference_mode():
        for j, k in enumerate(keys):
            with np.load(a.root / (k + ".npz")) as d:
                x = torch.from_numpy(d["x"])
                m = torch.from_numpy(d["meta"])
                if a.tables:
                    np.savez(a.tables / (k + ".npz"), table=d["table"])
            out = torch.zeros((len(x), COUNT, 6))
            for start in range(0, len(x), a.batch):
                ix = slice(start, start + a.batch)
                pic = x[ix].float() / 127.5 - 1.0
                meta = m[ix]
                for v in range(a.views):
                    img, stat = flip(pic, meta) if v else (pic, meta)
                    for net in models:
                        out[ix] += net(img, stat)[:, 1:].sigmoid()
            out /= len(models) * a.views
            out[:, :, :4] *= SPAN
            if not out.isfinite().all():
                raise ArithmeticError("Bad sweep prediction")
            np.save(a.dest / (k + ".npy"), out.half().numpy())
            n += len(x)
            if j % 70 == 69 or j + 1 == len(keys):
                print(
                    f"{j + 1} wells, {n} reversals read in {time.monotonic() - t:.1f}s"
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--models", type=Path, nargs="+", required=True)
    p.add_argument("--tables", type=Path)
    p.add_argument(
        "--mode", choices=["fit", "replay", "reserve", "test"], default="fit"
    )
    p.add_argument("--fold", type=int, choices=[0, 1, 2], default=0)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--seed", type=int, default=200718)
    p.add_argument("--partition", type=int, default=200758)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--views", type=int, default=2, choices=[1, 2])
    p.set_defaults(fan=False, longer=False, terminals=False, scale=1)
    a = p.parse_args()
    setup()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    a.dest.mkdir(exist_ok=True, parents=True)
    if a.tables:
        a.tables.mkdir(exist_ok=True, parents=True)
    infer(a, *(train.train(a) if a.mode == "fit" else train.load(a)))
