"""Predict the change in both directions of coverage at each turning point."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

import flanks
import hinge_net as net


class FlankModel(net.Model):
    def __init__(self, width):
        super().__init__(width)
        h, w, _ = flanks.PATCH
        self.head[0] = nn.Linear(32 * (h // 8) * (w // 8) + 3 * width + 48, 224)


def model(width):
    return FlankModel(width).to(memory_format=torch.channels_last)


def configure():
    net.N = len(flanks.MOVES)
    net.h.H, net.h.W, net.h.C = flanks.PATCH
    net.MIRROR = list(range(net.N))
    net.FAN = False
    net.model = model
    net.RANGE = torch.tensor(
        np.abs(flanks.MOVES).clip(0.8) * 4.15, dtype=torch.float32
    ).view(1, -1, 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--models", type=Path, nargs="+", required=True)
    p.add_argument(
        "--mode", choices=["fit", "replay", "reserve", "test"], default="fit"
    )
    p.add_argument("--fold", type=int, choices=[0, 1, 2], default=0)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--epochs", type=int, default=9)
    p.add_argument("--seed", type=int, default=200213)
    p.add_argument("--partition", type=int, default=200211)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--views", type=int, default=2, choices=[1, 2])
    p.set_defaults(fan=False, longer=False, terminals=False, scale=1)
    args = p.parse_args()
    configure()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.dest.mkdir(exist_ok=True, parents=True)
    net.predict(args, *(net.train(args) if args.mode == "fit" else net.load(args)))
