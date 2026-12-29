"""Learn joint changes to the two arms at a turn from images and older traces."""

import argparse
from pathlib import Path

import numpy as np
import torch

import flanks_net
import hinge_net as net
import unfold as u


def configure():
    net.N = len(u.MOVES)
    net.h.H, net.h.W, net.h.C = u.PATCH
    net.MIRROR = [
        np.flatnonzero((u.MOVES == [x, -y, z]).all(1))[0] for x, y, z in u.MOVES
    ]
    net.FAN = False
    net.model = flanks_net.model
    scale = (np.abs(u.MOVES) * [3.9, 11.0, 8.0]).sum(1).clip(min=3.0)
    net.RANGE = torch.tensor(scale, dtype=torch.float32).view(1, -1, 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--models", type=Path, nargs="+", required=True)
    p.add_argument(
        "--mode", choices=["fit", "replay", "reserve", "test"], default="fit"
    )
    p.add_argument("--fold", type=int, choices=[0, 1, 2], default=0)
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--batch", type=int, default=416)
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=200511)
    p.add_argument("--partition", type=int, default=200517)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--views", type=int, default=2, choices=[1, 2])
    p.set_defaults(fan=False, longer=False, terminals=False, scale=1)
    args = p.parse_args()
    configure()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.dest.mkdir(exist_ok=True, parents=True)
    net.predict(args, *(net.train(args) if args.mode == "fit" else net.load(args)))
