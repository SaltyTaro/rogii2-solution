"""Estimate the edge of each stroke and the pixels a longer arm could recover."""

import argparse
import copy
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import torch
from torch import nn
from torch.nn import functional as F

import apices as a
import wells as w


def layer(c, d, step=1, k=3, p=1):
    return nn.Sequential(
        nn.Conv2d(c, d, k, step, padding=p, bias=False), nn.BatchNorm2d(d), nn.SiLU()
    )


class Network(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        c = width
        self.stem = nn.Sequential(
            layer(a.C, c, 2),
            layer(c, c),
            layer(c, 2 * c, (2, 1)),
            layer(2 * c, 2 * c),
            layer(2 * c, 3 * c, (2, 1)),
            layer(3 * c, 4 * c, 1, 3, (0, 1)),
        )
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(4 * c, 2 * c, 1), nn.SiLU()
        )
        self.head = nn.Sequential(
            layer(6 * c + 2, 4 * c, k=(1, 5), p=(0, 2)),
            layer(4 * c, 4 * c, k=(1, 5), p=(0, 2)),
            nn.Conv2d(4 * c, 8, 1),
        )
        x = 2.0 * torch.arange(a.WIDTH // 2) + 0.5 - a.X0
        loc = torch.stack([x / 20.0, x.sign()]).view(1, 2, 1, -1)
        self.register_buffer("location", loc)

    def forward(self, pixels):
        b = len(pixels)
        x = self.stem(pixels.float().div_(127.5).sub_(1.0).permute(0, 3, 1, 2))
        v = torch.cat(
            [
                x,
                self.pool(x).expand(-1, -1, 1, x.shape[-1]),
                self.location.expand(b, -1, -1, -1),
            ],
            1,
        )
        logit = self.head(v).reshape(b, 4, 2, -1).transpose(2, 3).reshape(b, 4, a.WIDTH)
        return logit[..., a.X0 + a.LEFT : a.X0 + a.RIGHT]


def objective(p, t):
    # Hit probability across the stroke, additional recall, all potential
    # crossings and distance to the partner enter as separate targets.
    loss = F.binary_cross_entropy_with_logits(p, t.float() / 254.0, reduction="none")
    # The region closest to the tip is used the most in application.
    weight = torch.exp(-torch.abs(torch.arange(a.LEFT, a.RIGHT) + 0.5) / 15.0) + 0.18
    channels = torch.tensor([1.0, 1.6, 0.40, 0.44])
    return (loss * weight * channels[None, :, None]).mean()


def load(folder, keys):
    indices = {}
    for key in keys:
        lab = np.load(folder / key / "labels.npy", mmap_mode="r")
        indices[key] = np.flatnonzero(lab[:, 0, 0] != 255)
    n = sum(map(len, indices.values()))
    x = np.empty((n, a.H, a.WIDTH, a.C), np.uint8)
    y = np.empty((n, 4, a.N), np.uint8)
    i = 0
    for k, v in indices.items():
        j = i + len(v)
        x[i:j] = np.load(folder / k / "pixels.npy", mmap_mode="r")[v]
        y[i:j] = np.load(folder / k / "labels.npy")[v]
        i = j
    return torch.from_numpy(x), torch.from_numpy(y)


def fit(args):
    seed = args.seed + args.fold
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    t = time.monotonic()
    roster = w.roster(
        pd.Index(sorted(p.parent.name for p in args.folder.glob("*/meta.npy")))
    )
    dev = roster[~roster.reserved]
    if len(dev) != 313:
        raise ValueError("Unexpected training roster")
    split = StratifiedKFold(3, shuffle=True, random_state=args.partition)
    tr, te = list(split.split(dev, dev["mode"]))[args.fold]
    keys, held = list(dev.index[tr]), list(dev.index[te])
    x, y = load(args.folder, keys)
    print(f"Using {len(x)} turns in {len(keys)} wells to predict {len(held)} wells")
    net = Network(args.width).to(memory_format=torch.channels_last)
    avg = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0032, weight_decay=0.015, fused=True)
    n = (len(x) + args.batch - 1) // args.batch
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0038, epochs=args.epochs, steps_per_epoch=n, pct_start=0.1
    )
    step = 0
    for epoch in range(1, args.epochs + 1):
        losses = []
        for ix in torch.randperm(len(x)).split(args.batch):
            data = x.index_select(0, ix)
            if rng.random() < 0.5:
                data = data.flip(1)
            labels = y.index_select(0, ix)
            opt.zero_grad(set_to_none=True)
            loss = objective(net(data), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            sch.step()
            step += 1
            with torch.no_grad():
                for u, v in zip(avg.state_dict().values(), net.state_dict().values()):
                    if u.is_floating_point():
                        u.lerp_(v, max(0.015, 1.0 / step))
            losses.append(loss.item())
            if step in (1, 20, 100):
                print(
                    f"Step {step}/{n} loss {np.mean(losses):.5f} elapsed {time.monotonic() - t:.1f}s"
                )
        if not np.isfinite(np.mean(losses)):
            raise ValueError("Nonfinite loss")
        print(
            f"Epoch {epoch} loss {np.mean(losses):.6f} elapsed {time.monotonic() - t:.1f}s"
        )
        (file,) = args.models
        tmp = file.with_suffix(".tmp")
        torch.save(
            dict(
                state=avg.state_dict(),
                width=args.width,
                epoch=epoch,
                seed=seed,
                train=keys,
                held=held,
                partition=args.partition,
                batch=args.batch,
            ),
            tmp,
        )
        tmp.replace(file)
    return [avg], held


def restore(args):
    models = []
    fit, held = set(), set()
    for file in args.models:
        ck = torch.load(file, weights_only=True, map_location="cpu")
        model = Network(ck["width"]).to(memory_format=torch.channels_last)
        model.load_state_dict(ck["state"])
        models.append(model.eval())
        fit.update(ck["train"])
        held.update(ck["held"])
    if args.mode == "replay":
        if len(models) != 1:
            raise ValueError("Replay each fold separately")
        keys = sorted(held)
    else:
        keys = sorted(p.parent.name for p in args.folder.glob("*/meta.npy"))
        if args.mode == "reserved":
            roster = w.roster(pd.Index(keys))
            keys = sorted(roster.index[roster.reserved])
    if not keys or set(keys) & fit:
        raise ValueError("Training and inference overlap, or no wells found")
    return models, keys


@torch.inference_mode()
def predict(args, models, keys):
    t = time.monotonic()
    for i, key in enumerate(keys):
        x = torch.from_numpy(np.load(args.folder / key / "pixels.npy"))
        data = []
        if len(x):
            for batch in x.split(args.batch):
                pred = 0.0
                for model in models:
                    pred = (
                        pred + model(batch).sigmoid() + model(batch.flip(1)).sigmoid()
                    )
                data.append((pred / (2.0 * len(models))).numpy().astype(np.float16))
        pred = np.concatenate(data) if data else np.empty((0, 4, a.N), np.float16)
        if len(x) != len(pred) or not np.isfinite(pred).all():
            raise ValueError(key)
        np.save(args.out / (key + ".npy"), pred)
        if (i + 1) % 200 == 0:
            print(f"Predicted {i + 1} wells in {time.monotonic() - t:.1f}s")
    print(f"Predicted {len(keys)} wells in {time.monotonic() - t:.1f}s")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--models", nargs="+", type=Path, required=True)
    p.add_argument(
        "--mode", choices=["fit", "replay", "reserved", "test"], default="fit"
    )
    p.add_argument("--fold", type=int, choices=[0, 1, 2], default=0)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--threads", type=int, default=11)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=7618)
    p.add_argument("--partition", type=int, default=8091)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    models, keys = fit(args) if args.mode == "fit" else restore(args)
    predict(args, models, keys)


if __name__ == "__main__":
    main()
