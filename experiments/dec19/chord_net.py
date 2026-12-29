"""Estimate the gains and losses of reconnecting a short interval directly."""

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

import chords as ch
import wells as w

OUT = 10


def layer(n, m):
    return nn.Sequential(nn.Linear(n, m, bias=False), nn.BatchNorm1d(m), nn.SiLU())


class ChordNet(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.point = nn.Sequential(layer(ch.POINT, c), layer(c, c), layer(c, 32))
        self.pos = nn.Sequential(layer(ch.HEAD, 64), layer(64, 48))
        self.series = nn.Sequential(layer(32 * 3, c), layer(c, 40))
        self.head = nn.Sequential(
            layer(40 * 8 + 64 + 48, 224),
            layer(224, 144),
            layer(144, 96),
            nn.Linear(96, OUT),
        )
        nn.init.constant_(self.head[-1].bias, -2.0)

    def forward(self, x):
        h = self.pos(x[:, : ch.HEAD])
        v = self.point(x[:, ch.HEAD :].reshape(-1, ch.POINT)).reshape(
            len(x), 2, ch.SAMPLES, 32
        )
        maxima = v.amax(2).reshape(len(x), -1)
        z = self.series(v.reshape(-1, 96)).reshape(len(x), -1)
        return self.head(torch.cat((h, z, maxima), 1))


def labels(y):
    change = y[:, 4]
    return torch.stack(
        (
            change.relu() / 24.0,
            (-change).relu() / 32.0,
            change > 0.25,
            change < -0.25,
            change > 3.0,
            change < -3.0,
            y[:, 0] / 48.0,
            y[:, 1] / 32.0,
            y[:, 2] / 12.0,
            y[:, 3] / 36.0,
        ),
        1,
    ).clamp(0, 1)


def train(a, keys):
    start = time.monotonic()
    meta = w.roster(pd.Index(keys))
    dev = meta[~meta.reserved]
    tr, va = list(
        StratifiedKFold(3, shuffle=True, random_state=a.partition).split(
            dev, dev["mode"]
        )
    )[a.fold]
    seen = sorted(dev.index[tr])
    held = sorted(dev.index[va])
    if set(seen) & set(held) or len(dev) != 313 or len(keys) != 415:
        raise ValueError("Incomplete development split")
    seq = []
    for key in seen:
        with np.load(a.source / (key + ".npz")) as f:
            keep = f["valid"]
            seq.append((f["x"][keep], f["y"][keep]))
    x, y = [torch.from_numpy(np.concatenate(field)) for field in zip(*seq)]
    del seq
    y = labels(y)
    print(
        f"{len(x)} edits from {len(seen)} wells, target {y.mean(0).numpy().round(4)}, {time.monotonic() - start:.1f}s"
    )
    torch.manual_seed(a.seed + a.fold)
    rng = np.random.default_rng(a.seed + a.fold)
    net = ChordNet(a.width)
    avg = copy.deepcopy(net).eval()
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=a.lr, weight_decay=0.037, fused=True
    )
    n = len(x) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, a.lr, total_steps=n * a.epochs, pct_start=0.1
    )
    weights = torch.tensor([2.5, 1.0, 0.82, 0.26, 0.6, 0.17, 0.7, 0.45, 0.6, 0.35])
    step = 0
    for e in range(a.epochs):
        loss = []
        for ids in rng.permutation(len(x))[: n * a.batch].reshape(n, a.batch):
            inp = x[ids].float().div_(127.5).sub_(1.0)
            opt = y[ids]
            optimizer.zero_grad(set_to_none=True)
            obj = (
                F.binary_cross_entropy_with_logits(net(inp), opt, reduction="none")
                * weights
            ).mean()
            obj.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            optimizer.step()
            sched.step()
            step += 1
            with torch.no_grad():
                for t, p in zip(avg.state_dict().values(), net.state_dict().values()):
                    if t.is_floating_point():
                        t.lerp_(p, max(0.016, 1 / step))
            loss.append(obj.item())
            if step in (1, 100, 500):
                print(
                    f"Step {step} {np.mean(loss):.6f} {time.monotonic() - start:.1f}s"
                )
        value = np.mean(loss)
        if not np.isfinite(value):
            raise ValueError("Nonfinite loss")
        print(f"Epoch {e + 1} {value:.6f} {time.monotonic() - start:.1f}s")
        cp = dict(
            train=seen,
            held=held,
            fold=a.fold,
            epoch=e + 1,
            state=avg.state_dict(),
            seed=a.seed,
            partition=a.partition,
            width=a.width,
            batch=a.batch,
            lr=a.lr,
            threads=a.threads,
        )
        (dest,) = a.models
        tmp = dest.with_suffix(".tmp")
        torch.save(cp, tmp)
        tmp.replace(dest)
    return [avg], held


def restore(a, keys):
    models = []
    seen = set()
    held = set()
    for path in a.models:
        cp = torch.load(path, weights_only=True, map_location="cpu")
        net = ChordNet(cp["width"])
        net.load_state_dict(cp["state"])
        models.append(net.eval())
        seen.update(cp["train"])
        held.update(cp["held"])
    if a.mode == "replay":
        keys = sorted(held)
    elif a.mode == "reserve":
        meta = w.roster(pd.Index(keys))
        keys = sorted(meta[meta.reserved].index)
    if set(keys) & seen:
        raise ValueError("Overlapping wells")
    return models, keys


@torch.inference_mode()
def predict(a, models, keys):
    start = time.monotonic()
    m = 0
    for j, key in enumerate(keys, 1):
        with np.load(a.source / (key + ".npz")) as f:
            x = torch.from_numpy(f["x"])
        prob = torch.zeros((len(x), OUT))
        for k in range(0, len(x), a.batch):
            batch = slice(k, k + a.batch)
            src = x[batch].float().div_(127.5).sub_(1.0)
            for model in models:
                prob[batch] += model(src).sigmoid()
        prob /= len(models)
        if not prob.isfinite().all():
            raise ValueError("Nonfinite predictions")
        np.save(a.dest / (key + ".npy"), prob.numpy())
        m += len(x)
        if j % 100 == 0 or j == len(keys):
            print(f"{j} wells, {m} choices in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--mode", choices=["fit", "replay", "reserve", "test"], default="fit"
    )
    p.add_argument("--models", nargs="+", type=Path, required=True)
    p.add_argument("--fold", type=int, choices=[0, 1, 2], default=0)
    p.add_argument("--partition", type=int, default=19583)
    p.add_argument("--threads", type=int, default=9)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=19754)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.006)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.dest.mkdir(exist_ok=True, parents=True)
    names = sorted(f.stem for f in args.source.glob("*.npz"))
    predict(args, *(train(args, names) if args.mode == "fit" else restore(args, names)))
