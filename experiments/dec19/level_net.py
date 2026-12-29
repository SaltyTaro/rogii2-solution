"""Joint evidence for a change in the depth of a scale transition."""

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

import level as lv
import wells as w


class Model(nn.Module):
    def __init__(self, width):
        super().__init__()

        def enc(u, v):
            return nn.Sequential(
                nn.Conv2d(u, v, 3, stride=(1, 2), padding=1, bias=False),
                nn.BatchNorm2d(v),
                nn.SiLU(),
            )

        def seq(u, v, d=1):
            return nn.Sequential(
                nn.Conv1d(u, v, 5, padding=2 * d, dilation=d, bias=False),
                nn.BatchNorm1d(v),
                nn.SiLU(),
            )

        self.entry = nn.Sequential(
            enc(lv.C, width), enc(width, width), enc(width, 2 * width)
        )
        self.read = nn.Sequential(
            seq(12 * width + 3, 64), seq(64, 64, 2), seq(64, 64), nn.Conv1d(64, 6, 1)
        )

    def forward(self, x, flip):
        a = self.entry(x.reshape(-1, lv.H, lv.W, lv.C).permute(0, 3, 1, 2))
        z = a.transpose(2, 3).reshape(len(x), 2, -1, lv.H)
        row = torch.linspace(-1.0, 1.0, lv.H).view(1, 1, -1).expand(len(x), 1, -1)
        sign = torch.full_like(row, -1.0 if flip else 1.0)
        y = self.read(
            torch.cat(
                [z.mean(1), (z[:, 0] - z[:, 1]).abs(), row, row.abs(), sign], dim=1
            )
        )
        k = lv.H // 2 - lv.RADIUS
        return y[:, :, k : k + lv.N].transpose(1, 2)


def rows(folder, keys):
    images = []
    labels = []
    for key in keys:
        with np.load(folder / (key + ".npz")) as f:
            mask = f["valid"]
            if mask.any():
                images.append(f["x"][mask])
                labels.append(f["target"][mask])
    target = torch.from_numpy(np.concatenate(labels))
    t = (target / torch.tensor([1.0, 1.4])).clamp(0.0, 1.0)
    diff = t - t[:, lv.RADIUS : lv.RADIUS + 1]
    return torch.from_numpy(np.concatenate(images)), torch.cat(
        (t, diff.clamp(min=0), (-diff).clamp(min=0)), 2
    )


def train(a):
    keys = sorted(f.stem for f in a.root.glob("*.npz"))
    pop = w.roster(pd.Index(keys))
    dev = pop[~pop.reserved]
    split = StratifiedKFold(3, shuffle=True, random_state=a.partition)
    ti, vi = list(split.split(dev, dev["mode"]))[a.fold]
    seen, held = sorted(dev.index[ti]), sorted(dev.index[vi])
    if set(seen) & set(held) or len(dev) != 313:
        raise ValueError("Invalid training partition")
    x, y = rows(a.root, seen)
    start = time.monotonic()
    print(f"{len(x)} connectors on {len(seen)} training wells")
    seed = a.seed + a.fold
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = Model(a.width).to(memory_format=torch.contiguous_format)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, fused=True, weight_decay=0.03)
    batches = len(x) // a.batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, total_steps=a.epochs * batches, pct_start=0.14
    )
    step = 0
    for epoch in range(a.epochs):
        metric = []
        for i in np.array_split(rng.permutation(len(x))[: batches * a.batch], batches):
            image = x[i].float().div_(127.5).sub_(1.0)
            label = y[i]
            flip = rng.random() < 0.5
            if flip:
                image = image.flip(2)
                label = label.flip(1)
            opt.zero_grad(set_to_none=True)
            pred = model(image, flip)
            err = F.binary_cross_entropy_with_logits(pred, label)
            err.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            schedule.step()
            step += 1
            with torch.no_grad():
                for t, v in zip(ema.state_dict().values(), model.state_dict().values()):
                    if t.is_floating_point():
                        t.lerp_(v, max(0.025, 1.0 / step))
            metric.append(err.item())
        if not np.isfinite(metric).all():
            raise ArithmeticError("Nonfinite loss")
        print(
            f"Epoch {epoch + 1} {np.mean(metric):.6f} {time.monotonic() - start:.1f}s"
        )
    (file,) = a.models
    torch.save(
        dict(
            width=a.width,
            state=ema.state_dict(),
            train=seen,
            held=held,
            partition=a.partition,
            fold=a.fold,
            epochs=a.epochs,
            seed=seed,
        ),
        file,
    )
    return [ema], held


def load(a):
    models = []
    train = set()
    held = set()
    for path in a.models:
        cp = torch.load(path, map_location="cpu", weights_only=True)
        model = Model(cp["width"])
        model.load_state_dict(cp["state"])
        models.append(model.eval())
        train.update(cp["train"])
        held.update(cp["held"])
    keys = sorted(f.stem for f in a.root.glob("*.npz"))
    if a.mode == "reserve":
        df = w.roster(pd.Index(keys))
        keys = sorted(df[df.reserved].index)
    if a.mode == "replay":
        keys = sorted(held)
    if set(keys) & train:
        raise ValueError("Training wells in prediction")
    return models, keys


@torch.inference_mode()
def predict(a, models, keys):
    total = 0
    for key in keys:
        with np.load(a.root / (key + ".npz")) as z:
            x = torch.from_numpy(z["x"])
        out = torch.zeros((len(x), lv.N, 6))
        for start in range(0, len(x), a.batch):
            sl = slice(start, start + a.batch)
            image = x[sl].float().div_(127.5).sub_(1.0)
            for net in models:
                out[sl] += net(image, False).sigmoid() + net(
                    image.flip(2), True
                ).sigmoid().flip(1)
        out /= 2 * len(models)
        out[..., 1::2] *= 1.4
        if not out.isfinite().all():
            raise ArithmeticError("Invalid scores")
        np.save(a.dest / (key + ".npy"), out.numpy())
        total += len(out)
    print(f"{total} depth profiles on {len(keys)} wells")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--models", type=Path, nargs="+", required=True)
    p.add_argument(
        "--mode", choices=["fit", "reserve", "replay", "test"], default="fit"
    )
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--partition", type=int, default=196493)
    p.add_argument("--seed", type=int, default=194932)
    p.add_argument("--fold", type=int, choices=[0, 1, 2], default=0)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    a.dest.mkdir(exist_ok=True, parents=True)
    predict(a, *(train(a) if a.mode == "fit" else load(a)))
