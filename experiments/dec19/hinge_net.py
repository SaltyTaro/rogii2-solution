"""Estimate expected error removed and introduced by a local deformation."""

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

import hinge as h
import wells as w
from panel_net import conv, Residual

N = len(h.MOVE)
FAN = False
RANGE = torch.tensor(
    np.linalg.norm(h.MOVE, axis=1).clip(0.7, 10) * 4.8, dtype=torch.float32
).view(1, N, 1)
MIRROR = [np.flatnonzero((h.MOVE == [x, -y]).all(1))[0] for x, y in h.MOVE]


class Model(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.entry = nn.Sequential(
            conv(h.C * 4, c),
            Residual(c),
            conv(c, 2 * c, 3, 2),
            Residual(2 * c),
            conv(2 * c, 3 * c, 3, 2),
            Residual(3 * c),
        )
        self.squeeze = nn.Sequential(conv(3 * c, 32, 1), nn.Flatten())
        self.meta = nn.Sequential(nn.Linear(16, 48), nn.SiLU(), nn.Linear(48, 48))
        self.head = nn.Sequential(
            nn.Linear(32 * 3 * 5 + 3 * c + 48, 224),
            nn.BatchNorm1d(224),
            nn.SiLU(),
            nn.Linear(224, 144),
            nn.SiLU(),
            nn.Linear(144, N * 6),
        )
        nn.init.constant_(self.head[-1].bias, -2.6)

    def forward(self, x, m):
        z = (
            x.reshape(len(x), h.H // 2, 2, h.W // 2, 2, h.C)
            .transpose(2, 3)
            .reshape(len(x), h.H // 2, h.W // 2, 4 * h.C)
        )
        a = self.entry(z.permute(0, 3, 1, 2))
        out = self.head(torch.cat((self.squeeze(a), a.mean((2, 3)), self.meta(m)), 1))
        return out.reshape(-1, N, 6)


def model(c):
    return Model(c).to(memory_format=torch.channels_last)


def trainset(root, keys):
    xs, ms, ys = [], [], []
    for key in keys:
        with np.load(root / (key + ".npz")) as d:
            valid = d["valid"]
            if not valid.any():
                continue
            xs.append(d["x"][valid])
            ms.append(d["meta"][valid])
            ys.append(d["target"][valid])
    return [torch.from_numpy(np.concatenate(seq)) for seq in (xs, ms, ys)]


def flip(x, m):
    z = m.clone()
    if FAN:
        z[:, 0].neg_()
        z[:, 8::2].neg_()
        t = x.flip(2).roll(1, 2)
        t[:, :, 0] = t[:, :, 1]
        return t, z
    z[:, 1].neg_()
    z[:, 8:] = z[:, 8:].reshape(-1, 2, 2, 2).flip(2).reshape(-1, 8)
    t = x.flip(1).roll(1, 1)
    t[:, 0] = t[:, 1]
    return t, z


def objective(logit, t):
    # Separate the two signs. Most moves make no difference, a few change
    # which arm covers a substantial number of reference pixels.
    p = t.clamp(min=0)
    q = (-t).clamp(min=0)
    mag = torch.cat((p, q), 2) / RANGE
    net = t.sum(2, keepdim=True)
    event = torch.cat((net > 0.25, net < -0.25), 2).float()
    labels = torch.cat((mag.clamp(max=1), event), 2)
    loss = F.binary_cross_entropy_with_logits(logit, labels, reduction="none")
    scale = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.18, 0.18])
    return (loss[:, 1:] * scale).mean()


def train(a):
    keys = sorted(f.stem for f in a.root.glob("*.npz"))
    frame = w.roster(pd.Index(keys))
    dev = frame[~frame.reserved]
    split = StratifiedKFold(3, shuffle=True, random_state=a.partition)
    tr, va = list(split.split(dev, dev["mode"]))[a.fold]
    seen = sorted(dev.index[tr])
    held = sorted(dev.index[va])
    if len(seen) + len(held) != 313 or set(held) & set(seen):
        raise ValueError("Invalid training set")
    start = time.monotonic()
    x, m, y = trainset(a.root, seen)
    print(f"{len(x)} bends from {len(seen)} wells, {time.monotonic() - start:.1f}s")
    seed = a.seed + a.fold
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = model(a.width)
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, fused=True, weight_decay=0.023)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, total_steps=a.epochs * (len(x) // a.batch), pct_start=0.09
    )
    step = 0
    for epoch in range(a.epochs):
        stats = []
        order = rng.permutation(len(x))
        for ix in np.array_split(
            order[: (len(x) // a.batch) * a.batch], len(x) // a.batch
        ):
            raw = x[ix].float().div_(127.5).sub_(1.0)
            meta = m[ix]
            target = y[ix]
            if rng.random() < 0.40:
                raw, meta = flip(raw, meta)
                target = target[:, MIRROR]
            opt.zero_grad(set_to_none=True)
            err = objective(net(raw, meta), target)
            err.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            scheduler.step()
            step += 1
            with torch.no_grad():
                for p, v in zip(ema.state_dict().values(), net.state_dict().values()):
                    if p.is_floating_point():
                        p.lerp_(v, max(0.009, 1 / step))
            stats.append(err.item())
            if step in (1, 100, 500):
                print(
                    f"Step {step} error {np.mean(stats):.6f} {time.monotonic() - start:.1f}s"
                )
        err = np.mean(stats)
        if not np.isfinite(err):
            raise ArithmeticError("Nonfinite loss")
        cp = dict(
            fan=a.fan,
            scale=a.scale,
            terminals=a.terminals,
            longer=a.longer,
            train=seen,
            held=held,
            width=a.width,
            state=ema.state_dict(),
            batch=a.batch,
            partition=a.partition,
            fold=a.fold,
            epochs=epoch + 1,
            lr=a.lr,
            seed=seed,
            threads=a.threads,
        )
        (file,) = a.models
        tmp = file.with_suffix(".tmp")
        torch.save(cp, tmp)
        tmp.replace(file)
        print(f"Epoch {epoch + 1} loss {err:.6f} {time.monotonic() - start:.1f}s")
    return [ema], held


def load(a):
    models = []
    seen = set()
    held = set()
    for f in a.models:
        cp = torch.load(f, weights_only=True, map_location="cpu")
        if (
            bool(cp.get("fan", False)) != a.fan
            or cp.get("scale", 1) != a.scale
            or bool(cp.get("terminals", False)) != a.terminals
            or bool(cp.get("longer", False)) != a.longer
        ):
            raise ValueError("Checkpoint tasks differ")
        net = model(cp["width"])
        net.load_state_dict(cp["state"])
        models.append(net.eval())
        seen.update(cp["train"])
        held.update(cp["held"])
    keys = sorted(p.stem for p in a.root.glob("*.npz"))
    if a.mode == "replay":
        keys = sorted(held)
    if a.mode == "reserve":
        frame = w.roster(pd.Index(keys))
        keys = sorted(frame[frame.reserved].index)
    if set(keys) & seen:
        raise ValueError("Leakage in predictions")
    return models, keys


@torch.inference_mode()
def predict(a, models, keys):
    start = time.monotonic()
    n = 0
    for j, key in enumerate(keys, 1):
        with np.load(a.root / (key + ".npz")) as d:
            x, m = torch.from_numpy(d["x"]), torch.from_numpy(d["meta"])
        pred = torch.zeros((len(x), N, 6))
        for i in range(0, len(x), a.batch):
            row = slice(i, i + a.batch)
            img = x[row].float().div_(127.5).sub_(1.0)
            vals = m[row]
            for use in range(a.views):
                pic, info = flip(img, vals) if use else (img, vals)
                for net in models:
                    z = net(pic, info).sigmoid()
                    pred[row] += z[:, MIRROR] if use else z
        pred /= len(models) * a.views
        pred[..., :4] *= RANGE
        if not pred.isfinite().all():
            raise ArithmeticError("Invalid probabilities")
        pred[:, 0] = 0
        np.save(a.dest / (key + ".npy"), pred.half().numpy())
        n += len(x)
        if j % 50 == 0 or j == len(keys):
            print(f"{j} wells, {n} bends predicted in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--models", type=Path, nargs="+", required=True)
    p.add_argument(
        "--mode", choices=["fit", "reserve", "replay", "test"], default="fit"
    )
    p.add_argument("--fold", type=int, choices=[0, 1, 2], default=0)
    p.add_argument("--threads", type=int, default=7)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--epochs", type=int, default=7)
    p.add_argument("--partition", type=int, default=19132)
    p.add_argument("--seed", type=int, default=19597)
    p.add_argument("--views", type=int, default=2, choices=[1, 2])
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--terminals", action="store_true")
    p.add_argument("--longer", action="store_true")
    p.add_argument("--fan", action="store_true")
    p.add_argument("--scale", type=int, choices=[1, 2], default=1)
    args = p.parse_args()
    if args.scale != 1 and not args.fan:
        p.error("A larger field requires --fan")
    if args.fan:
        if args.longer or args.terminals:
            p.error("Select a single endpoint model")
        import fan

        FAN = True
        N = len(fan.MOVES)
        MIRROR = fan.MIRROR
        RANGE = torch.tensor(
            np.linalg.norm(fan.MOVES, axis=1).clip(1.0) * 2.1 * args.scale,
            dtype=torch.float32,
        ).view(1, N, 1)
    elif args.longer:
        args.terminals = True
        assert len(h.LONG_MOVES) == N
        RANGE = torch.tensor(
            np.linalg.norm(h.LONG_MOVES, axis=1).clip(1.2, 47.0) * 2.65,
            dtype=torch.float32,
        ).view(1, N, 1)
        MIRROR = list(range(N))
    elif args.terminals:
        assert len(h.END_MOVES) == N
        RANGE = torch.tensor(
            np.linalg.norm(h.END_MOVES, axis=1).clip(0.7, 14.0) * 3.4,
            dtype=torch.float32,
        ).view(1, N, 1)
        MIRROR = list(range(N))
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.dest.mkdir(exist_ok=True, parents=True)
    predict(args, *(train(args) if args.mode == "fit" else load(args)))
