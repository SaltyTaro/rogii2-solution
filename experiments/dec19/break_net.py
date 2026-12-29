"""Cross-fitted sequence model for ink support and breaks along the given path."""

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

import intervals as iv
import localize as loc
import wells as w


def model(width):
    net = loc.Model(width, iv.WIDTH)
    net.net = nn.Sequential(
        *list(net.net.children())[:3],
        *(loc.Block(width, d) for d in (1, 2, 4, 8, 16, 32, 4, 1)),
        loc.conv(width, width),
        nn.BatchNorm2d(width),
        nn.SiLU(),
        nn.Conv2d(width, 6, 1),
    )
    return net.to(memory_format=torch.channels_last)


def mirror(z, fx, fy):
    if not fx and not fy:
        return z
    y = z.flip(1) if fy else z.clone()
    profiles = y[..., iv.G :].view(*y.shape[:2], iv.C, iv.SPAN)
    if fx:
        y[..., 2:16].neg_()
        profiles[:] = profiles.flip(-1)
    if fy:
        y[..., 3].neg_()
        y[..., 4:16] = y[..., 4:16].flip(-1)
        profiles[:, :, :4] = profiles[:, :, :4].flip(-2)
    return y.masked_fill_(y[..., :1] < 0, -1.0)


def read(root, ids):
    xp, yp = [], []
    for key in ids:
        y = np.load(root / key / "target.npy")
        sel = ((y[..., 1] > 0) & (y[..., 0] > 0)).sum(1) > 24
        xp.append(np.load(root / key / "input.npy")[sel])
        yp.append(y[sel])
    return torch.from_numpy(np.concatenate(xp)), torch.from_numpy(np.concatenate(yp))


def split(root, fold, seed, pattern="*/meta.npy"):
    names = pd.Index(sorted(f.parent.name for f in root.glob(pattern)))
    roster = w.roster(names)
    d = roster[~roster.reserved]
    tr, va = list(
        StratifiedKFold(3, shuffle=True, random_state=seed).split(d, d["mode"])
    )[fold]
    return list(d.index[tr]), list(d.index[va])


def loss_fn(z, y, valid):
    prob = y[..., 2:].float() / 255
    mask = ((y[..., 0] > 0) & valid).float().unsqueeze(-1)
    weights = z.new_tensor([1.2, 1.1, 1.8, 0.4, 0.6, 0.5])
    each = F.binary_cross_entropy_with_logits(z, prob, reduction="none")
    return ((each * weights) * mask).sum() / mask.sum().clamp(min=1)


def train(a, model=model, read=read, mirror=mirror, loss_fn=loss_fn):
    start = time.monotonic()
    fit, held = split(a.root, a.fold, a.partition, a.pattern)
    seed = a.seed + a.fold
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x, y = read(a.root, fit)
    print(f"{len(x):,} windows, {len(fit)} training and {len(held)} held-out wells")
    net = model(a.width)
    avg = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.025, fused=True)
    steps = (len(x) + a.batch - 1) // a.batch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.003, epochs=a.epochs, steps_per_epoch=steps, pct_start=0.12
    )
    step = 0
    for ep in range(a.epochs):
        hist = []
        for ids in torch.randperm(len(x)).split(a.batch):
            xi = loc.normalize(x.index_select(0, ids))
            yi = y.index_select(0, ids)
            fx, fy = rng.random(2) < 0.5
            opt.zero_grad(set_to_none=True)
            z = net(mirror(xi, fx, fy))
            if getattr(a, "reflect", None):
                z = a.reflect(z, fx, fy)
            if fx and a.reversal:
                z = z.view(*z.shape[:2], -1, a.reversal).flip(-1).flatten(2)
            loss = loss_fn(z.flip(1) if fy and a.reverse_seq else z, yi, xi[..., 0] > 0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
            opt.step()
            scheduler.step()
            step += 1
            with torch.no_grad():
                rate = max(0.017, 1.0 / step)
                for v, q in zip(avg.state_dict().values(), net.state_dict().values()):
                    if v.is_floating_point():
                        v.lerp_(q, rate)
            hist.append(loss.item())
            if step in (1, 20, 100):
                print(
                    f"Step {step}/{steps} {np.mean(hist):.5f} {time.monotonic() - start:.1f}s"
                )
        if not np.isfinite(hist).all():
            raise ArithmeticError("Nonfinite loss")
        print(f"Epoch {ep + 1} {np.mean(hist):.6f} {time.monotonic() - start:.1f}s")
        file = a.models[0]
        file.parent.mkdir(parents=True, exist_ok=True)
        tmp = file.with_suffix(".pt.tmp")
        torch.save(
            dict(
                state=avg.state_dict(),
                width=a.width,
                train=fit,
                held=held,
                seed=seed,
                epoch=ep + 1,
                partition=a.partition,
                batch=a.batch,
                threads=a.threads,
            ),
            tmp,
        )
        tmp.replace(file)
    return [avg], held


def load(a, model=model):
    models = []
    fit = set()
    held = set()
    for file in a.models:
        cp = torch.load(file, map_location="cpu", weights_only=True)
        net = model(cp["width"])
        net.load_state_dict(cp["state"])
        models.append(net.eval())
        fit.update(cp["train"])
        held.update(cp["held"])
    if a.mode == "replay":
        if len(models) != 1:
            raise ValueError("Replay one fold at a time")
        keys = sorted(held)
    else:
        keys = sorted(f.parent.name for f in a.root.glob(a.pattern))
        if a.mode == "reserve":
            r = w.roster(pd.Index(keys))
            keys = list(r.index[r.reserved])
    if fit.intersection(keys):
        raise ValueError("Training and inference overlap")
    return models, keys


@torch.inference_mode()
def predict(models, x, batch, views):
    out = []
    for block in torch.from_numpy(x).split(batch):
        if not len(block):
            continue
        xi = loc.normalize(block)
        logits = []
        for fx, fy in [(False, False), (True, True), (True, False), (False, True)][
            :views
        ]:
            z = mirror(xi, fx, fy)
            for net in models:
                p = net(z).sigmoid()
                logits.append(p.flip(1) if fy else p)
        out.append(torch.stack(logits).mean(0).numpy())
    y = np.concatenate(out) if out else np.empty((0, iv.L, 6), np.float32)
    if not np.isfinite(y).all():
        raise ArithmeticError("Nonfinite predictions")
    return y.astype(np.float16)


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--mode", choices=["fit", "replay", "reserve", "test"], default="fit"
    )
    p.add_argument("--models", type=Path, nargs="+", required=True)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--epochs", type=int, default=11)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--fold", type=int, default=0, choices=(0, 1, 2))
    p.add_argument("--seed", type=int, default=19002)
    p.add_argument("--partition", type=int, default=19003)
    p.add_argument("--views", type=int, default=2, choices=(1, 2, 4))
    p.set_defaults(reverse_seq=True, reversal=0, pattern="*/meta.npy")
    return p


def execute(a, model=model, read=read, mirror=mirror, loss_fn=loss_fn, predict=predict):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    a.dest.mkdir(parents=True, exist_ok=True)
    models, keys = (
        train(a, model, read, mirror, loss_fn) if a.mode == "fit" else load(a, model)
    )
    start = time.monotonic()
    for key in keys:
        y = predict(models, np.load(a.root / key / "input.npy"), a.batch, a.views)
        np.save(a.dest / (key + ".npy"), y)
    print(f"Predicted {len(keys)} wells in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    execute(parser(__doc__).parse_args())
