"""Context across a window and local prediction of a trace's coverage field."""

import argparse
import copy
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import torch
from torch import nn
from torch.nn import functional as F

import ribbons as r
import localize as loc
import wells as w


class Context(nn.Module):
    """Modulate local features by the average ink pattern over this window."""

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 2 * width),
        )
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, std=0.01)

    def forward(self, x):
        gain, bias = self.net(x.mean((-1, -2))).chunk(2, -1)
        return x * (1 + gain.tanh()[:, :, None, None]) + bias[:, :, None, None]


class Net(nn.Module):
    def __init__(self, width, src=r, heads=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(src.WIDTH, width, 1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(),
            loc.Block(width, 1),
            loc.Block(width, 2),
            loc.Block(width, 4),
            Context(width),
            loc.Block(width, 8),
            loc.Block(width, 16),
            loc.Block(width, 32),
            Context(width),
            loc.Block(width, 4),
            loc.Block(width, 1),
            loc.conv(width, width),
            nn.BatchNorm2d(width),
            nn.SiLU(),
            nn.Conv2d(width, heads * src.N, 1),
        )

    def forward(self, x):
        return self.net(x.transpose(1, 2).unsqueeze(2)).squeeze(2).transpose(1, 2)


def augment(data, fx, fy, src=r):
    if not (fx or fy):
        return data
    out = data.flip(1) if fy else data.clone()
    if fy:
        out[:, :, 2:10] = out[:, :, 2:10].flip(-1)
        if src.G == 40:
            out[:, :, 32:40] = out[:, :, 32:40].flip(-1)
    if fx:
        out[:, :, 1:11].neg_()
        out[:, :, 12:16].neg_()
        if src.G == 40:
            out[:, :, 32:40].neg_()
        out[:, :, src.G :] = (
            out[:, :, src.G :].reshape(*out.shape[:2], src.C, src.N).flip(-1).flatten(2)
        )
    return out.masked_fill_(out[:, :, :1] < 0, -1.0)


def objective(logits, y, outer):
    valid = y[:, :, r.R : r.R + 1] != 255
    d = y.float() / 16.0
    a, b = logits.chunk(2, -1)
    near = torch.sigmoid(3.8 * (4.0 - d))
    center = torch.exp(-0.5 * (d / 1.55).square())
    loss = F.binary_cross_entropy_with_logits(
        a, near, reduction="none"
    ) + 0.38 * F.binary_cross_entropy_with_logits(b, center, reduction="none")
    if outer:
        # More weight when the match lies outside the original tolerance.
        loss = loss * (1.0 + outer * (1.0 - near[:, :, r.R : r.R + 1]))
    return (loss * valid).mean()


def reverse_fields(x, heads):
    return x.reshape(*x.shape[:2], heads, r.N).flip(-1).flatten(2)


def mirror_targets(y, heads):
    if heads == 2:
        return y.flip(-1)
    return torch.cat([reverse_fields(y[:, :, : 3 * r.N], 3), y[:, :, 3 * r.N :]], -1)


def coverage_loss(logits, y, outer):
    truth = y[..., : 3 * r.N].float() / 255.0
    wp, wr = (y[..., 3 * r.N :].float().mul(0.5).clamp(max=6).sqrt()).chunk(2, -1)
    w = torch.cat((wp, wr, 0.36 * torch.maximum(wp, wr)), -1)
    if outer:
        hit = truth[..., r.R : r.R + 1] + truth[..., r.N + r.R : r.N + r.R + 1]
        w *= 1.0 + outer * (1.0 - 0.5 * hit)
    loss = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    return (w * loss.reshape(*loss.shape[:2], 3, r.N).mean(-1)).sum(-1).mean()


def load_data(root, keys, src=r, heads=2):
    counts = {k: len(np.load(root / k / "meta.npy")) for k in keys}
    n = sum(counts.values())
    x = np.empty((n, src.L, src.WIDTH), np.uint8)
    y = np.empty((n, src.L, r.N if heads == 2 else 3 * r.N + 2), np.uint8)
    i = 0
    for key in keys:
        if heads == 2:
            z = np.load(root / key / "distance.npy")
            keep = (z[:, :, r.R] < 255).sum(1) > 10
        else:
            z = np.load(root / key / "target.npy")
            keep = (z[:, :, 3 * r.N :] > 0).any(2).sum(1) > 10
        j = i + keep.sum()
        x[i:j] = np.load(root / key / "input.npy", mmap_mode="r")[keep]
        y[i:j] = z[keep]
        i = j
    return torch.from_numpy(x[:i]), torch.from_numpy(y[:i])


def train(a):
    seed = a.seed + a.fold
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    start = time.monotonic()
    roster = w.roster(
        pd.Index(sorted(p.parent.name for p in a.root.glob("*/meta.npy")))
    )
    dev = roster[~roster.reserved]
    tr, te = list(KFold(3, shuffle=True, random_state=a.partition).split(dev))[a.fold]
    fit, held = dev.index[tr].tolist(), dev.index[te].tolist()
    x, y = load_data(a.root, fit, a.src, a.heads)
    print(f"Using {len(x)} rows from {len(fit)} wells to predict {len(held)}")
    net = Net(a.width, a.src, a.heads).to(memory_format=torch.channels_last)
    criterion = objective if a.heads == 2 else coverage_loss
    avg = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.018, fused=True)
    n = (len(x) + a.batch - 1) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0034, epochs=a.epochs, steps_per_epoch=n, pct_start=0.14
    )
    step = 0
    for e in range(a.epochs):
        values = []
        for ids in torch.randperm(len(x)).split(a.batch):
            fx, fy = rng.random(2) < 0.50
            inp = augment(loc.normalize(x.index_select(0, ids)), fx, fy, a.src)
            target = y.index_select(0, ids)
            if fx:
                target = mirror_targets(target, a.heads)
            if fy:
                target = target.flip(1)
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(inp), target, a.outer)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            sched.step()
            values.append(loss.item())
            step += 1
            with torch.no_grad():
                for u, v in zip(avg.state_dict().values(), net.state_dict().values()):
                    if u.is_floating_point():
                        u.lerp_(v, max(0.02, 1.0 / step))
            if step in (1, 10, 100):
                print(
                    f"  {step}/{n} loss {np.mean(values):.6f} elapsed {time.monotonic() - start:.1f}s"
                )
        print(
            f"Epoch {e + 1} loss {np.mean(values):.6f} elapsed {time.monotonic() - start:.1f}s"
        )
        if not np.isfinite(np.mean(values)):
            raise ArithmeticError("Diverged")
        (file,) = a.models
        tmp = file.with_suffix(".tmp")
        torch.save(
            dict(
                state=avg.state_dict(),
                train=fit,
                held=held,
                width=a.width,
                seed=seed,
                epoch=e + 1,
                partition=a.partition,
                outer=a.outer,
                heads=a.heads,
            ),
            tmp,
        )
        tmp.replace(file)
    return [avg], held


def restore(a):
    nets, fit, held = [], set(), set()
    for path in a.models:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("heads", 2) != a.heads:
            raise ValueError("Incorrect coverage model")
        model = Net(state["width"], a.src, a.heads).to(
            memory_format=torch.channels_last
        )
        model.load_state_dict(state["state"])
        nets.append(model.eval())
        fit.update(state["train"])
        held.update(state["held"])
    if a.mode == "replay":
        if len(nets) != 1:
            raise ValueError("Replay one fold at a time")
        keys = sorted(held)
    else:
        keys = sorted(p.parent.name for p in a.root.glob("*/meta.npy"))
        if a.mode == "reserved":
            frame = w.roster(pd.Index(keys))
            keys = sorted(frame[frame.reserved].index)
    if fit.intersection(keys):
        raise ValueError("Training IDs in prediction")
    return nets, keys


@torch.inference_mode()
def infer(nets, keys, a):
    start = time.monotonic()
    for key in keys:
        raw = torch.from_numpy(np.load(a.root / key / "input.npy"))
        values = []
        for batch in torch.split(raw, a.batch):
            inp = loc.normalize(batch)
            flipped = augment(inp, True, False, a.src)
            pred = 0
            for net in nets:
                back = reverse_fields(net(flipped).sigmoid(), a.heads)
                pred = pred + net(inp).sigmoid() + back
            values.append((pred / (2 * len(nets))).numpy().astype(np.float16))
        prob = np.concatenate(values)
        if not np.isfinite(prob).all():
            raise ArithmeticError("Nonfinite prediction")
        np.save(a.out / (key + ".npy"), prob)
    print(f"Predicted {len(keys)} wells in {time.monotonic() - start:.1f}s")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--models", type=Path, nargs="+", required=True)
    p.add_argument(
        "--mode", choices=("fit", "replay", "reserved", "test"), default="fit"
    )
    p.add_argument("--fold", type=int, choices=(0, 1, 2), default=0)
    p.add_argument("--partition", type=int, default=1837)
    p.add_argument("--seed", type=int, default=2816)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--width", type=int, default=80)
    p.add_argument("--epochs", type=int, default=13)
    p.add_argument("--outer", type=float, default=0.0)
    p.add_argument(
        "--focus", action="store_true", help="Use separate precision and recall fields"
    )
    a = p.parse_args()
    a.src, a.heads = r, 2
    if a.focus:
        import focus

        a.src, a.heads = focus, 3
    a.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    nets, keys = train(a) if a.mode == "fit" else restore(a)
    infer(nets, keys, a)


if __name__ == "__main__":
    main()
