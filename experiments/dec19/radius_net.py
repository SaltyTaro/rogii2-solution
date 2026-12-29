"""Predict how close each pixel in a bundle is to the assigned pen.

The loss uses projected distances to line segments in scan coordinates.
A separate position loss keeps the ordered traces centred in steep regions.
"""

import argparse
import copy
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import azimuth
import coherent
import groupnet as net
import orbit_net
import scan_pens


def difference(c):
    shift = c[:, 1:] - c[:, :-1]
    return torch.stack((F.pad(shift, (1, 0)), F.pad(shift, (0, 1))), 1)


class Radius(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.prior = orbit_net.Orbit(c)
        self.project = nn.Sequential(
            net.layer(c + 8 * 3 + 3 + 2, 32),
            net.layer(32, 32, dil=2),
            net.layer(32, 32, dil=5),
            net.layer(32, 24),
            nn.Conv2d(24, 24, 1),
        )
        nn.init.normal_(self.project[-1].weight, std=0.035)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, x, family, center):
        pos, aux, f = self.prior(x, family, True)
        styles = self.prior.condition[family][:, :, None, None].expand(
            -1, -1, x.size(1), net.WIDTH
        )
        motion = (
            (0.25 * difference(center)).tanh()[..., None].expand(-1, -1, -1, net.WIDTH)
        )
        p = pos.contiguous()
        q = torch.cat(
            (
                f,
                pos.clamp(-10, 10) * 0.22,
                p.softmax(-1) * 4,
                aux.clamp(-10, 10) * 0.22,
                styles,
                motion,
            ),
            1,
        ).contiguous(memory_format=torch.channels_last)
        z = self.project(q)
        four, two, delta = z.chunk(3, 1)
        return (p + delta).contiguous(), four.contiguous(), two.contiguous(), p


def crop(x, y, center, index, length):
    n = len(index)
    rows = torch.randint(0, x.size(1) - length + 1, (n, 1)) + torch.arange(length)
    pic = x[index[:, None], rows]
    ctr = center[index[:, None], rows]
    truth = y.transpose(1, 2)[index[:, None], rows].transpose(1, 2)
    shift = torch.randn(n, 1, 1) * 4.2 + F.interpolate(
        torch.randn(n, 1, 10) * 1.9, size=length, mode="linear"
    )
    offset = shift[:, 0].round().clamp_(-14, 14).long()
    col = torch.arange(2 * net.WIDTH) + 16 + offset[..., None]
    pic = pic[torch.arange(n)[:, None, None], torch.arange(length)[:, None], col]
    truth = truth - offset[:, None, :]
    ctr = ctr + offset
    if np.random.rand() < 0.5:
        pic, truth, ctr = pic.flip(2), -1 - truth, -ctr
    if np.random.rand() < 0.5:
        pic, truth, ctr = pic.flip(1), truth.flip(2), ctr.flip(1)
    return pic, truth, ctr


def distances(y, center):
    """Closest segment involving this row or its two neighbours on either side."""
    valid = y.abs() < net.WIDTH - 1
    t = y.nan_to_num(0.0)
    orig = net.XX - t[..., None]
    sq = orig.square()
    best = sq
    actual = t + center[:, None, :]
    steps = actual[..., 1:] - actual[..., :-1]
    ok = valid[..., 1:] & valid[..., :-1] & (steps.abs() < 30)
    for direction in (-1, 1):
        step = F.pad(steps, (0, 1)) if direction > 0 else F.pad(-steps, (1, 0))
        m = F.pad(ok, (0, 1)) if direction > 0 else F.pad(ok, (1, 0))
        gap = direction
        here = orig
        for j in range(2):
            denom = 4 + step.square()
            f = (step[..., None] * here - 4 * j) / denom[..., None]
            f = f.clamp_(0.0, 1.0)
            dist = (here - step[..., None] * f).square() + 4 * (j + f).square()
            best = torch.minimum(best, torch.where(m[..., None], dist, 10000.0))
            here = here - step[..., None]
            step = step.roll(-gap, 2)
            if j == 0:
                m = m & m.roll(-gap, 2)
    return valid.float(), sq, best


def loss(batch, y, center):
    logit, large, small, prior = batch
    known, d2, d = distances(y, center)
    mass = (-d2 / (2 * 1.17**2)).softmax(-1)
    wide = ((15.0 - d) / 4.0).sigmoid()
    tight = ((4.2 - d) / 1.8).sigmoid()
    heat = large.sigmoid()
    # Higher weights at the decision boundaries and inside the stroke.
    local = 0.19 + 1.5 * wide + 2.0 * wide * (1 - wide)

    def direct(z, target):
        err = F.binary_cross_entropy_with_logits(z, target, reduction="none")
        return (err * local * known[..., None]).sum() / (
            local * known[..., None]
        ).sum().clamp(min=1)

    def pos(z):
        lp = z.log_softmax(-1)
        ce = -(mass * lp).sum(-1)
        hit = (lp.exp() * wide).sum(-1)
        active = z.logsumexp(-1) - np.log(net.WIDTH)
        vis = F.binary_cross_entropy_with_logits(active, known)
        return ((ce - 2.25 * hit) * known).mean() + 0.34 * vis

    prec = (heat * wide).sum(-1)
    dice = (2 * prec / (heat.sum(-1) + wide.sum(-1) + 0.01)) * known
    total = (
        pos(logit)
        + 0.18 * pos(prior)
        + 2.6 * direct(large, wide)
        + 1.2 * direct(small, tight)
        - 0.74 * dice.mean()
    )
    return total, dice.sum() / known.sum().clamp(min=1)


def train(a):
    start = time.monotonic()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    cp = torch.load(a.init, map_location="cpu", weights_only=True)
    model = Radius(cp["width"]).to(memory_format=torch.channels_last)
    model.prior.load_state_dict(cp["state"])
    x, y, family, blocks, names, center = orbit_net.data(a.root, a.order, a.limit, True)
    print(f"{len(x)} strips in {len(names)} wells {time.monotonic() - start:.1f}s")
    ema = copy.deepcopy(model).eval()
    sampler = coherent.generate(blocks, np.random.default_rng(a.seed), a.batch, 2)
    opt = torch.optim.AdamW(
        [{"params": model.prior.parameters()}, {"params": model.project.parameters()}],
        lr=a.lr,
        fused=True,
        weight_decay=0.018,
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, [a.lr * 0.31, a.lr], total_steps=a.steps, pct_start=0.105
    )
    vals = []
    for step in range(1, a.steps + 1):
        ix = next(sampler)
        xx, yy, cc = crop(x, y, center, ix, a.rows)
        opt.zero_grad(set_to_none=True)
        err, dice = loss(model(xx, family[ix], cc), yy, cc)
        err.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for p, q in zip(ema.state_dict().values(), model.state_dict().values()):
                if p.is_floating_point():
                    p.lerp_(q, max(1 / step, 0.012))
        vals.append((err.item(), dice.item()))
        if step in (1, 20, 100, a.steps) or step % 400 == 0:
            e, ds = np.mean(vals, 0)
            print(
                f"{step}/{a.steps} loss {e:.5f} dice {ds:.5f} {time.monotonic() - start:.1f}s"
            )
            if not np.isfinite(e):
                raise ArithmeticError("Nonfinite loss")
            vals.clear()
        if step % 2000 == 0 or step == a.steps:
            tmp = a.model.with_suffix(".tmp")
            torch.save(
                dict(
                    train=sorted(set(names) | set(cp["train"]) | set(cp["backbone"])),
                    width=cp["width"],
                    seed=a.seed,
                    state=ema.state_dict(),
                    rows=a.rows,
                    batch=a.batch,
                    steps=step,
                    lr=a.lr,
                    threads=a.threads,
                    init=a.init.name,
                ),
                tmp,
            )
            tmp.replace(a.model)


@torch.inference_mode()
def infer(a):
    cp = torch.load(a.model, weights_only=True, map_location="cpu")
    model = Radius(cp["width"]).to(memory_format=torch.channels_last)
    model.load_state_dict(cp["state"])
    model.eval()
    a.out.mkdir(exist_ok=True, parents=True)
    m = pd.read_parquet(a.measures)
    files = {p.stem: p for p in a.root.glob("*.npz")}
    if set(files) & set(cp["train"]):
        raise ValueError("Overlap with training")
    start = time.monotonic()
    n = 0
    for rec in m[m.id.isin(files) & (m.pure > 0.9)].itertuples():
        f = files[rec.id]
        image = torch.from_numpy(np.load(f.with_suffix(".npy")))
        with np.load(f) as data:
            center = torch.from_numpy(data["center"]).float()
        family = azimuth.layout(rec)
        positions = []
        traces = []
        for t in range(0, len(image), a.batch):
            x = image[t : t + a.batch, :, 16:-16]
            c = center[t : t + a.batch]
            scored = []
            wide = []
            narrow = []
            for axes in ([], [1, 2], [2], [1])[: a.views]:
                cent = c.flip(1) if 1 in axes else c
                z, large, small, _ = model(
                    x.flip(axes) if axes else x,
                    torch.full((len(x),), family, dtype=torch.long),
                    -cent if 2 in axes else cent,
                )
                for q, storage in ((z, scored), (large, wide), (small, narrow)):
                    storage.append(q.flip([j + 1 for j in axes]) if axes else q)
            stacked = torch.stack(scored)
            trace, _ = scan_pens.stats(stacked, torch.ones((1, len(x), 1)))
            positions.append(trace)
            p = torch.stack(wide).sigmoid().mean(0)
            centerline = torch.stack(narrow).sigmoid().mean(0)
            row = stacked.softmax(-1).mean(0)
            v = 0.85 * p + 0.10 * centerline + 0.05 * row
            peak, k = v.max(-1)
            i = k.clamp(1, net.WIDTH - 2)
            left, middle, r = v.gather(-1, i[..., None] + torch.arange(-1, 2)).unbind(
                -1
            )
            smooth = net.XX[k] + (
                (r - left) / (2 * middle - r - left).clamp(min=1.0e-5)
            ).clamp(-1.0, 1.0)
            pr = torch.from_numpy(trace).float()
            pr[..., 0] = smooth
            pr[..., 1] = peak * pr[..., 2]
            traces.append(pr.half().numpy())
        np.savez(
            a.out / f.name,
            trace=np.concatenate(traces),
            position=np.concatenate(positions),
            family=family,
        )
        n += len(image)
        if n % 500 < len(image):
            print(f"{n} strips {time.monotonic() - start:.1f}s")
    print(f"Completed {n} strips in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--init", type=Path)
    p.add_argument("--order", type=Path)
    p.add_argument("--measures", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, default=19328)
    p.add_argument("--batch", type=int, default=14)
    p.add_argument("--rows", type=int, default=288)
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--steps", type=int, default=12400)
    p.add_argument("--lr", type=float, default=0.00165)
    p.add_argument("--views", type=int, default=4, choices=[1, 2, 4])
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.out:
        infer(args)
    else:
        train(args)
