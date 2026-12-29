"""Temporal context for individually identified pens in a sensor bundle.

Follow the apparent motion, width and colour of each pen over a few
hundred scan rows. Learn a visibility score separately from the position
conditional on being visible. The centreline coordinates are in scan
pixels, relative to a moving window.
"""

import argparse
import copy
import math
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
import radius_net as rn
import scan_pens


class Context(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Conv1d(width, width, 1, bias=False),
            nn.BatchNorm1d(width),
        )
        nn.init.constant_(self.block[-1].weight, 0.4)

    def forward(self, x):
        return F.silu(x + self.block(x))


def relative(family):
    order = azimuth.ORDERS[int(family == 2)]
    return np.column_stack([np.roll(order, -i)[order.argsort()] for i in (-1, 1, 4)])


class Echo(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.prior = rn.Radius(c)
        self.register_buffer(
            "adj", torch.tensor(np.stack([relative(i) for i in range(3)]))
        )
        self.embed = nn.Embedding(125, 4)
        self.time = nn.Sequential(
            nn.Conv1d(8 * 16 + 5, 112, 1, bias=False),
            nn.BatchNorm1d(112),
            nn.SiLU(),
            *(Context(112, d) for d in (1, 2, 4, 8, 16, 32, 16, 4, 1)),
            nn.Conv1d(112, 8 * 5, 1),
        )
        self.update = nn.Sequential(
            nn.Conv2d(8 * 7 + 16 + 3, 40, 1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(),
            net.layer(40, 32),
            net.layer(32, 32, dil=2),
            net.layer(32, 32, dil=4),
            net.layer(32, 32),
            nn.Conv2d(32, 8 * 3, 1),
        )
        nn.init.normal_(self.update[-1].weight, std=0.034)
        nn.init.zeros_(self.update[-1].bias)

    def forward(self, x, family, center):
        b, h = x.shape[:2]
        z, large, small, early = self.prior(x, family, center)
        p = z.softmax(-1)
        mu = (p * net.XX).sum(-1)
        diff = net.XX - mu[..., None]
        width = (p * diff.square()).sum(-1).clamp(min=0.01).sqrt()
        motion = rn.difference(center)
        angles = torch.bmm(self.prior.prior.projection[family], mu)
        adjacent = mu[torch.arange(b)[:, None, None], self.adj[family]]
        neighbors = (adjacent - mu[:, :, None, :]) * 0.12
        alpha = z.logsumexp(-1) - math.log(net.WIDTH)
        two = small.sigmoid()
        four = large.sigmoid()
        early_mean = (early.softmax(-1) * net.XX).sum(-1)
        abspos = mu + center[:, None, :]
        vec = [
            mu / 15.0,
            (mu - angles) * 0.20,
            alpha * 0.23,
            p.amax(-1) * 2.1,
            width * 0.17,
            (mu - early_mean) * 0.55,
            two.amax(-1),
            four.amax(-1),
            two.mean(-1) * 5.0,
            four.mean(-1) * 5.0,
            F.pad(abspos[:, :, 1:] - abspos[:, :, :-1], (1, 0)) * 0.27,
            F.pad(abspos[:, :, 4:] - abspos[:, :, :-4], (2, 2)) * 0.15,
            F.pad(abspos[:, :, 16:] - abspos[:, :, :-16], (8, 8)) * 0.085,
            *neighbors.unbind(2),
        ]
        layout = self.prior.prior.condition[family][:, :, None].expand(-1, -1, h)
        features = torch.cat([*vec, 0.22 * motion, layout], 1).clamp(-3, 3)
        potential, offset, scale, confidence, depth = self.time(features).chunk(5, 1)
        estimate = mu + 5.0 * offset.tanh()
        coord = (net.XX - estimate[..., None]) / (5.0 + 2.5 * scale[..., None].tanh())
        local = (1.0 + coord.square()).reciprocal()
        r = local * (1.0 + 0.5 * confidence[..., None].tanh())
        tile = self.embed(x.long()).reshape(b, h, net.WIDTH, 16).permute(0, 3, 1, 2)
        env = layout[..., None].expand(-1, -1, -1, net.WIDTH)
        combined = torch.cat(
            (
                z.clamp(-9.0, 9.0) * 0.24,
                p * 4.0,
                two,
                four,
                r,
                coord.tanh(),
                depth[..., None].tanh() * local,
                tile,
                env,
            ),
            1,
        )
        a, b1, c1 = self.update(
            combined.contiguous(memory_format=torch.channels_last)
        ).chunk(3, 1)
        return (
            (z + a).contiguous(),
            (large + b1).contiguous(),
            (small + c1).contiguous(),
            alpha * 0.36 + potential,
            estimate,
        )


def loss(output, y, center, style):
    z, large, small, visible, estimate = output
    valid, d2, dist = rn.distances(y, center)
    t = (-d2 / (2.0 * 1.09**2)).softmax(-1)
    wide = ((15.55 - dist) * 0.30).sigmoid()
    narrow = ((3.85 - dist) * 0.72).sigmoid()
    logmass = z.log_softmax(-1)
    hit = (logmass.exp() * wide).sum(-1)
    score = large.sigmoid()
    prec = (score * wide).sum(-1)
    dice = 2 * prec / (score.sum(-1) + wide.sum(-1) + 0.01)
    query = y.nan_to_num(0.0)
    miss = 1.0 - valid
    weight = 0.21 + 1.7 * wide + 1.6 * wide * (1.0 - wide)
    loc = -(logmass * t).sum(-1) - 1.98 * hit
    close = F.smooth_l1_loss(estimate, query, reduction="none", beta=2.0).clamp(
        max=12.0
    )

    def cover(e, label):
        loss = F.binary_cross_entropy_with_logits(e, label, reduction="none")
        return (loss * weight * valid[..., None]).sum() / (
            weight * valid[..., None]
        ).sum().clamp(min=1.0)

    # Visibility is infrequent and has long stretches of one class.
    present = (torch.arange(8)[None, :, None] < 7 + (style > 0)[:, None, None]).float()
    err = F.binary_cross_entropy_with_logits(visible, valid, reduction="none")
    vis = (err * (1.0 + miss * 2.5) * present).mean()
    heat = F.binary_cross_entropy_with_logits(
        z.logsumexp(-1) - math.log(net.WIDTH), valid
    )
    base = ((loc + 0.06 * close - 0.62 * dice) * valid).mean()
    obj = (
        base
        + 2.75 * cover(large, wide)
        + 1.05 * cover(small, narrow)
        + 0.68 * vis
        + 0.12 * heat
    )
    return obj, (dice * valid).sum() / valid.sum().clamp(min=1.0), vis


def train(a):
    start = time.monotonic()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    cp = torch.load(a.init, map_location="cpu", weights_only=True)
    model = Echo(cp["width"]).to(memory_format=torch.channels_last)
    model.prior.load_state_dict(cp["state"])
    x, y, family, blocks, names, center = orbit_net.data(a.root, a.order, a.limit, True)
    print(f"{len(x)} strips from {len(names)} wells in {time.monotonic() - start:.1f}s")
    avg = copy.deepcopy(model).eval()
    sampler = coherent.generate(blocks, np.random.default_rng(a.seed), a.batch, 2)
    slow = list(model.prior.parameters())
    fast = [q for k, q in model.named_parameters() if not k.startswith("prior.")]
    opt = torch.optim.AdamW(
        [{"params": slow}, {"params": fast}], lr=a.lr, fused=True, weight_decay=0.017
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, [0.21 * a.lr, a.lr], total_steps=a.steps, pct_start=0.115
    )
    stats = []
    for step in range(1, a.steps + 1):
        ix = next(sampler)
        xx, yy, cc = rn.crop(x, y, center, ix, a.rows)
        opt.zero_grad(set_to_none=True)
        out = model(xx, family[ix], cc)
        err, dice, vis = loss(out, yy, cc, family[ix])
        err.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        scheduler.step()
        with torch.no_grad():
            for p, q in zip(avg.state_dict().values(), model.state_dict().values()):
                if p.is_floating_point():
                    p.lerp_(q, max(0.011, 1.0 / step))
        stats.append((float(err.detach()), float(dice.detach()), float(vis.detach())))
        if step in (1, 15, 100, a.steps) or step % 300 == 0:
            values = np.mean(stats, axis=0)
            if not np.isfinite(values).all():
                raise ArithmeticError("Nonfinite loss")
            print(
                f"{step}/{a.steps} loss {values[0]:.5f} dice {values[1]:.5f} vis {values[2]:.5f} {time.monotonic() - start:.1f}s"
            )
            stats = []
        if step == a.steps or step % 1200 == 0:
            tmp = a.model.with_suffix(".tmp")
            torch.save(
                dict(
                    width=cp["width"],
                    state=avg.state_dict(),
                    train=names,
                    steps=step,
                    seed=a.seed,
                    batch=a.batch,
                    rows=a.rows,
                    lr=a.lr,
                    init=a.init.name,
                    threads=a.threads,
                ),
                tmp,
            )
            tmp.replace(a.model)


@torch.inference_mode()
def predict(a):
    cp = torch.load(a.model, map_location="cpu", weights_only=True)
    model = Echo(cp["width"]).to(memory_format=torch.channels_last)
    model.load_state_dict(cp["state"])
    model.eval()
    files = {f.stem: f for f in a.root.glob("*.npz")}
    if set(files) & set(cp["train"]):
        raise ValueError("Training overlap")
    table = pd.read_parquet(a.measures)
    a.out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    n = 0
    eligible = table.pure > 0.90
    if a.faded:
        # Antialiasing can lower the pure ink fraction in a standard layout.
        # Look for repeated blue and red strokes in two separate positions.
        eligible = (
            (~eligible)
            & (table.pure > 0.26)
            & (table.mean_B11 > 0.012)
            & (table.mean_R11 > 0.012)
            & (table.mean_G0 > 0.40)
        )
    for rec in table[table.id.isin(files) & eligible].itertuples():
        file = files[rec.id]
        dest = a.out / file.name
        if dest.is_file():
            continue
        family = azimuth.layout(rec)
        with np.load(file) as z:
            center = torch.from_numpy(z["center"]).float()
        raw = torch.from_numpy(np.load(file.with_suffix(".npy")))
        result = []
        for j in range(0, len(raw), a.batch):
            x = raw[j : j + a.batch, :, 16:-16]
            c = center[j : j + a.batch]
            pos, wide, small, vis, mean = [], [], [], [], []
            for axes in ([], [1, 2], [2], [1])[: a.views]:
                y = c.flip(1) if 1 in axes else c
                scores = model(
                    x.flip(axes),
                    torch.full((len(x),), family, dtype=torch.long),
                    -y if 2 in axes else y,
                )
                for q, storage in zip(scores[:3], (pos, wide, small)):
                    storage.append(q.flip([i + 1 for i in axes]))
                v, r = scores[3:]
                if 2 in axes:
                    r = -1.0 - r
                vis.append(v.flip(2) if 1 in axes else v)
                mean.append(r.flip(2) if 1 in axes else r)
            z = torch.stack(pos)
            v = torch.stack(vis).sigmoid().mean(0)
            stats, _ = scan_pens.stats(z, torch.ones((1, len(x), 1)))
            prob = torch.stack(wide).sigmoid().mean(0)
            heat = (
                prob * 0.84
                + 0.12 * torch.stack(small).sigmoid().mean(0)
                + 0.04 * z.softmax(-1).mean(0)
            )
            peak, k = heat.max(-1)
            mid = k.clamp(1, net.WIDTH - 2)
            u, m, t = heat.gather(-1, mid[..., None] + torch.arange(-1, 2)).unbind(-1)
            smooth = net.XX[k] + ((t - u) / (2 * m - u - t).clamp(min=1.0e-5)).clamp(
                -1.0, 1.0
            )
            extra = torch.stack(
                [
                    smooth,
                    peak,
                    v,
                    torch.stack(mean).mean(0),
                    torch.stack(vis).std(0, unbiased=False),
                ],
                -1,
            )
            result.append(np.concatenate([stats, extra.half().numpy()], axis=-1))
        with dest.with_suffix(".tmp").open("wb") as f:
            values = np.concatenate(result)
            np.savez(
                f,
                trace=values[..., :6],
                position=values[..., :6],
                extra=values[..., 6:],
                family=family,
            )
        dest.with_suffix(".tmp").replace(dest)
        n += len(raw)
        if n % 500 < len(raw):
            print(f"{n} strips in {time.monotonic() - start:.1f}s")
    print(f"Predicted {n} strips in {time.monotonic() - start:.1f}s")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--init", type=Path)
    p.add_argument("--order", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--measures", type=Path)
    p.add_argument("--faded", action="store_true")
    p.add_argument("--seed", type=int, default=200381)
    p.add_argument("--threads", type=int, default=21)
    p.add_argument("--steps", type=int, default=10200)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--rows", type=int, default=320)
    p.add_argument("--limit", type=int)
    p.add_argument("--lr", type=float, default=0.00165)
    p.add_argument("--views", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    (predict if a.out else train)(a)


if __name__ == "__main__":
    main()
