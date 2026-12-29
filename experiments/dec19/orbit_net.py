"""Angular context for resolving overlapping sector logs.

The first network estimates each pen from the scanned pixels. The second
receives the likely positions of each pen from its circular neighbours. Its
residuals can distinguish nearby curves even when they share the same ink.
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
import graphite
import groupnet as net
import scan_pens


def angular():
    # Estimate each pen from the other observed ones by ridge regression
    # on a constant plus sine and cosine terms at 45 degree intervals.
    matrices = []
    for layout in range(3):
        order = azimuth.ORDERS[int(layout == 2)].argsort()
        theta = np.pi * order / 4
        X = np.stack([np.ones(8), np.cos(theta), np.sin(theta)], 1)
        A = np.zeros((8, 8))
        for i in range(8):
            active = (np.arange(8) != i) & (np.arange(8) < (8 if layout else 7))
            W = X[active]
            A[i, active] = X[i] @ np.linalg.solve(
                W.T @ W + np.diag([0.001, 0.12, 0.12]), W.T
            )
        matrices.append(A)
    return torch.tensor(np.array(matrices), dtype=torch.float32)


class Orbit(nn.Module):
    def __init__(self, c=16):
        super().__init__()
        self.backbone = graphite.Model(c)
        self.register_buffer("projection", angular())
        self.register_buffer("condition", torch.eye(3))
        self.correction = nn.Sequential(
            nn.Conv2d(8 * 4 + 3 + c, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            net.layer(32, 32),
            net.layer(32, 32, dil=3),
            net.layer(32, 24, dil=5),
            net.layer(24, 24),
            nn.Conv2d(24, 8, 1),
        )
        nn.init.normal_(self.correction[-1].weight, std=0.03)
        nn.init.zeros_(self.correction[-1].bias)
        self.modulate = nn.Embedding(3, c * 2)
        nn.init.zeros_(self.modulate.weight)

    def forward(self, x, style, features=False):
        b, h = x.shape[:2]
        g = self.backbone
        m = g.ink[x.long()].reshape(b, h, net.WIDTH, 16).permute(0, 3, 1, 2)
        e0 = g.inp(m)
        gain, bias = self.modulate(style).view(b, -1, 1, 1).chunk(2, 1)
        e1 = g.d1((1 + gain) * e0 + bias)
        e2 = g.d2(e1)
        e3 = g.d3(e2)
        hint = ((style > 0).float() * 2 - 1)[:, None]
        z = e3 + g.ext(e3)
        a, r = g.context(torch.cat((z.mean((-1, -2)), hint), 1)).chunk(2, 1)
        z = z * (1.0 + a.tanh()[:, :, None, None]) + r[:, :, None, None]
        v = g.u0(g.u1(g.u2(z, e2), e1), e0)
        v = v + g.fine(v)
        pred = (g.head(v) + g.pen(hint)[:, :, None, None])[:, :8]
        scores = pred.contiguous()
        p = (scores * 0.92).softmax(-1)
        mu = (p * net.XX).sum(-1)
        est = torch.bmm(self.projection[style], mu)
        d = net.XX - est[..., None]
        signed = (d * 0.16).tanh()
        radial = (1.0 + 0.06 * d.square()).reciprocal()
        design = self.condition[style][:, :, None, None].expand(-1, -1, h, net.WIDTH)
        u = torch.cat(
            [v, p * 4.0, scores.clamp(-9, 9) * 0.24, signed, radial, design], 1
        ).contiguous(memory_format=torch.channels_last)
        final = scores + self.correction(u)
        if features:
            return final, scores, v
        return final, scores


def data(root, order, limit, with_center=False):
    table = pd.read_parquet(order)
    table = table[
        (table.angle > 0.14)
        & (table.quality > 1.05)
        & (table.n == 7 + (table["style"] > 0).astype(int))
    ]
    if limit:
        table = table[table.id.isin(sorted(table.id.unique())[:limit])]
    table = table.reset_index(drop=True)
    n = len(table)
    xx = np.empty((n, 800, 128, 2), np.uint8)
    yy = np.full((n, 8, 800), np.nan, np.float32)
    if with_center:
        center = np.empty((n, 800), np.float32)
    for key, t in table.groupby("id"):
        with np.load(root / (key + ".npz")) as z:
            if str(z["tag"]) not in {f"b{i:02d}" for i in range(1, 12)}:
                raise ValueError("Unexpected training label")
            y = z["labels"]
            if with_center:
                center[t.index] = z["center"][t.row.to_numpy()]
        img = np.load(root / (key + ".npy"), mmap_mode="r")
        xx[t.index] = img[t.row.to_numpy()]
        ids = t[[f"p{k}" for k in range(8)]].to_numpy()
        s, m = np.nonzero(ids >= 0)
        yy[t.index.to_numpy()[s], m] = y[t.row.to_numpy()[s], ids[s, m]]
    blocks = [t.index.to_numpy() for _, t in table.groupby(["id", "block"])]
    result = (
        torch.from_numpy(xx),
        torch.from_numpy(yy),
        torch.tensor(table["style"].to_numpy()),
        blocks,
        sorted(table.id.unique()),
    )
    return (*result, torch.from_numpy(center)) if with_center else result


def loss(logit, y, aux):
    valid = y.abs() < net.WIDTH - 1
    known = valid.float()
    dist = (net.XX - y.nan_to_num(0.0)[..., None]).square()
    mass = (-dist / (2 * 1.25**2)).softmax(-1)
    within = torch.sigmoid((17.0 - dist) / 5.5)

    def measure(z):
        scores = z.log_softmax(-1)
        near = (scores.exp() * within).sum(-1)
        ce = -(scores * mass).sum(-1)
        coverage = (near * known).sum(-1) / known.sum(-1).clamp(min=1.0)
        # Put extra weight on a likely ID swap at a long intersection.
        cost = ((ce - 1.55 * near) * known).mean() + 0.6 * ((1 - coverage) ** 2).mean()
        active = z.logsumexp(-1) - math.log(net.WIDTH)
        return cost + 0.35 * F.binary_cross_entropy_with_logits(active, known), near

    primary, near = measure(logit.contiguous())
    other, _ = measure(aux)
    return primary + 0.27 * other, (known * near).sum() / known.sum().clamp(min=1.0)


def train(a):
    start = time.monotonic()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    cp = torch.load(a.init, weights_only=True, map_location="cpu")
    model = Orbit(cp["width"]).to(memory_format=torch.channels_last)
    model.backbone.load_state_dict(cp["state"])
    avg = copy.deepcopy(model).eval()
    x, y, types, blocks, ids = data(a.root, a.order, a.limit)
    print(f"{len(x)} strips from {len(ids)} wells {time.monotonic() - start:.1f}s")
    sampler = coherent.generate(blocks, rng, a.batch, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.018, fused=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, total_steps=a.steps, pct_start=0.08
    )
    stats = []
    for i in range(1, a.steps + 1):
        idx = next(sampler)
        xx, yy = coherent.augment(x, y, idx, a.rows)
        opt.zero_grad(set_to_none=True)
        pred, prior = model(xx, types[idx])
        err, hit = loss(pred, yy, prior)
        err.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        scheduler.step()
        with torch.no_grad():
            for p, q in zip(avg.state_dict().values(), model.state_dict().values()):
                if p.is_floating_point():
                    p.lerp_(q, max(0.011, 1.0 / i))
        stats.append((err.item(), hit.item()))
        if i in (1, 20, 100, a.steps) or i % 400 == 0:
            z, h = np.mean(stats, 0)
            print(
                f"{i}/{a.steps} loss {z:.5f} hit {h:.4f} {time.monotonic() - start:.1f}s"
            )
            if not np.isfinite(z):
                raise ArithmeticError("Nonfinite objective")
            stats = []
        if i % 2000 == 0 or i == a.steps:
            temp = a.model.with_suffix(".tmp")
            torch.save(
                dict(
                    train=ids,
                    backbone=cp["train"],
                    state=avg.state_dict(),
                    width=cp["width"],
                    steps=i,
                    seed=a.seed,
                    batch=a.batch,
                    threads=a.threads,
                    rows=a.rows,
                    lr=a.lr,
                    initial=a.init.name,
                ),
                temp,
            )
            temp.replace(a.model)


@torch.inference_mode()
def infer(a):
    z = torch.load(a.model, weights_only=True, map_location="cpu")
    model = Orbit(z["width"]).to(memory_format=torch.channels_last)
    model.load_state_dict(z["state"])
    model.eval()
    a.out.mkdir(exist_ok=True, parents=True)
    features = pd.read_parquet(a.measures)
    files = {f.stem: f for f in a.root.glob("*.npz")}
    if (set(z["train"]) | set(z["backbone"])) & set(files):
        raise ValueError("Overlap in models")
    start = time.monotonic()
    n = 0
    for r in features[features.id.isin(files) & (features.pure > 0.9)].itertuples():
        file = files[r.id]
        raw = np.load(file.with_suffix(".npy"))
        family = azimuth.layout(r)
        traces = []
        for batch in torch.from_numpy(raw).split(a.batch):
            layers = []
            for axes in ([], [1, 2], [2], [1])[: a.views]:
                pix = batch[:, :, 16:-16]
                if axes:
                    pix = pix.flip(axes)
                pred, _ = model(pix, torch.full((len(pix),), family, dtype=torch.long))
                layers.append(pred.flip([i + 1 for i in axes]) if axes else pred)
            trace, _ = scan_pens.stats(
                torch.stack(layers), torch.ones((1, len(batch), 1))
            )
            traces.append(trace)
        np.savez(a.out / file.name, trace=np.concatenate(traces), family=family)
        n += len(raw)
        if n % 500 < len(raw):
            print(f"{n} strips in {time.monotonic() - start:.1f}s")
    print(
        f"Completed {n} strips at step {z['steps']} in {time.monotonic() - start:.1f}s"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--order", type=Path)
    p.add_argument("--init", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--steps", type=int, default=16000)
    p.add_argument("--rows", type=int, default=320)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.0019)
    p.add_argument("--threads", type=int, default=19)
    p.add_argument("--seed", type=int, default=19125)
    p.add_argument("--views", type=int, default=4, choices=[1, 2, 4])
    p.add_argument("--out", type=Path)
    p.add_argument("--measures", type=Path)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    if a.out:
        infer(a)
    else:
        train(a)
