"""Identify the traced lines, their union and the number of curves on a scale."""

import argparse
import copy
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import coherent
from panels import K, H, W, C

BITS = torch.arange(1 << K)[:, None].bitwise_and(1 << torch.arange(K)).gt(0).float()


def conv(a, b, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, stride=s, padding=k // 2, bias=False),
        nn.BatchNorm2d(b),
        nn.SiLU(),
    )


class Up(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.module = nn.Sequential(conv(a + b, b), conv(b, b))

    def forward(self, x, short):
        return self.module(
            torch.cat(
                (F.interpolate(x, size=short.shape[-2:], mode="nearest"), short), 1
            )
        )


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.module = nn.Sequential(
            conv(c, c), nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        )
        nn.init.constant_(self.module[-1].weight, 0.25)

    def forward(self, x):
        return F.silu(x + self.module(x))


class PanelNet(nn.Module):
    def __init__(self, c=24):
        super().__init__()
        self.first = nn.Sequential(conv(C * 4, c), Residual(c))
        self.d1 = nn.Sequential(conv(c, 2 * c, 3, 2), Residual(2 * c))
        self.d2 = nn.Sequential(
            conv(2 * c, 3 * c, 3, 2), Residual(3 * c), Residual(3 * c)
        )
        self.d3 = nn.Sequential(
            conv(3 * c, 5 * c, 3, 2), Residual(5 * c), Residual(5 * c), Residual(5 * c)
        )
        self.u2 = Up(5 * c, 3 * c)
        self.u1 = Up(3 * c, 2 * c)
        self.u0 = Up(2 * c, c)
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.count = nn.Linear(5 * c, K + 1)
        self.gate = nn.Linear(5 * c, 2 * c)
        self.head = nn.Sequential(nn.Conv2d(c, (K + 1) * 4, 1), nn.PixelShuffle(2))
        self.row = nn.Conv1d(3 * c, K + 1, 1)

    def forward(self, x):
        # Pack each 2 x 2 square into channels before the first convolution.
        z = (
            x.reshape(len(x), H // 2, 2, W // 2, 2, C)
            .transpose(2, 3)
            .reshape(len(x), H // 2, W // 2, 4 * C)
        )
        x0 = self.first(z.float().div_(127.5).sub_(1.0).permute(0, 3, 1, 2))
        x1 = self.d1(x0)
        x2 = self.d2(x1)
        x3 = self.d3(x2)
        summary = self.pool(x3)
        a, b = self.gate(summary).view(len(x), -1, 1, 1).chunk(2, 1)
        u2 = self.u2(x3, x2)
        u0 = self.u0(self.u1(u2, x1), x0)
        y = self.head((1 + 0.5 * a.tanh()) * u0 + b)
        return y, self.count(summary), self.row(u2.mean(-1))


def loss_fn(p, c, r, m):
    # All operations for the matching are on the small slot-by-slot matrices.
    v = m < 128
    gt = BITS[(m & 31).long()].permute(0, 3, 1, 2)
    gt = torch.cat([gt, gt.amax(1, keepdim=True)], 1).flatten(2)
    valid = v.flatten(1)[:, None].float()
    denom = valid.sum(-1).clamp_min(1.0)
    logits = p.contiguous().flatten(2)
    hit = logits.sigmoid() * valid
    mass = hit.sum(2)
    support = gt.sum(2)
    inter = torch.bmm(hit, gt.transpose(1, 2))
    f = (2 * inter + 1) / (mass[:, :, None] + support[:, None, :] + 1)
    bce = (F.softplus(logits) * valid).sum(2)[:, :, None] - torch.bmm(
        logits, gt.transpose(1, 2)
    )
    visible = support > 0
    agg = (1 - f) * visible[:, None, :] + 5 * bce / denom[:, :, None]
    order = coherent.assign(agg[:, :K, :K].float())
    matched = agg[:, :K, :K].gather(2, order[..., None]).squeeze(-1)
    main = (matched.sum(1) / (1 + visible[:, :K].sum(1))).mean() + 0.60 * agg[
        :, -1, -1
    ].mean()
    active = gt[:, :K].view(len(gt), K, H, W).amax(3)
    count = (active.sum(2) > 0.48 * v[:, :, 0].sum(1)[:, None]).sum(1)
    local = active.reshape(len(gt), K, -1, 8).mean(-1).gt(0.45).sum(1)
    keep = v[:, :, 0].reshape(len(gt), -1, 8).float().mean(2)
    rows = (F.cross_entropy(r, local, reduction="none") * keep).mean()
    loss = main + 0.19 * F.cross_entropy(c, count) + 0.11 * rows
    metrics = torch.stack(
        [
            loss.detach(),
            f[:, -1, -1].detach().mean(),
            (c.argmax(1) == count).float().mean(),
        ]
    )
    return loss, metrics


def dataset(folder, limit=None):
    names = sorted(folder.glob("*.npz"))[:limit]
    sizes = [len(np.load(file)["meta"]) for file in names]
    total = sum(sizes)
    x = np.empty((total, H, W, C), np.uint8)
    labels = np.empty((total, H, W), np.uint8)
    starts = np.cumsum([0] + sizes)
    for path, i, j in zip(names, starts, starts[1:]):
        with np.load(path) as d:
            if str(d["tag"]) not in [f"b{i:02d}" for i in range(1, 12)]:
                raise ValueError("Only batches 1-11 are used for training")
            x[i:j] = d["pixels"]
            labels[i:j] = d["labels"]
    return torch.from_numpy(x), torch.from_numpy(labels), [p.stem for p in names]


def augment(x, y, rng):
    if rng.random() < 0.5:
        x, y = x.flip(2), y.flip(2)
    if rng.random() < 0.5:
        x, y = x.flip(1), y.flip(1)
        x = x[..., [3, 4, 5, 0, 1, 2, 6, 7]]
    if rng.random() < 0.48:
        u = int(rng.integers(-4, 5))
        if u:
            x, y = x.roll(u, 2), y.roll(u, 2)
            b = slice(0, u) if u > 0 else slice(u, None)
            x[:, :, b, :7] = 255
            x[:, :, b, 7] = 0
            y[:, :, b] = 128
    return x, y


def fit(a):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    start = time.monotonic()
    x, y, ids = dataset(a.root, a.limit)
    print(
        f"Loaded {len(x)} tiles from {len(ids)} wells in {time.monotonic() - start:.1f}s"
    )
    model = PanelNet(a.width).to(memory_format=torch.channels_last)
    avg = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=0.015, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, total_steps=a.steps, pct_start=0.08
    )
    logs = []
    for i in range(1, a.steps + 1):
        idx = torch.randint(0, len(x), (a.batch,))
        data, mask = augment(x.index_select(0, idx), y.index_select(0, idx), rng)
        opt.zero_grad(set_to_none=True)
        pred, c, r = model(data)
        loss, metric = loss_fn(pred, c, r, mask)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 4.0)
        opt.step()
        schedule.step()
        with torch.no_grad():
            for u, v in zip(avg.state_dict().values(), model.state_dict().values()):
                if u.is_floating_point():
                    u.lerp_(v, max(0.009, 1 / i))
        logs.append(metric.numpy())
        if i in (1, 12, 50, 100, a.steps) or i % 400 == 0:
            loss, dice, acc = np.mean(logs, axis=0)
            if not np.isfinite(loss):
                raise ArithmeticError("Nonfinite loss")
            print(
                f"{i}/{a.steps} loss {loss:.5f}, union Dice {dice:.3f}, count {acc:.3f} {time.monotonic() - start:.1f}s"
            )
            logs = []
        if i % 2000 == 0 or i == a.steps:
            tmp = a.model.with_suffix(".pt.tmp")
            torch.save(
                dict(
                    state=avg.state_dict(),
                    width=a.width,
                    train=ids,
                    steps=i,
                    seed=a.seed,
                    batch=a.batch,
                    threads=a.threads,
                    lr=a.lr,
                ),
                tmp,
            )
            tmp.replace(a.model)


@torch.inference_mode()
def infer(a):
    cp = torch.load(a.model, map_location="cpu", weights_only=True)
    net = PanelNet(cp["width"]).to(memory_format=torch.channels_last)
    net.load_state_dict(cp["state"])
    net.eval()
    files = sorted(a.root.glob("*.npz"))[: a.limit]
    if set(cp["train"]) & {p.stem for p in files}:
        raise ValueError("Training/inference overlap")
    a.out.mkdir(parents=True, exist_ok=True)
    total = 0
    start = time.monotonic()
    for j, path in enumerate(files, 1):
        with np.load(path) as f:
            meta = f["meta"]
            x = torch.from_numpy(f["pixels"])
        pred, count = [], []
        for block in x.split(a.batch):
            y = []
            c = []
            for flip in (False, True)[: a.views]:
                data = block.flip(2) if flip else block
                pix, cnt, _ = net(data)
                y.append(pix.sigmoid().flip(3) if flip else pix.sigmoid())
                c.append(cnt.softmax(-1))
            # The union can be averaged across views. The individual channel
            # assignment may differ, so retain separate predictions for it.
            pred.append(torch.stack(y, 1).mul(255).round().byte().numpy())
            count.append(torch.stack(c).mean(0).numpy())
        np.savez(
            a.out / path.name,
            meta=meta,
            maps=np.concatenate(pred),
            counts=np.concatenate(count),
        )
        total += len(x)
        if j % 100 == 0 or j == len(files):
            print(f"{j} wells {total} tiles in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=14)
    p.add_argument("--threads", type=int, default=14)
    p.add_argument("--lr", type=float, default=0.0030)
    p.add_argument("--views", type=int, choices=(1, 2), default=2)
    p.add_argument("--seed", type=int, default=19102)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.out:
        infer(args)
    else:
        fit(args)
