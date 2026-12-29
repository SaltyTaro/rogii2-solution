"""Learn the two rows of a change of scale from an entire image strip."""

import argparse
import copy
from pathlib import Path
import time
from zlib import crc32

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import two_sides as ts


def layer(a, b, k=(3, 3), stride=(1, 1), d=1, act=True):
    ops = [
        nn.Conv2d(
            a,
            b,
            k,
            stride,
            padding=(k[0] // 2 * d, k[1] // 2),
            dilation=(d, 1),
            bias=False,
        ),
        nn.BatchNorm2d(b),
    ]
    if act:
        ops.append(nn.SiLU())
    return nn.Sequential(*ops)


class Depth(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.g = nn.Sequential(layer(c, c, (5, 1), d=d), layer(c, c, (1, 1), act=False))
        nn.init.constant_(self.g[1][1].weight, 0.5)

    def forward(self, x):
        return F.silu(x + self.g(x))


class Reader(nn.Module):
    def __init__(self, c=16):
        super().__init__()
        self.down = nn.Sequential(
            layer(24, c),
            layer(c, c),
            layer(c, 2 * c, stride=(1, 2)),
            layer(2 * c, 2 * c),
            layer(2 * c, 2 * c, stride=(1, 2)),
            layer(2 * c, 2 * c),
            layer(2 * c, c, k=(1, 1)),
        )
        self.meta = nn.Linear(6, c)
        self.fuse = layer(7 * c, 4 * c, k=(1, 1))
        self.blocks = nn.Sequential(*[Depth(4 * c, d) for d in [1, 2, 4, 7]])
        self.tail = nn.Sequential(
            layer(8 * c, 4 * c, k=(1, 1)),
            Depth(4 * c, 1),
            Depth(4 * c, 3),
            nn.Conv2d(4 * c, ts.LEVEL * 2, 1),
        )
        nn.init.constant_(self.tail[-1].bias, -3.0)

    def forward(self, x, m):
        n, h, _, _ = x.shape
        v = x.reshape(n, h // 2, 2, 24, 12).transpose(2, 3).reshape(n, h // 2, 24, 24)
        q = self.down(v.permute(0, 3, 1, 2))
        q = q.permute(0, 2, 3, 1).reshape(n, h // 2, 1, -1).permute(0, 3, 1, 2)
        extra = self.meta(m)[:, :, None, None].expand(-1, -1, h // 2, 1)
        u = self.fuse(torch.cat((q, extra), 1))
        v = self.blocks(u)
        z = self.tail(torch.cat((u, v), 1))
        return z.permute(0, 2, 3, 1).reshape(n, h, ts.LEVEL)


def model(c):
    return Reader(c).to(memory_format=torch.channels_last)


def load_arrays(folder):
    keys = sorted(folder.glob("*.npz"))
    xs = []
    ys = []
    meta = []
    ids = []
    check = []
    for k, p in enumerate(keys):
        with np.load(p) as d:
            x = d["x"]
            xs.append(x)
            ys.append(d["y"])
            meta.append(d["meta"])
            ids.extend([k] * len(x))
            check.extend([crc32(p.stem.encode()) % 15 == 8] * len(x))
    # Validation wells here are from b01 through b11 only.
    arrays = [torch.from_numpy(np.concatenate(q)) for q in (xs, ys, meta)]
    return arrays, np.asarray(check, bool), [p.stem for p in keys]


def description(mode, width):
    side = (width.float().clamp(80.0, 1800.0) / 380.0).log().clamp(-2.0, 2.0)
    return torch.cat(
        (F.one_hot(mode.long(), 4).float(), side[:, None], side.abs()[:, None]), dim=1
    )


def reverse(y, h, v):
    if h:
        y = y[:, :, [1, 0, 3, 2, 5, 4, 7, 6]]
    if v:
        y = y.flip(1)[:, :, [0, 1, 3, 2, 4, 5, 6, 7]]
    return y


def batch(data, ix):
    x, y, m = data
    s = m[ix]
    return (
        x[ix].float().div_(127.5).sub_(1.0),
        y[ix].float().div_(255.0),
        description(s[:, 1], s[:, 3] - s[:, 2]),
    )


def objective(z, y):
    loss = F.binary_cross_entropy_with_logits(
        z,
        y,
        reduction="none",
        pos_weight=z.new_tensor([4.0, 4.0, 5.0, 5.0, 3.0, 3.0, 1.6, 1.6]),
    )
    # Joint localisation is the primary target.
    return (loss * z.new_tensor([1.0, 1.0, 0.40, 0.40, 0.23, 0.23, 0.13, 0.13])).mean()


@torch.inference_mode()
def validate(net, arrays, ix, bsize):
    scores = []
    valid = []
    losses = []
    net.eval()
    for k in range(0, len(ix), bsize):
        x, y, m = batch(arrays, ix[k : k + bsize])
        z = net(x, m)
        losses.append(float(objective(z, y)))
        heat = z.sigmoid()[:, :, :2].transpose(1, 2)
        gt = y[:, :, :2].transpose(1, 2)
        peak = heat >= F.max_pool1d(heat, 5, 1, 2)
        ref = (gt >= F.max_pool1d(gt, 5, 1, 2)) & (gt > 0.72)
        scores.append(torch.stack([heat[peak], F.max_pool1d(gt, 5, 1, 2)[peak]], 1))
        valid.append(F.max_pool1d(heat, 5, 1, 2)[ref])
    all_pred = torch.cat(scores).numpy()
    confidence = torch.cat(valid).numpy()
    text = []
    for thr in [0.32, 0.52, 0.72, 0.86]:
        ok = all_pred[:, 0] >= thr
        p = (all_pred[ok, 1] > 0.55).sum() / max(1, ok.sum())
        r = np.mean(confidence >= thr)
        text.append(f"{thr:.2f} {p:.3f}/{r:.3f}")
    return f"{np.mean(losses):.5f} peak P/R {' '.join(text)}"


def train(a):
    t = time.monotonic()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    data, hold, keys = load_arrays(a.root)
    if a.all:
        hold[:] = False
    tr = np.flatnonzero(~hold)
    va = np.flatnonzero(hold)
    if len(va) > 3000:
        va = rng.choice(va, 3000, replace=False)
    print(
        f"{len(keys)} wells {len(tr)} train, {len(va)} check, {time.monotonic() - t:.1f}s"
    )
    net = model(a.width)
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.019, fused=True)
    steps = len(tr) // a.batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, steps * int(a.epochs), pct_start=0.075
    )
    n = 0
    for epoch in range(a.epochs):
        order = rng.permutation(tr)[: steps * a.batch].reshape(steps, a.batch)
        losses = []
        net.train()
        for ix in order:
            x, y, m = batch(data, ix)
            h, v = rng.random(2) < 0.5
            if h:
                x = x.flip(2)
            if v:
                x = x.flip(1)
            y = reverse(y, h, v)
            if rng.random() < 0.55:
                gain = float(rng.uniform(0.83, 1.18))
                x = (1.0 - gain * (1.0 - x)).clamp(-1.0, 1.0)
            opt.zero_grad(set_to_none=True)
            loss = objective(net(x, m), y)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.2)
            opt.step()
            schedule.step()
            n += 1
            with torch.no_grad():
                for p, q in zip(ema.state_dict().values(), net.state_dict().values()):
                    if p.is_floating_point():
                        p.lerp_(q, max(0.012, 1.0 / n))
            losses.append(float(loss.detach()))
            if n in (1, 25, 100, 250):
                print(
                    f"{n} steps, loss {np.mean(losses):.5f} in {time.monotonic() - t:.1f}s"
                )
        if not np.isfinite(np.mean(losses)):
            raise ArithmeticError("Nonfinite loss")
        tmp = a.model.with_suffix(".tmp")
        torch.save(
            dict(
                state=ema.state_dict(),
                train=[k for k in keys if a.all or crc32(k.encode()) % 15 != 8],
                width=a.width,
                epochs=epoch + 1,
                batch=a.batch,
                lr=a.lr,
                seed=a.seed,
                threads=a.threads,
            ),
            tmp,
        )
        tmp.replace(a.model)
        text = validate(ema, data, va, a.batch) if len(va) else ""
        print(
            f"Epoch {epoch + 1} loss {np.mean(losses):.5f} val {text} in {time.monotonic() - t:.1f}s"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--epochs", type=int, default=11)
    p.add_argument("--threads", type=int, default=17)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--seed", type=int, default=200324)
    p.add_argument("--lr", type=float, default=0.0033)
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    train(a)
