"""Joint tracing of up to nine overlapping logs with order-free assignment.

Only RGB image strips are inputs. A target channel is one annotated trajectory.
In training each ground-truth channel is matched once across all 1,600 rows.
"""

import argparse
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
import torch.nn.functional as F

import groups as g
import dense


WIDTH = 48
K = g.N
S = g.H
XX = torch.arange(WIDTH, dtype=torch.float32) * 2.0 - WIDTH + 0.5
PALETTE = torch.from_numpy(dense.palette())


def layer(a, b, step=1, dil=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, stride=step, padding=(dil, 1), dilation=(dil, 1), bias=False),
        nn.BatchNorm2d(b),
        nn.SiLU(),
    )


class Up(nn.Module):
    def __init__(self, n, m):
        super().__init__()
        self.fuse = nn.Sequential(layer(n + m, m), layer(m, m))

    def forward(self, x, skip):
        return self.fuse(torch.cat([F.interpolate(x, scale_factor=2), skip], 1))


class Net(nn.Module):
    def __init__(self, c=16, full=False):
        super().__init__()
        self.inp = nn.Sequential(layer(12 if full else 6, c), layer(c, c))
        self.d1 = nn.Sequential(layer(c, 2 * c, 2), layer(2 * c, 2 * c))
        self.d2 = nn.Sequential(layer(2 * c, 3 * c, 2), layer(3 * c, 3 * c))
        self.d3 = nn.Sequential(
            layer(3 * c, 4 * c, 2),
            layer(4 * c, 4 * c),
            layer(4 * c, 4 * c, dil=2),
            layer(4 * c, 4 * c, dil=4),
        )
        self.u2 = Up(4 * c, 3 * c)
        self.u1 = Up(3 * c, 2 * c)
        self.u0 = Up(2 * c, c)
        self.head = nn.Conv2d(c, K, 1)
        self.count = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * c, K + 1))

    def forward(self, x):
        b, h, _, channels = x.shape
        if channels == 2:
            x = PALETTE[x.long()]
        x = (x.float() / 127.5 - 1.0).reshape(b, h, WIDTH, -1).permute(0, 3, 1, 2)
        e0 = self.inp(x)
        e1 = self.d1(e0)
        e2 = self.d2(e1)
        e3 = self.d3(e2)
        y = self.u0(self.u1(self.u2(e3, e2), e1), e0)
        return self.head(y), self.count(e3)


def dataset(folder, tag, min_count, seed, limit, subset=None, full=False):
    frame = pd.read_csv(folder / (tag + ".csv"), dtype={"id": str})
    frame = frame[frame["count"] >= min_count]
    if subset is not None:
        frame = frame[frame.id.isin(subset)]
    if limit and limit < len(frame):
        frame = frame.sample(n=limit, random_state=seed)
    frame = frame.sort_values(["tag", "id", "idx"]).reset_index(drop=True)
    height = dense.N if full else S
    x = np.empty((len(frame), height, g.WD, 2 if full else 3), np.uint8)
    y = np.empty((len(frame), K, height), np.float32)
    for (k, well), part in frame.groupby(["tag", "id"]):
        data = folder / k
        x[part.index] = np.load(data / (well + ".npy"), mmap_mode="r")[part.idx]
        with np.load(data / (well + ".npz")) as z:
            y[part.index] = z["labels" if full else "prior"][part.idx]
    print(f"{tag} {len(frame)} bundles in {frame.id.nunique()} wells", flush=True)
    return torch.from_numpy(x), torch.from_numpy(y), frame


def augment(x, y):
    # Translation and mild drift prevent reliance on the training crop centre.
    b, h = x.shape[:2]
    shift = torch.randn(b, 1, 1) * 5.0 + F.interpolate(torch.randn(b, 1, 15) * 2.0, size=h, mode="linear")
    shift = shift.round().clamp_(-14, 14).long().view(b, h)
    col = torch.arange(2 * WIDTH) + (g.HALF - WIDTH) + shift[..., None]
    x = x[torch.arange(b)[:, None, None], torch.arange(h)[:, None], col]
    y = y - shift[:, None, :]
    if np.random.rand() < 0.5:
        x, y = x.flip(2), -1.0 - y
    if np.random.rand() < 0.5:
        x, y = x.flip(1), y.flip(2)
    return x, y


def train_loss(pred, cnt, y):
    h = pred.shape[2]
    keep = y.abs() < WIDTH - 1.0
    used = keep.sum(-1) > h * 0.3
    safe = y.nan_to_num(0)
    # Soft targets at the two pixel-centre resolution.
    mass = (-0.5 * ((XX - safe[..., None]) / 1.55).square()).softmax(-1) * keep[..., None]
    logits = pred.contiguous()
    logprob = F.log_softmax(logits, dim=-1)
    exist = torch.logsumexp(logits, dim=-1) - math.log(WIDTH)
    # Costs have shape batch x target x predicted channel. An unused
    # trajectory contributes only the likelihood of the empty state.
    pair = -torch.bmm(mass.flatten(2), logprob.flatten(2).transpose(1, 2))
    pair = pair / keep.sum(-1, keepdim=True).clamp(min=1.0)
    vis = F.softplus(exist).mean(-1)[:, None, :] - torch.bmm(keep.float(), exist.transpose(1, 2)) / h
    total = pair + 0.55 * vis
    assignment = torch.from_numpy(np.stack([linear_sum_assignment(t)[1] for t in total.detach().numpy()]))
    match = total.gather(2, assignment[..., None]).mean()
    return match + 0.12 * F.cross_entropy(cnt, used.sum(1))


def fit(a):
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    X, Y, frame = dataset(a.folder, "train", a.min_count, a.seed, a.limit, full=a.full_pixels)
    assert set(frame.tag) <= {f"b{i:02d}" for i in range(1, 12)}
    model = Net(a.width, a.full_pixels).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.015, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0035, total_steps=a.steps, pct_start=0.09)
    start = time.time()
    order = np.empty(0)
    losses = []
    for k in range(1, a.steps + 1):
        if len(order) < a.batch:
            order = rng.permutation(len(X))
        ids, order = torch.from_numpy(order[: a.batch]), order[a.batch :]
        x, y = augment(X.index_select(0, ids), Y.index_select(0, ids))
        opt.zero_grad(set_to_none=True)
        pred, cnt = model(x)
        loss = train_loss(pred, cnt, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if k in (10, 50, 100) or k % 250 == 0 or k == a.steps:
            if not np.isfinite(np.mean(losses)):
                raise ValueError("Non-finite loss")
            print(
                f"step {k}/{a.steps}  loss {np.mean(losses):.5f}  elapsed {time.time() - start:.1f}s",
                flush=True,
            )
            losses = []
        if k % 1000 == 0 or k == a.steps:
            tmp = a.model.with_suffix(".tmp")
            torch.save(
                {
                    "state": model.state_dict(),
                    "width": a.width,
                    "steps": k,
                    "seed": a.seed,
                    "full": a.full_pixels,
                },
                tmp,
            )
            tmp.replace(a.model)


@torch.inference_mode()
def dense_paths(logits):
    """Decode before downsampling, retaining confidence and subpixel positions."""
    confidence = (torch.logsumexp(logits, -1) - math.log(WIDTH)).sigmoid()
    z = F.pad(logits.softmax(-1), (3, 3))
    q = sum(h * z[..., u : u + WIDTH] for u, h in enumerate((0.09, 0.50, 0.91, 1.0, 0.91, 0.50, 0.09)))
    peak, idx = q.max(-1)
    indices = idx.clamp(1, WIDTH - 2)[..., None] + torch.arange(-1, 2)
    left, mid, right = q.gather(-1, indices).unbind(-1)
    coord = XX[idx] + ((right - left) / (2 * mid - left - right).clamp(min=1.0e-5)).clamp(-1.0, 1.0)
    return torch.stack((coord, peak * confidence), -1).numpy().astype(np.float16)


@torch.inference_mode()
def infer(a):
    state = torch.load(a.model, map_location="cpu", weights_only=True)
    full = state.get("full", False)
    net = Net(state["width"], full).to(memory_format=torch.channels_last)
    net.load_state_dict(state["state"])
    net.eval()
    print(f"Loaded step {state['steps']}")
    X, _, frame = dataset(a.folder, a.tag, 4, a.seed, None, full=full)
    start = time.time()
    a.out.mkdir(exist_ok=True, parents=True)
    for (tag, key), sub in frame.groupby(["tag", "id"]):
        out, count, trace = [], [], []
        for x in torch.split(X[sub.index.to_numpy(copy=True)], a.batch):
            x = x[:, :, g.HALF - WIDTH : g.HALF + WIDTH]
            if a.reflect:
                x = x.flip(2)
            if a.reverse:
                x = x.flip(1)
            p, c = net(x)
            if a.reflect:
                p = p.flip(3)
            if a.reverse:
                p = p.flip(2)
            if full:
                trace.append(dense_paths(p))
                # Register exactly to the four-row profile grid.
                p = p[:, :, 1::2]
            out.append(p.numpy().astype(np.float16))
            count.append(c.softmax(1).numpy())
        extra = {"trace": np.concatenate(trace)} if trace else {}
        np.savez(a.out / (key + ".npz"), raw=np.concatenate(out), count=np.concatenate(count), **extra)
    print(f"Saved {len(X)} bundles in {time.time() - start:.1f}s")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--tag", choices=("train", "validation", "test"), default="train")
    p.add_argument("--out", type=Path)
    p.add_argument("--threads", type=int, default=24)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--seed", type=int, default=517)
    p.add_argument("--limit", type=int)
    p.add_argument("--min-count", type=int, default=5)
    p.add_argument("--reflect", action="store_true")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--full-pixels", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    if a.tag == "train":
        fit(a)
    else:
        infer(a)


if __name__ == "__main__":
    main()
