"""Joint tracing with softly assigned ink identities shared across a well.

Two traces of each colour are usually printed with distinguishable widths.
Some layouts have only one green trace. The eighth channel is free to cover
a missing or obscured ink in those layouts.
"""

import argparse
import copy
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F

import coherent as co
import dense
import groupnet as net
import groups as gp
import pens


def purity(hist):
    chromatic = hist.sum() - hist[np.arange(1, 5) * 31].sum()
    return hist[list(pens.INK)].sum() / max(1, chromatic)


def identities(sig):
    """Score ink identity from isolated rows and discriminate stroke widths."""
    n = len(sig)
    if n not in (7, 8):
        raise ValueError("Expected a seven- or eight-curve group")
    avg = sig[:, :, 2] + 0.15 * sig[:, :, 1] + 0.018 * sig[:, :, 0]
    avg /= avg[:, :, :1].clip(1)
    rate = 0.35 * avg[:, :, 1] + 0.45 * avg[:, :, 2] + 0.2 * avg[:, :, 3]
    strength = avg[:, :, 6] + 0.12 * avg[:, :, 5]
    # Choose black, blue and red pairs, plus one green. If another green
    # trace is faint or absent, the remaining curve can use the free slot.
    cost = np.zeros((n, n))
    for k, c in enumerate([0, 0, 1, 1, 3, 3, 2, 2][:n]):
        v = rate[:, c]
        width = strength[:, c]
        cost[:, k] = v
        if k == 0:
            # The first black trace is usually a continuous stroke.
            cost[:, k] += 0.20 * v - 0.05 * width
        if k == 1:
            cost[:, k] += 0.01 * width
        if k in (3, 5):
            cost[:, k] += 0.10 * width + 0.02 * v
        if k == 6:
            cost[:, k] += 0.10 * v + 0.06 * width
        if k == 7:
            cost[:, k] *= 0.74
    channel = linear_sum_assignment(-cost)[1]
    return channel


def data(root, limit, style=None):
    ylist = []
    keep = []
    blocks = []
    ids = set()
    n = 0
    for p in sorted(root.glob("*.npz"))[:limit]:
        with np.load(p) as z:
            if str(z["tag"]) not in [f"b{i:02d}" for i in range(1, 12)]:
                raise ValueError("Unexpected training batch")
            if purity(z["hist"]) < 0.91:
                continue
            slots = z["slots"]
            labels = z["labels"]
            sig = z["sig"]
        for group in np.unique(slots, axis=0):
            det = group >= 0
            if det.sum() not in (7, 8):
                continue
            rows = np.flatnonzero((slots == group).all(1))
            if len(rows) < 3:
                continue
            ink = identities(sig[rows].sum(0)[det])
            y = np.full_like(labels[rows], np.nan)
            y[:, ink] = labels[rows][:, det]
            ylist.append(y)
            keep.append((p.with_suffix(".npy"), rows))
            blocks.append(np.arange(n, n + len(rows)))
            n += len(rows)
            ids.add(p.stem)
    x = np.empty((n, dense.N, gp.WD, 2), np.uint8)
    extra = []
    for (path, rows), ix in zip(keep, blocks):
        img = np.load(path, mmap_mode="r")
        x[ix] = img[rows]
        if style:
            extra.append(np.broadcast_to(style(img), (len(rows), style.width)))
    basic = (
        torch.from_numpy(x),
        torch.from_numpy(np.concatenate(ylist)),
        blocks,
        sorted(ids),
    )
    return (*basic, torch.from_numpy(np.concatenate(extra))) if style else basic


def objective(logit, cnt, y, repeat, constrain, prior=0.28):
    b, k, n, width = logit.shape
    ok = y.abs() < net.WIDTH - 1
    visible = ok.float()
    count = ok.sum(-1)
    norm = count.clamp(min=1)
    active = count > n * 0.3
    d2 = (net.XX - y.nan_to_num(0)[..., None]).square()
    mass = (-d2 / (2 * 1.52**2)).softmax(-1) * ok[..., None]
    logit = logit.contiguous()
    lp = logit.log_softmax(-1)
    score = logit.logsumexp(-1) - np.log(width)
    matrix = (
        -torch.bmm(mass.flatten(2), lp.flatten(2).transpose(1, 2)) / norm[..., None]
    )
    vis = (
        F.softplus(score).mean(-1)[:, None, :]
        - torch.bmm(visible, score.transpose(1, 2)) / n
    )
    matrix = matrix + 0.55 * vis
    color = torch.arange(k) // 2
    ink = (color[:, None] != color[None, :]).float()
    bias = constrain * (0.72 * ink + 0.28 * (1 - torch.eye(k)))
    choice = co.assign(matrix.view(-1, repeat, k, k).mean(1) + bias).repeat_interleave(
        repeat, 0
    )

    def take(idx):
        val = matrix.gather(2, idx[:, :, None]).squeeze(2)
        probs = lp.gather(1, idx[:, :, None, None].expand_as(lp)).exp()
        overlap = (torch.sigmoid((16.0 - d2) / 5.25) * ok[..., None] * probs).sum(
            (-1, -2)
        )
        return (val - 1.35 * overlap / norm).mean()

    direct = torch.arange(k).expand(b, -1)
    # A minority of unreliable width assignments may be corrected jointly.
    loss = prior * take(direct) + (1.0 - prior) * take(choice)
    switched = ((choice != direct) * active).sum() / active.sum().clamp(min=1)
    return loss + 0.09 * F.cross_entropy(cnt, active.sum(1)), switched


def fit(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    start = time.monotonic()
    state = torch.load(a.initial, weights_only=True, map_location="cpu")
    if not state["full"]:
        raise ValueError("A two-row model is required")
    model = net.Net(state["width"], True).to(memory_format=torch.channels_last)
    model.load_state_dict(state["state"])
    model.head.reset_parameters()
    avg = copy.deepcopy(model).eval()
    X, Y, parts, ids = data(a.root, a.limit)
    print(
        f"Loaded {len(X)} windows in {len(ids)} wells after {time.monotonic() - start:.1f}s"
    )
    stream = co.generate(parts, rng, a.batch, a.repeat)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.012, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, total_steps=a.steps, pct_start=0.10
    )
    logs = []
    for i in range(1, a.steps + 1):
        x, y = co.augment(X, Y, next(stream), a.rows)
        opt.zero_grad(set_to_none=True)
        pred, cnt = model(x)
        alpha = np.clip(1.8 - 3 * i / a.steps, 0.38, 1.4)
        loss, switch = objective(pred, cnt, y, a.repeat, float(alpha))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        schedule.step()
        with torch.no_grad():
            for p, q in zip(avg.state_dict().values(), model.state_dict().values()):
                if p.is_floating_point():
                    p.lerp_(q, max(0.012, 1.0 / i))
        logs.append((loss.item(), switch.item()))
        if i in (1, 10, 50, 100, a.steps) or i % 400 == 0:
            value, sw = np.mean(logs, axis=0)
            if not np.isfinite(value):
                raise ArithmeticError("Nonfinite loss")
            print(
                f"{i}/{a.steps} loss {value:.5f} reassigned {sw:.4f} elapsed {time.monotonic() - start:.1f}s"
            )
            logs = []
        if i % 2000 == 0 or i == a.steps:
            tmp = a.output.with_suffix(".tmp")
            torch.save(
                dict(
                    state=avg.state_dict(),
                    width=state["width"],
                    full=True,
                    train=ids,
                    steps=i,
                    seed=a.seed,
                    rows=a.rows,
                    batch=a.batch,
                    lr=a.lr,
                    repeat=a.repeat,
                ),
                tmp,
            )
            tmp.replace(a.output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("initial", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=14000)
    p.add_argument("--threads", type=int, default=21)
    p.add_argument("--rows", type=int, default=400)
    p.add_argument("--batch", type=int, default=18)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--seed", type=int, default=19871)
    p.add_argument("--lr", type=float, default=0.0033)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    fit(a)


if __name__ == "__main__":
    main()
