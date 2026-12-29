"""Fit the two-row image model across multiple windows of the same colour log.

A training example contains several windows with identical annotated curve IDs.
A channel has to explain the same curve in all the windows. The additional loss
at four pixels penalizes swapping two traces even on short sections.
"""

import argparse
import copy
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dec17"))
import groupnet as net


def families(frame, folder, flat=False):
    # An ID is specific to one well. The IDs are in ascending order within
    # a group, including when there are multiple groups at the same depth.
    by_ids = {}
    for (tag, key), z in frame.groupby(["tag", "id"]):
        if tag not in {f"b{k:02d}" for k in range(1, 12)}:
            raise ValueError(tag)
        source = folder if flat else folder / tag
        with np.load(source / (key + ".npz")) as f:
            slots = f["slots"]
            if flat:
                if str(f["tag"]) != tag:
                    raise ValueError(f"Unexpected source for {key}")
                np.testing.assert_array_equal(f["ya"][z.idx], z.ya)
                np.testing.assert_array_equal((slots[z.idx] >= 0).sum(1), z["count"])
        for k, j in zip(z.index, z.idx):
            active = tuple(slots[j][slots[j] >= 0])
            if active != tuple(sorted(set(active))):
                raise ValueError("Unordered training slots")
            by_ids.setdefault((tag, key, active), []).append(k)
    return [np.array(v) for v in by_ids.values() if len(v) >= 2]


def generate(groups_of_ids, rng, batch, repeat):
    n = batch // repeat
    if n * repeat != batch:
        raise ValueError("Batch size must be a multiple of the number of views")
    weights = np.array([len(a) ** 0.85 for a in groups_of_ids])
    while True:
        idx = rng.choice(len(weights), size=(200, n), p=weights / weights.sum())
        for row in idx:
            yield torch.from_numpy(
                np.concatenate(
                    [
                        rng.choice(
                            groups_of_ids[i],
                            repeat,
                            replace=len(groups_of_ids[i]) < repeat,
                        )
                        for i in row
                    ]
                )
            )


def augment(x, y, ids, rows):
    # Crop independently in depth and keep both axes' orientations common.
    b = len(ids)
    t = torch.randint(0, x.shape[1] - rows + 1, (b, 1)) + torch.arange(rows)
    image = x[ids[:, None], t]
    target = y.transpose(1, 2)[ids[:, None], t].transpose(1, 2)
    image, target = net.augment(image, target)
    return image, target


def assign(cost):
    return torch.from_numpy(
        np.stack([linear_sum_assignment(c)[1] for c in cost.detach().numpy()])
    )


def criterion(logit, count, y, repeat, tie):
    # Cost matrices contain one row per labelled curve, one column per
    # output channel. Unused slots participate via their visibility.
    b, k, n, width = logit.shape
    ok = y.abs() < net.WIDTH - 1
    seen = ok.float()
    active = seen.sum(-1) > 0.30 * n
    d2 = (net.XX - y.nan_to_num(0)[..., None]).square()
    mass = (-d2 / (2 * 1.43**2)).softmax(-1) * ok[..., None]
    logit = logit.contiguous()
    logp = logit.log_softmax(-1)
    visible = logit.logsumexp(-1) - np.log(width)
    pixels = seen.sum(-1, keepdim=True).clamp(min=1.0)
    pair = -torch.bmm(mass.flatten(2), logp.flatten(2).transpose(1, 2)) / pixels
    vis = (
        F.softplus(visible).mean(-1)[:, None, :]
        - torch.bmm(seen, visible.transpose(1, 2)) / n
    )
    base = pair + 0.55 * vis
    local = assign(base)
    joint = assign(base.view(-1, repeat, k, k).mean(1)).repeat_interleave(repeat, 0)

    # Local and joint assignments may differ on ambiguous windows.
    def match(idx):
        overlap = torch.sigmoid((16.0 - d2) / 5.5) * ok[..., None]
        p = logp.gather(1, idx[:, :, None, None].expand_as(logp)).exp()
        coverage = (p * overlap).sum((-2, -1)) / pixels.squeeze(-1)
        return (base.gather(2, idx[..., None]).squeeze(-1) - 1.25 * coverage).mean()

    switching = ((joint != local) * active).sum() / active.sum().clamp(min=1)
    loss = tie * match(joint) + (1 - tie) * match(local)
    return loss + 0.13 * F.cross_entropy(count, active.sum(1)), switching.detach()


def fit(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    state = torch.load(a.initial, weights_only=True, map_location="cpu")
    if not state["full"]:
        raise ValueError("Requires the two-row image model")
    model = net.Net(state["width"], True).to(memory_format=torch.channels_last)
    model.load_state_dict(state["state"])
    avg = copy.deepcopy(model).eval()
    X, Y, frame = net.dataset(a.root / "high", "train", 6, a.seed, None, full=True)
    parts = families(frame, a.root / "group")
    print(
        f"Using {sum(map(len, parts))} windows in {len(parts)} groups, after {time.monotonic() - start:.1f}s"
    )
    batches = generate(parts, rng, a.batch, a.repeat)
    sampled = np.zeros(len(frame), bool)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, total_steps=a.steps, pct_start=0.07
    )
    losses = []
    for i in range(1, a.steps + 1):
        batch = next(batches)
        sampled[batch.numpy()] = True
        data, label = augment(X, Y, batch, a.rows)
        opt.zero_grad(set_to_none=True)
        prediction, count = model(data)
        loss, swaps = criterion(prediction, count, label, a.repeat, a.tie)
        if not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        schedule.step()
        with torch.no_grad():
            rate = max(0.012, 1.0 / i)
            for t, s in zip(avg.state_dict().values(), model.state_dict().values()):
                if t.is_floating_point():
                    t.lerp_(s, rate)
        losses.append((loss.item(), swaps.item()))
        if i in (1, 10, 50, 100) or i % 200 == 0 or i == a.steps:
            mean, changed = np.mean(losses, 0)
            print(
                f"Step {i}/{a.steps}  loss {mean:.5f}  switches {changed:.4f}  {time.monotonic() - start:.1f}s"
            )
            losses = []
        if i % 1000 == 0 or i == a.steps:
            tmp = a.out.with_suffix(".tmp")
            torch.save(
                dict(
                    state=avg.state_dict(),
                    width=state["width"],
                    full=True,
                    seed=a.seed,
                    steps=i,
                    tie=a.tie,
                    repeat=a.repeat,
                    rows=a.rows,
                    lr=a.lr,
                    batch=a.batch,
                    train=sorted(frame.loc[sampled, "id"].unique().tolist()),
                ),
                tmp,
            )
            tmp.replace(a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("initial", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=23)
    p.add_argument("--rows", type=int, default=400)
    p.add_argument("--batch", type=int, default=18)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--steps", type=int, default=11000)
    p.add_argument("--lr", type=float, default=0.0016)
    p.add_argument("--seed", type=int, default=1812)
    p.add_argument("--tie", type=float, default=0.67)
    fit(p.parse_args())
