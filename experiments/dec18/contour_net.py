"""Train the displacement model on out-of-fold curve matches."""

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

import contours as c
import history as hist
import sweeps
import localize as loc
import wells as w


def model(width, src=c):
    m = loc.Model(width, src.WIDTH)
    axes = 1 if src is sweeps else 2
    m.net[-1] = nn.Conv2d(width, 2 * axes * src.N, 1)
    return m.to(memory_format=torch.channels_last)


def transform(x, flip_x, flip_y):
    """Reflect the profiles, the starting fractions and the adjacent vertices."""
    if not (flip_x or flip_y):
        return x
    if flip_y:
        x = x.flip(1)
    out = x.clone()
    if flip_x:
        out[..., 2].neg_()
    if flip_y:
        out[..., 3].neg_()
    if out.size(-1) == sweeps.WIDTH:
        f = out[..., sweeps.G :].view(*out.shape[:2], sweeps.C, sweeps.SPAN)
        if flip_x:
            out[..., 4:16].neg_()
            f[:, :, :7] = f[:, :, :7].flip(-2)
            f[:, :, 7:14] = f[:, :, 7:14].flip(-2)
        if flip_y:
            out[..., 4:16] = out[..., 4:16].flip(-1)
            out[..., 16:28] = -out[..., 16:28].flip(-1)
            out[..., 28:32] = (
                out[..., 28:32].view(*out.shape[:2], 2, 2).flip(-1).flatten(2)
            )
            f[:] = f.flip(-1)
            f[:, :, 14:] = f[:, :, 14:].flip(-2)
        return out.masked_fill_(out[..., :1] < 0, -1.0)
    if flip_x:
        out[..., 4:12].neg_()
    if flip_y:
        out[..., 4:12] = out[..., 4:12].flip(-1)
        out[..., 12:20] = -out[..., 12:20].flip(-1)
        out[..., 20:24] = out[..., 20:24].view(*out.shape[:2], 2, 2).flip(-1).flatten(2)
    src = hist if out.size(-1) == hist.WIDTH else c
    if src is hist:
        if flip_x:
            out[..., 24:31].neg_()
            out[..., 38].neg_()
        if flip_y:
            out[..., 24:31] = out[..., 24:31].flip(-1)
            out[..., 31:38] = -out[..., 31:38].flip(-1)
    f = out[..., src.G :].view(*out.shape[:2], 2, src.C, src.SPAN)
    for k, flip in enumerate((flip_x, flip_y)):
        if flip:
            f[:, :, k] = f[:, :, k].flip(-1)
            f[:, :, 1 - k, 4:6] = f[:, :, 1 - k, 4:6].flip(-2)
            if src is hist:
                f[:, :, 1 - k, 9:11] = f[:, :, 1 - k, 9:11].flip(-2)
    out.masked_fill_(out[..., :1] < 0, -1.0)
    return out


def orient(y, fx, fy):
    # the transformation is its own inverse for both target fields
    if y.size(-2) == 1:
        return y.flip((1, -1)) if fy else y
    if not fx and not fy:
        return y
    z = y.flip(1) if fy else y.clone()
    if fx and fy:
        z = z.flip(-1)
    else:
        z[:, :, :, int(fy)] = z[:, :, :, int(fy)].flip(-1)
    return z


def loss_fn(p, targets, gamma):
    y = targets[..., :-2].float().view_as(p) / 255.0
    count = targets[..., -2:].float().clamp(max=15)
    # Weight by sample mass. Clip long strokes so a single jump is unable
    # to dominate a batch. Gamma controls the emphasis on steep trajectories.
    weight = count.pow(gamma) * (count > 0)
    per = F.binary_cross_entropy_with_logits(p, y, reduction="none")
    return (per.mean((-1, -2)) * weight).sum() / weight.sum().clamp(min=1)


def data(root, keys, src=c):
    lengths = {k: len(np.load(root / k / "input.npy", mmap_mode="r")) for k in keys}
    n = sum(lengths.values())
    X = np.empty((n, src.SEQ, src.WIDTH), np.uint8)
    Y = np.empty((n, src.SEQ, src.LABELS), np.uint8)
    i = 0
    for key in keys:
        labels = np.load(root / key / "target.npy", mmap_mode="r")
        keep = (labels[..., -2] > 0).sum(1) >= 4
        j = i + keep.sum()
        X[i:j] = np.load(root / key / "input.npy", mmap_mode="r")[keep]
        Y[i:j] = labels[keep]
        i = j
    return torch.from_numpy(X[:i]), torch.from_numpy(Y[:i])


def split(root, seed, fold):
    keys = pd.Index(sorted(p.parent.name for p in root.glob("*/index.npy")))
    frame = w.roster(keys)
    dev = frame[~frame.reserved]
    indices = list(
        StratifiedKFold(3, shuffle=True, random_state=seed).split(dev, dev["mode"])
    )
    tr, val = indices[fold]
    return dev.index[tr].tolist(), dev.index[val].tolist()


def train(a):
    t = time.monotonic()
    seed = a.seed + a.fold
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_ids, held = split(a.root, a.partition, a.fold)
    x, y = data(a.root, train_ids, a.src)
    print(
        f"Fold {a.fold}  {len(train_ids)} wells  {len(x):,} sequences, {time.monotonic() - t:.1f}s"
    )
    m = model(a.width, a.src)
    ema = copy.deepcopy(m).eval()
    opt = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.015, fused=True)
    steps = (len(x) + a.batch - 1) // a.batch
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0035, epochs=a.epochs, steps_per_epoch=steps, pct_start=0.10
    )
    n = 0
    for epoch in range(a.epochs):
        values = []
        for ids in torch.randperm(len(x)).split(a.batch):
            a1, a2 = rng.random(2) < 0.5
            inp = transform(loc.normalize(x.index_select(0, ids)), a1, a2)
            lab = y.index_select(0, ids)
            opt.zero_grad(set_to_none=True)
            p = orient(m(inp).reshape(*inp.shape[:2], 2, -1, a.src.N), a1, a2)
            loss = loss_fn(p, lab, a.gamma)
            loss.backward()
            opt.step()
            sch.step()
            n += 1
            with torch.no_grad():
                rate = max(0.016, 1.0 / n)
                for u, v in zip(ema.state_dict().values(), m.state_dict().values()):
                    if u.is_floating_point():
                        u.lerp_(v, rate)
            values.append(loss.item())
            if n in (1, 20, 100):
                print(
                    f"  {n}/{steps}  {np.mean(values):.6f}  {time.monotonic() - t:.1f}s"
                )
        if not np.isfinite(np.mean(values)):
            raise ArithmeticError("Nonfinite loss")
        print(f"Epoch {epoch + 1}  {np.mean(values):.6f}  {time.monotonic() - t:.1f}s")
        (file,) = a.models
        tmp = file.with_suffix(".tmp")
        torch.save(
            dict(
                state=ema.state_dict(),
                width=a.width,
                train=train_ids,
                held=held,
                epoch=epoch + 1,
                seed=seed,
                gamma=a.gamma,
                partition=a.partition,
                sweeps=a.sweeps,
                history=a.history,
            ),
            tmp,
        )
        tmp.replace(file)
    return ema, held


def load(files, src=c):
    models, fit, held = [], set(), set()
    for file in files:
        weights = torch.load(file, map_location="cpu", weights_only=True)
        if weights.get("sweeps", False) != (src is sweeps) or weights.get(
            "history", False
        ) != (src is hist):
            raise ValueError("Wrong model type")
        net = model(weights["width"], src)
        net.load_state_dict(weights["state"])
        models.append(net.eval())
        fit.update(weights["train"])
        held.update(weights["held"])
    return models, fit, held


@torch.inference_mode()
def predict(x, models, batch=96, orientations=2):
    total = []
    axes = 1 if x.shape[-1] == sweeps.WIDTH else 2
    choices = [(False, False), (True, False), (False, True), (True, True)][
        :orientations
    ]
    for inp in torch.from_numpy(x).split(batch):
        if not len(inp):
            continue
        z = loc.normalize(inp)
        logits = 0
        for fx, fy in choices:
            v = transform(z, fx, fy)
            for net in models:
                y = net(v).reshape(*v.shape[:2], 2, axes, c.N)
                logits = logits + orient(y.sigmoid(), fx, fy)
        q = logits.reshape(-1, 2, axes, c.N) / (orientations * len(models))
        total.append(q.numpy().astype(np.float16))
    return np.concatenate(total) if total else np.empty((0, 2, axes, c.N), np.float16)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--models", type=Path, nargs="+", required=True)
    p.add_argument("--fold", type=int, choices=(0, 1, 2), default=0)
    p.add_argument("--partition", type=int, default=18123)
    p.add_argument("--seed", type=int, default=17185)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--epochs", type=int, default=9)
    p.add_argument("--batch", type=int, default=112)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--orientations", type=int, choices=(1, 2, 4), default=2)
    p.add_argument("--gamma", type=float, default=0.80)
    p.add_argument(
        "--mode", choices=("fit", "replay", "reserved", "test"), default="fit"
    )
    p.add_argument(
        "--shard", type=int, nargs=2, metavar=("INDEX", "COUNT"), default=(0, 1)
    )
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--sweeps",
        action="store_true",
        help="Subpixel depth shifts on horizontal strokes",
    )
    source.add_argument(
        "--history",
        action="store_true",
        help="Include the earlier path and nearby traces",
    )
    a = p.parse_args()
    a.src = sweeps if a.sweeps else hist if a.history else c
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    a.out.mkdir(exist_ok=True, parents=True)
    if a.mode == "fit":
        if len(a.models) != 1:
            p.error("Training requires one checkpoint path")
        m, keys = train(a)
        models = [m]
    else:
        models, training, held = load(a.models, a.src)
        if a.mode == "replay":
            if len(models) != 1:
                p.error("Replay one checkpoint at a time")
            keys = sorted(held)
        else:
            keys = sorted(p.parent.name for p in a.root.glob("*/index.npy"))
            if a.mode == "reserved":
                r = w.roster(pd.Index(keys))
                keys = sorted(r.index[r.reserved])
        if training.intersection(keys):
            raise ValueError("Training and inference IDs overlap")
    index, count = a.shard
    if not 0 <= index < count or (count > 1 and a.mode != "test"):
        p.error("Sharding is for test predictions only")
    keys = keys[index::count]
    start = time.monotonic()
    for i, key in enumerate(keys):
        x = np.load(a.root / key / "input.npy")
        ix = np.load(a.root / key / "index.npy")
        scores = predict(x, models, a.batch, a.orientations)[: len(ix)]
        if not np.isfinite(scores).all() or len(ix) != len(scores):
            raise ArithmeticError("Invalid contour prediction")
        np.save(a.out / (key + ".npy"), scores)
        if (i + 1) % 100 == 0:
            print(
                f"{i + 1}/{len(keys)} wells predicted after {time.monotonic() - start:.1f}s"
            )
    print(f"Predicted {len(keys)} wells in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
