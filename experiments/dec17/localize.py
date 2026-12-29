"""Grouped cross-fitting of a depth-wise residual localization network on CPU."""

import argparse
import copy
from pathlib import Path
import time
import random

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import torch
from torch import nn
import torch.nn.functional as F

import wells as w
import strips as st


def conv(c, d, dilation=1):
    return nn.Conv2d(c, d, (1, 3), dilation=(1, dilation), padding=(0, dilation), bias=False)


class Block(nn.Module):
    def __init__(self, hidden, dilation):
        super().__init__()
        self.block = nn.Sequential(
            conv(hidden, hidden, dilation),
            nn.BatchNorm2d(hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
        )
        nn.init.constant_(self.block[-1].weight, 0.3)

    def forward(self, x):
        return x + self.block(x)


class Model(nn.Module):
    def __init__(self, hidden, inputs=st.NF):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(inputs, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(),
            *(Block(hidden, d) for d in (1, 2, 4, 8, 16, 1)),
            conv(hidden, hidden),
            nn.BatchNorm2d(hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, st.NT * 2, 1),
        )

    def forward(self, x):
        return self.net(x.transpose(1, 2).unsqueeze(2)).squeeze(2).transpose(1, 2)


def normalize(x):
    f = x.float().div_(127.5).sub_(1.0)
    return f


def reflect(x):
    # Horizontal reflection reverses cross-track profiles and the sign
    # of fractional x and local slopes. Depth order stays unchanged.
    y = torch.empty_like(x)
    y[:, :, : st.GLOBAL] = x[:, :, : st.GLOBAL]
    y[:, :, 1:6] *= -1
    y[:, :, st.GLOBAL :] = x[:, :, st.GLOBAL :].reshape(*x.shape[:2], -1, st.SPAN).flip(-1).flatten(2)
    y[:, :, 1:6] = torch.where(x[:, :, :1] < 0, -1.0, y[:, :, 1:6])
    return y


def load(folder, keys):
    X, Y = [], []
    for key in keys:
        d = folder / key
        y = np.load(d / "distance.npy")
        use = (y[:, :, st.SEARCH] < 255).sum(1) >= 10
        X.append(np.load(d / "input.npy")[use])
        Y.append(y[use])
    return torch.from_numpy(np.concatenate(X)), torch.from_numpy(np.concatenate(Y))


def objective(logits, y):
    valid = y[:, :, st.SEARCH : st.SEARCH + 1] < 255
    d = y.float() * (1.0 / 16)
    # Estimate coverage at 4 px and, as an auxiliary task, near the actual centre.
    wanted = torch.cat((torch.sigmoid((4.0 - d) * 4.0), torch.exp(-0.5 * d.square() / 1.5**2)), dim=-1)
    loss = F.binary_cross_entropy_with_logits(logits, wanted, reduction="none")
    a, b = (loss * valid).mean(dim=(0, 1)).chunk(2)
    return a.mean() + 0.4 * b.mean()


def train(args, keys, seed, dest):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    start = time.time()
    X, Y = load(args.folder, keys)
    print(
        f"Training on {len(keys)} wells, {len(X)} matched windows in {time.time() - start:.1f}s", flush=True
    )
    model = Model(args.width, X.shape[-1]).to(memory_format=torch.channels_last)
    avg = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02, fused=True)
    steps = (len(X) + args.batch - 1) // args.batch
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.004, epochs=args.epochs, steps_per_epoch=steps, pct_start=0.16
    )
    counter = 0
    for epoch in range(args.epochs):
        losses = []
        for ids in torch.randperm(len(X)).split(args.batch):
            x, y = normalize(X.index_select(0, ids)), Y.index_select(0, ids)
            if random.random() < 0.5:
                x, y = reflect(x), y.flip(2)
            if random.random() < 0.5:
                x = x.flip(1)
                x[:, :, 2:6] = x[:, :, 2:6].flip(2)
                if args.vertical:
                    x[:, :, 6:10] = -x[:, :, 6:10].flip(2)
                    x[:, :, 11] *= -1
                if args.normal:
                    x[:, :, 6:10] = x[:, :, 6:10].flip(2)
                if args.vertical or args.normal:
                    r = x[:, :, st.GLOBAL :].reshape(*x.shape[:2], -1, st.SPAN)
                    r[:, :, 2:4] = r[:, :, 2:4].flip(2)
                y = y.flip(1)
            opt.zero_grad(set_to_none=True)
            loss = objective(model(x), y)
            loss.backward()
            opt.step()
            sch.step()
            losses.append(loss.item())
            counter += 1
            with torch.no_grad():
                rate = max(0.02, 1.0 / counter)
                for t, s in zip(avg.state_dict().values(), model.state_dict().values()):
                    if t.is_floating_point():
                        t.lerp_(s, rate)
            if counter in (10, 100):
                print(
                    f"  step {counter}/{steps}  loss {np.mean(losses):.5f}  {time.time() - start:.1f}s",
                    flush=True,
                )
        if not np.isfinite(np.mean(losses)):
            raise ValueError("Training diverged")
        print(f"  epoch {epoch + 1:2} loss {np.mean(losses):.6f}  {time.time() - start:.1f}s", flush=True)
        torch.save(
            {
                "width": args.width,
                "inputs": X.shape[-1],
                "state": avg.state_dict(),
                "seed": seed,
                "train": list(keys),
                "epoch": epoch + 1,
            },
            dest,
        )
    return avg


def restore(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = Model(state["width"], state.get("inputs", st.NF)).to(memory_format=torch.channels_last)
    model.load_state_dict(state["state"])
    return model.eval(), set(state["train"])


@torch.inference_mode()
def predict(models, x, batch):
    pred = []
    for f in torch.from_numpy(x).split(batch):
        data = normalize(f)
        r = reflect(data)
        out = 0.0
        for model in models:
            a, b = model(data).sigmoid().chunk(2, -1)
            c, d = model(r).sigmoid().chunk(2, -1)
            out = out + torch.cat((a + c.flip(-1), b + d.flip(-1)), dim=-1)
        pred.append(out.div_(2 * len(models)).numpy().astype(np.float16))
    return np.concatenate(pred)


def infer(args, keys, models):
    args.out.mkdir(exist_ok=True, parents=True)
    start = time.time()
    for i, key in enumerate(keys):
        f = np.load(args.folder / key / "input.npy")
        if len(f):
            prob = predict(models, f, args.batch)
        else:
            prob = np.empty((0, st.L, st.NT * 2), np.float16)
        np.save(args.out / (key + ".npy"), prob)
    print(f"Predicted {len(keys)} wells in {time.time() - start:.1f}s", flush=True)


def groups(args):
    frame = w.roster(w.truth().index).sort_index()
    if not args.all:
        frame = frame[~frame.reserved]
    if getattr(args, "sparse", False):
        selected = {p.parent.name for p in args.folder.glob("*/meta.npy")}
        frame = frame[frame.index.isin(selected)]
    if args.fold < 0:
        return frame.index.tolist(), []
    splitter = StratifiedKFold(args.splits, shuffle=True, random_state=args.partition)
    label = frame["mode"] if not getattr(args, "sparse", False) else np.zeros(len(frame))
    train_ids, out_ids = list(splitter.split(frame, label))[args.fold]
    return frame.index[train_ids].tolist(), frame.index[out_ids].tolist()


def application_ids(keys, trained, replay=False, reserved=False):
    if replay and reserved:
        raise ValueError("Use replay for a development fold or reserved for the held-out wells")
    if replay or reserved:
        roster = w.roster(pd.Index(keys))
        if replay:
            allowed = set(roster[~roster.reserved].index)
            if not trained.issubset(allowed):
                raise ValueError("Training wells are missing or reserved")
            keys = sorted(allowed - trained)
        else:
            keys = sorted(roster[roster.reserved].index)
    if trained.intersection(keys):
        raise ValueError("Training well found in application set")
    return keys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--models", type=Path, required=True, nargs="+")
    p.add_argument("--fold", type=int, default=0, help="-1 trains on every eligible well")
    p.add_argument("--splits", type=int, default=3)
    p.add_argument("--partition", type=int, default=1712)
    p.add_argument("--all", action="store_true")
    p.add_argument(
        "--sparse", action="store_true", help="Only train on wells with precomputed sector features"
    )
    p.add_argument("--vertical", action="store_true", help="Use vertex features and vertical cross-sections")
    p.add_argument("--normal", action="store_true", help="Use normal cross-sections")
    p.add_argument("--epochs", type=int, default=7)
    p.add_argument("--threads", type=int, default=14)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--seed", type=int, default=812)
    p.add_argument("--apply", action="store_true")
    p.add_argument(
        "--replay",
        action="store_true",
        help="Use one checkpoint for the development fold it did not train on",
    )
    p.add_argument(
        "--reserved", action="store_true", help="predict only the 102 reserved wells with a search-only model"
    )
    a = p.parse_args()
    if a.replay and (not a.apply or len(a.models) != 1):
        p.error("Replay requires --apply and one checkpoint")
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    if a.apply:
        keys = sorted(p.parent.name for p in a.folder.glob("*/meta.npy"))
        models = []
        training = set()
        for path in a.models:
            model, trained = restore(path)
            training.update(trained)
            models.append(model)
        infer(a, application_ids(keys, training, a.replay, a.reserved), models)
    else:
        tr, te = groups(a)
        (path,) = a.models
        path.parent.mkdir(exist_ok=True, parents=True)
        model = train(a, tr, a.seed + a.fold, path)
        if te:
            infer(a, te, [model])


if __name__ == "__main__":
    main()
