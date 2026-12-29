"""Predict the end of a spike from a normalized scan patch."""

import argparse
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits

import localize as loc
import peak_data as p


def layer(a, b, stride):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, padding=1, bias=False), nn.BatchNorm2d(b), nn.SiLU())


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            layer(5, 16, 2),
            layer(16, 24, (2, 1)),
            layer(24, 32, 2),
            layer(32, 48, (2, 1)),
            layer(48, 64, (1, 2)),
            nn.Flatten(),
            nn.Linear(64 * 6, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Linear(128, 3 * p.NE),
        )

    def forward(self, batch):
        x = batch.float().div_(127.5).sub_(1.0).permute(0, 3, 1, 2)
        return self.net(x).view(-1, 3, p.NE)


def load(folder, keys):
    features, target = [], []
    for k in keys:
        y = np.load(folder / k / "y.npy")
        use = y[:, 0, 0] < 255
        features.append(np.load(folder / k / "x.npy")[use])
        target.append(y[use])
    return torch.from_numpy(np.concatenate(features)), torch.from_numpy(np.concatenate(target))


def train(a, keys):
    seed = a.seed + a.fold
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    t = time.time()
    X, Y = load(a.folder, keys)
    print(f"{len(X)} peaks from {len(keys)} wells, {time.time() - t:.1f}s", flush=True)
    net = Network().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01, fused=True)
    batches = (len(X) + a.batch - 1) // a.batch
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.004, epochs=a.epochs, steps_per_epoch=batches, pct_start=0.15
    )
    for epoch in range(a.epochs):
        losses = []
        for ix in torch.randperm(len(X)).split(a.batch):
            if len(ix) < 2:
                continue
            x, y = X.index_select(0, ix), Y.index_select(0, ix)
            if random.random() < 0.5:
                x = x.flip(1)
            opt.zero_grad(set_to_none=True)
            pred = net(x)
            loss = binary_cross_entropy_with_logits(pred, y.float() / 254.0)
            loss.backward()
            opt.step()
            sch.step()
            losses.append(loss.item())
            if not epoch and len(losses) in (10, 100):
                print(f" {len(losses)}/{batches} {np.mean(losses):.6f} {time.time() - t:.1f}s", flush=True)
        print(f" epoch {epoch + 1} {np.mean(losses):.6f} {time.time() - t:.1f}s", flush=True)
        if not np.isfinite(np.mean(losses)):
            raise ValueError("Training diverged")
        torch.save(
            {"state": net.state_dict(), "seed": seed, "train": list(keys), "epoch": epoch + 1}, a.model
        )
    return net.eval()


@torch.inference_mode()
def infer(a, net, keys):
    a.out.mkdir(exist_ok=True, parents=True)
    t = time.time()
    for k in keys:
        x = torch.from_numpy(np.load(a.folder / k / "x.npy"))
        pred = []
        if len(x):
            for block in x.split(a.batch):
                f = (net(block).sigmoid() + net(block.flip(1)).sigmoid()) * 0.5
                pred.append(f.numpy().astype(np.float16))
        arr = np.concatenate(pred) if pred else np.empty((0, 3, p.NE), np.float16)
        np.save(a.out / (k + ".npy"), arr)
    print(f"Predicted {len(keys)} wells in {time.time() - t:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--splits", type=int, default=3)
    parser.add_argument("--partition", type=int, default=1712)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--reserved", action="store_true")
    parser.add_argument("--seed", type=int, default=345)
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--batch", type=int, default=768)
    a = parser.parse_args()
    if a.replay and not a.apply:
        parser.error("--replay requires --apply")
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    if a.apply:
        ck = torch.load(a.model, weights_only=True, map_location="cpu")
        keys = sorted(d.parent.name for d in a.folder.glob("*/index.npy"))
        keys = loc.application_ids(keys, set(ck["train"]), a.replay, a.reserved)
        net = Network().to(memory_format=torch.channels_last)
        net.load_state_dict(ck["state"])
        infer(a, net.eval(), keys)
    else:
        tr, te = loc.groups(a)
        net = train(a, tr)
        if te:
            infer(a, net, te)


if __name__ == "__main__":
    main()
