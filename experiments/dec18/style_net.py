"""Estimate trace positions from four ink masks conditioned on scan-wide pen statistics."""

import argparse
import copy
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

import coherent as co
import groupnet as net
import groups
import pen_net as pn
import pens
import prism
import reconcile

MASKS = torch.from_numpy(
    (np.arange(125)[:, None] == np.asarray(pens.INK)).astype(np.float32)
)


def palette_style(image):
    # Sample the same scan rows and independent of the training labels.
    v = image[:, ::9, 16:-16, 1]
    summary = []
    for c in pens.INK:
        m = v == c
        amount = m.sum(-1)
        share = amount.mean()
        stats = [
            share / 4.0,
            amount.std() / 5.0,
            (amount == 0).mean(),
            (amount >= 5).mean(),
            (amount >= 3).mean(),
            (amount >= 2).mean(),
        ]
        for d in (1, 2, 3, 4, 5, 8, 11, 14, 18, 22):
            stats.append((m[:, :, :-d] & m[:, :, d:]).mean() / max(1.0e-6, m.mean()))
        summary += stats
    return (np.asarray(summary, np.float32) - 0.4) * 2.0


palette_style.width = 64


class Modulate(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(palette_style.width, 64), nn.SiLU(), nn.Linear(64, 2 * c)
        )
        nn.init.normal_(self.embed[-1].weight, std=0.02)
        nn.init.zeros_(self.embed[-1].bias)

    def forward(self, feature, style):
        u, b = self.embed(style).chunk(2, -1)
        return feature * (1 + u.tanh()[:, :, None, None]) + b[:, :, None, None]


class Model(net.Net):
    def __init__(self, c=24):
        super().__init__(c, True)
        self.inp = nn.Sequential(net.layer(16, c), net.layer(c, c))
        self.low = Modulate(c)
        self.high = Modulate(4 * c)
        self.latent = nn.Sequential(
            net.layer(4 * c, 4 * c, dil=2), net.layer(4 * c, 4 * c)
        )
        self.film = Modulate(c)
        self.extra = net.layer(c, c)

    def forward(self, x, style):
        b, h = x.shape[:2]
        m = MASKS[x.long()].reshape(b, h, net.WIDTH, 16).permute(0, 3, 1, 2)
        e0 = self.low(self.inp(m), style)
        e1 = self.d1(e0)
        e2 = self.d2(e1)
        e3 = self.high(self.d3(e2), style)
        z = e3 + self.latent(e3)
        v = self.u0(self.u1(self.u2(z, e2), e1), e0)
        v = self.film(v, style)
        return self.head(v + self.extra(v)), self.count(z)


def fit(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    start = time.monotonic()
    factory = prism.Model if a.prism else Model
    model = factory(a.width).to(memory_format=torch.channels_last)
    avg = copy.deepcopy(model).eval()
    if a.prism:
        X, Y, parts, ids = prism.data(a.root, a.limit)
    else:
        X, Y, parts, ids, styles = pn.data(a.root, a.limit, palette_style)
    print(
        f"Loaded {len(X)} windows in {len(ids)} wells after {time.monotonic() - start:.1f}s"
    )
    stream = co.generate(parts, rng, a.batch, a.repeat)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.018, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, total_steps=a.steps, pct_start=0.08
    )
    logs = []
    for i in range(1, a.steps + 1):
        batch = next(stream)
        x, y = co.augment(X, Y, batch, a.rows)
        opt.zero_grad(set_to_none=True)
        if a.prism:
            pred, cnt = model(x)
        else:
            h = styles.index_select(0, batch)
            pred, cnt = model(x, h + 0.055 * torch.randn_like(h))
        alpha = float(np.clip(1.7 - 2.8 * i / a.steps, 0.22, 1.4))
        loss, switch = pn.objective(pred, cnt, y, a.repeat, alpha, prior=0.16)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        schedule.step()
        with torch.no_grad():
            for p, q in zip(avg.state_dict().values(), model.state_dict().values()):
                if p.is_floating_point():
                    p.lerp_(q, max(0.01, 1.0 / i))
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
            tmp = a.out.with_suffix(".tmp")
            torch.save(
                dict(
                    state=avg.state_dict(),
                    width=a.width,
                    train=ids,
                    steps=i,
                    seed=a.seed,
                    prism=a.prism,
                    rows=a.rows,
                    batch=a.batch,
                    lr=a.lr,
                    repeat=a.repeat,
                ),
                tmp,
            )
            tmp.replace(a.out)


@torch.inference_mode()
def infer(a):
    state = torch.load(a.model, map_location="cpu", weights_only=True)
    use_prism = state.get("prism", False)
    factory = prism.Model if use_prism else Model
    model = factory(state["width"]).to(memory_format=torch.channels_last)
    model.load_state_dict(state["state"])
    model.eval()
    folder = a.root / a.tag
    inputs = sorted(folder.glob("*.npy"))
    if set(p.stem for p in inputs) & set(state["train"]):
        raise ValueError("Training data in prediction")
    left = groups.HALF - net.WIDTH
    start = time.monotonic()
    for i, p in enumerate(inputs):
        raw = np.load(p)
        if use_prism:
            path = a.root.parent / ("pen" + a.tag) / (p.stem + ".npz")
            if not path.exists():
                continue
            with np.load(path) as z:
                if pn.purity(z["hist"]) >= 0.91:
                    continue
                raw = prism.codebook(z["hist"])[raw]
        else:
            style = torch.from_numpy(palette_style(raw))
        for v in reconcile.VIEWS:
            dest = a.out / ("offset0-" + v)
            dest.mkdir(exist_ok=True, parents=True)
            dims = []
            if v in ("reverse", "both"):
                dims.append(1)
            if v in ("reflect", "both"):
                dims.append(2)
            traces = []
            counts = []
            for batch in torch.split(torch.from_numpy(raw), a.batch):
                x = batch[:, :, left : left + 2 * net.WIDTH]
                if dims:
                    x = x.flip(dims)
                pred, cnt = (
                    model(x) if use_prism else model(x, style.expand(len(x), -1))
                )
                if dims:
                    pred = pred.flip([k + 1 for k in dims])
                traces.append(net.dense_paths(pred))
                counts.append(cnt.softmax(1).numpy())
            np.savez(
                dest / (p.stem + ".npz"),
                trace=np.concatenate(traces),
                count=np.concatenate(counts),
            )
        if (i + 1) % 40 == 0:
            print(f"Predicted {i + 1} wells in {time.monotonic() - start:.1f}s")
    print(f"Finished {len(inputs)} wells in {time.monotonic() - start:.1f}s")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=18000)
    p.add_argument("--threads", type=int, default=22)
    p.add_argument("--rows", type=int, default=336)
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--batch", type=int, default=18)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--seed", type=int, default=98215)
    p.add_argument("--lr", type=float, default=0.0036)
    p.add_argument("--limit", type=int)
    p.add_argument("--prism", action="store_true", help="Fit on other palettes")
    p.add_argument("--model", type=Path)
    p.add_argument("--tag", choices=["validation", "test"], default="validation")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    infer(a) if a.model else fit(a)


if __name__ == "__main__":
    main()
