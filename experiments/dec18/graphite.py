"""Predict RGB and gray sector paths with an optional count estimate from the incoming trace set.

A gray curve can use exactly the same pigment as the background grid. Keep
the three source colors and supply a separate gray mask to the encoder.
The eight-curve hint is noisy during fitting and derived from existing
predictions at inference. It never inserts or removes any curves.
"""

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
import reconcile


def lookup():
    rgb = net.PALETTE.float() / 127.5 - 1.0
    # Gray grid and gray stroke often have the same RGB (128,128,128).
    gray = (torch.arange(len(rgb)) == 62).float()
    return torch.cat([rgb, gray[:, None]], dim=-1)


def count_hint(n):
    return (n == 8).float() - (n == 7).float()


class Model(net.Net):
    def __init__(self, c):
        super().__init__(c, True)
        self.inp[0] = net.layer(16, c)
        self.register_buffer("ink", lookup())
        self.ext = nn.Sequential(
            net.layer(4 * c, 4 * c, dil=3), net.layer(4 * c, 4 * c)
        )
        self.context = nn.Sequential(
            nn.Linear(4 * c + 1, 2 * c), nn.SiLU(), nn.Linear(2 * c, 8 * c)
        )
        self.fine = net.layer(c, c)
        self.pen = nn.Linear(1, net.K, bias=False)
        # Start with the RGB solution, then learn residuals from the new inputs.
        nn.init.normal_(self.context[-1].weight, std=0.01)
        nn.init.zeros_(self.context[-1].bias)
        nn.init.constant_(self.ext[-1][1].weight, 0.06)
        nn.init.constant_(self.fine[1].weight, 0.04)
        nn.init.zeros_(self.pen.weight)

    def initialize(self, original):
        state = dict(original)
        layer = "inp.0.0.weight"
        weights = state[layer]
        c = weights.shape[0]
        padded = weights.new_zeros((c, 4, 4, 3, 3))
        padded[:, :, :3] = weights.view(c, 4, 3, 3, 3)
        state[layer] = padded.view(c, 16, 3, 3)
        missing, extra = self.load_state_dict(state, strict=False)
        if extra or any(
            not name.startswith(("ink", "ext.", "context.", "fine.", "pen."))
            for name in missing
        ):
            raise ValueError((missing, extra))

    def forward(self, x, hint):
        n, h = x.shape[:2]
        m = self.ink[x.long()].reshape(n, h, net.WIDTH, 16).permute(0, 3, 1, 2)
        e0 = self.inp(m)
        e1 = self.d1(e0)
        e2 = self.d2(e1)
        e3 = self.d3(e2)
        prior = hint[:, None]
        z = e3 + self.ext(e3)
        scale, bias = self.context(torch.cat((z.mean((-1, -2)), prior), 1)).chunk(
            2, dim=1
        )
        z = z * (1.0 + scale.tanh()[:, :, None, None]) + bias[:, :, None, None]
        v = self.u0(self.u1(self.u2(z, e2), e1), e0)
        scores = self.head(v + self.fine(v)) + self.pen(prior)[:, :, None, None]
        return scores, self.count(z)


def fit(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    start = time.monotonic()
    state = torch.load(a.initial, weights_only=True, map_location="cpu")
    if not state["full"]:
        raise ValueError("Use a full-resolution RGB model")
    model = Model(state["width"]).to(memory_format=torch.channels_last)
    model.initialize(state["state"])
    avg = copy.deepcopy(model).eval()
    X, Y, parts, ids = pn.data(a.root, a.limit)
    if not a.limit and ids != state["train"]:
        raise ValueError("Training roster mismatch")
    levels = count_hint((Y.isfinite().sum(-1) > 10).sum(-1))
    print(
        f"Loaded {len(X)} windows in {len(ids)} wells in {time.monotonic() - start:.1f}s"
    )
    stream = co.generate(parts, rng, a.batch, a.repeat)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.014, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, total_steps=a.steps, pct_start=0.09
    )
    logs = []
    for i in range(1, a.steps + 1):
        batch = next(stream)
        x, y = co.augment(X, Y, batch, a.rows)
        # Obscure the estimated count on some windows. On others, train
        # with an occasional extra or missing trace in the count.
        u = torch.rand(len(x))
        hint = levels[batch] * ((u > 0.22).float() - (u < 0.05).float())
        opt.zero_grad(set_to_none=True)
        pred, cnt = model(x, hint)
        alpha = float(np.clip(0.80 - 1.0 * i / a.steps, 0.24, 0.7))
        loss, switch = pn.objective(pred, cnt, y, a.repeat, alpha, prior=0.16)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0)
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
                    train=ids,
                    steps=i,
                    initial=a.initial.name,
                    seed=a.seed,
                    rows=a.rows,
                    batch=a.batch,
                    lr=a.lr,
                    repeat=a.repeat,
                ),
                tmp,
            )
            tmp.replace(a.output)


@torch.inference_mode()
def infer(a):
    state = torch.load(a.model, weights_only=True, map_location="cpu")
    model = Model(state["width"]).to(memory_format=torch.channels_last)
    model.load_state_dict(state["state"])
    model.eval()
    start = time.monotonic()
    tag = a.tag
    files = sorted((a.root / ("pen" + tag)).glob("*.npz"))
    if set(p.stem for p in files) & set(state["train"]):
        raise ValueError("Training well in inference")
    if not files:
        raise ValueError("Missing group inventory")
    left = groups.HALF - net.WIDTH
    finished = 0
    for p in files:
        with np.load(p) as z:
            if pn.purity(z["hist"]) < 0.91:
                continue
            count = torch.from_numpy((z["slots"] >= 0).sum(1))
        data = torch.from_numpy(np.load(a.root / "high" / tag / (p.stem + ".npy")))
        if len(count) != len(data):
            raise ValueError(p)
        prior = count_hint(count)
        if a.blind:
            prior.zero_()
        for v in reconcile.VIEWS:
            dest = a.output / ("offset0-" + v)
            dest.mkdir(exist_ok=True, parents=True)
            dims = []
            if v in ("reverse", "both"):
                dims.append(1)
            if v in ("reflect", "both"):
                dims.append(2)
            traces = []
            counts = []
            for batch, hint in zip(
                data.split(a.batch), prior.split(a.batch), strict=True
            ):
                x = batch[:, :, left : left + 2 * net.WIDTH]
                if dims:
                    x = x.flip(dims)
                pred, cnt = model(x, hint)
                if dims:
                    pred = pred.flip([k + 1 for k in dims])
                traces.append(net.dense_paths(pred))
                counts.append(cnt.softmax(1).numpy())
            np.savez(
                dest / p.name,
                trace=np.concatenate(traces),
                count=np.concatenate(counts),
            )
        finished += 1
        if finished % 25 == 0:
            print(f"Processed {finished} wells in {time.monotonic() - start:.1f}s")
    print(f"Finished {finished} wells in {time.monotonic() - start:.1f}s")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--initial", type=Path)
    group.add_argument("--model", type=Path)
    p.add_argument("--steps", type=int, default=11200)
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--rows", type=int, default=384)
    p.add_argument("--batch", type=int, default=18)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--seed", type=int, default=70181)
    p.add_argument("--lr", type=float, default=0.0018)
    p.add_argument("--limit", type=int)
    p.add_argument("--tag", choices=["validation", "test"], default="validation")
    p.add_argument("--blind", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    infer(a) if a.model else fit(a)


if __name__ == "__main__":
    main()
