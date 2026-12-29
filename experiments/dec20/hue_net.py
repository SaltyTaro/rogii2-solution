"""Follow sensors on logs printed in more than four saturated inks.

Assign each labelled sensor to a distinct paint code on the training scans.
Train jointly with distance to the labelled stroke and preserve the raw ink
code alongside the normalised palette to help with antialiasing.
"""

import argparse
from collections import Counter
import copy
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn

import coherent
import groupnet as net
import prism
import radius_net as rn
import scan_pens
import wells as w


class Hue(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.prior = prism.Model(width)
        self.ink = nn.Embedding(125, 5)
        self.profile = nn.Sequential(
            net.layer(width + 8 * 2 + 20 + 2, 40),
            net.layer(40, 32, dil=2),
            net.layer(32, 32, dil=4),
            net.layer(32, 24, dil=2),
            nn.Conv2d(24, 24, 1),
        )
        nn.init.normal_(self.profile[-1].weight, std=0.033)
        nn.init.zeros_(self.profile[-1].bias)

    def forward(self, x, c):
        n, h = x.shape[:2]
        model = self.prior
        one = (
            model.lookup[(x.long() >> 7)]
            .reshape(n, h, net.WIDTH, 32)
            .permute(0, 3, 1, 2)
        )
        a = model.inp(one)
        b = model.d1(a)
        d = model.d2(b)
        e = model.d3(d)
        f = model.u0(model.u1(model.u2(e, d), b), a)
        z = model.head(f)[:, :8].contiguous()
        ink = self.ink(x.long() % 128).reshape(n, h, net.WIDTH, 20).permute(0, 3, 1, 2)
        motion = (
            (0.3 * rn.difference(c)).tanh()[..., None].expand(-1, -1, -1, net.WIDTH)
        )
        u = torch.cat([f, z.softmax(-1) * 4.0, z.clamp(-10, 10) * 0.23, ink, motion], 1)
        four, two, delta = self.profile(
            u.contiguous(memory_format=torch.channels_last)
        ).chunk(3, 1)
        return (z + delta).contiguous(), four.contiguous(), two.contiguous(), z


def salience(hist):
    lookup = prism.codebook(hist)
    eligible = hist.copy()
    eligible[31::31] = 0
    return int((lookup != 8).sum()), eligible[lookup != 8].sum() / max(
        1, eligible.sum()
    )


def encode(img, lut):
    return (lut[img].astype(np.int16) << 7) + img


def prototypes(root):
    freq = Counter()
    for p in sorted(root.glob("*.npz")):
        with np.load(p) as z:
            if str(z["tag"]) not in {f"b{i:02d}" for i in range(1, 12)}:
                raise ValueError(p)
            lut = prism.codebook(z["hist"])
        n = int((lut != 8).sum())
        if n >= 7:
            freq[tuple(map(int, np.argsort(lut)[:n]))] += 1
    return freq


def simplify(hist, protos):
    lut = prism.codebook(hist)
    count = int((lut != 8).sum())
    order = tuple(map(int, np.argsort(lut)[:count]))
    if count != 8 or protos[order] >= 3:
        return lut
    # Antialiasing can add an extra shade far less frequent than the
    # real inks. Keep the stable seven-ink template if it explains these.
    best = None
    for j in order:
        seq = tuple(t for t in order if t != j)
        if protos[seq] < 3 or hist[j] > np.median(hist[list(seq)]) * 0.62:
            continue
        strength = protos[seq] / (1.0 + hist[j] / max(1, hist[list(seq)].sum()))
        if best is None or strength > best[0]:
            best = strength, seq
    if best is None:
        return lut
    return np.array(
        [best[1].index(i) if i in best[1] else 8 for i in range(125)], np.uint8
    )


def load(root, measure):
    x, y, c, blocks, ids = [], [], [], [], set()
    n = 0
    for rec in measure[
        measure.split.str.startswith("b") & (measure.pure < 0.93)
    ].itertuples():
        file = root / (rec.id + ".npz")
        with np.load(file) as z:
            if str(z["tag"]) not in {f"b{i:02d}" for i in range(1, 12)}:
                raise ValueError(file)
            hist = z["hist"]
            if salience(hist)[0] < 6:
                continue
            lut = prism.codebook(hist)
            slots, labels, centers = z["slots"], z["labels"], z["center"]
        raw = np.load(file.with_suffix(".npy"))
        compact = lut[raw]
        for group in np.unique(slots, axis=0):
            keep = group >= 0
            ix = np.flatnonzero((slots == group).all(1))
            if keep.sum() < 7 or len(ix) < 2:
                continue
            target = labels[ix][:, keep]
            like = prism.signature(compact[ix], target)
            row, col = linear_sum_assignment(-like)
            if (like[row, col] > 0.27).sum() < 5:
                continue
            values = np.full_like(labels[ix, :8], np.nan)
            values[:, col] = target
            x.append(encode(raw[ix], lut))
            y.append(values)
            c.append(centers[ix].astype("f"))
            blocks.append(np.arange(n, n + len(ix)))
            ids.add(rec.id)
            n += len(ix)
    return (
        *[torch.from_numpy(np.concatenate(z)) for z in (x, y, c)],
        blocks,
        sorted(ids),
    )


def fit(a, measure):
    start = time.monotonic()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    state = torch.load(a.init, map_location="cpu", weights_only=True)
    if not state["prism"]:
        raise ValueError("Expected the Prism checkpoint")
    model = Hue(state["width"]).to(memory_format=torch.channels_last)
    model.prior.load_state_dict(state["state"])
    avg = copy.deepcopy(model).eval()
    x, y, c, blocks, names = load(a.root, measure)
    print(
        len(x),
        "strips in",
        len(names),
        "wells",
        round(time.monotonic() - start, 1),
        "s",
    )
    sampler = coherent.generate(blocks, np.random.default_rng(a.seed), a.batch, 2)
    updated = [p for k, p in model.named_parameters() if not k.startswith("prior.")]
    opt = torch.optim.AdamW(
        [{"params": model.prior.parameters()}, {"params": updated}],
        lr=a.lr,
        weight_decay=0.022,
        fused=True,
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, [0.29 * a.lr, a.lr], total_steps=a.steps, pct_start=0.12
    )
    stats = []
    for step in range(1, a.steps + 1):
        xx, yy, cc = rn.crop(x, y, c, next(sampler), a.rows)
        opt.zero_grad(set_to_none=True)
        z = model(xx, cc)
        err, dice = rn.loss(z, yy, cc)
        err.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        schedule.step()
        with torch.no_grad():
            for p, q in zip(avg.state_dict().values(), model.state_dict().values()):
                if p.is_floating_point():
                    p.lerp_(q, max(0.011, 1.0 / step))
        stats.append((float(err.detach()), float(dice.detach())))
        if step in (1, 15, 50, a.steps) or step % 250 == 0:
            m = np.mean(stats, 0)
            print(
                f"{step}/{a.steps} err {m[0]:.5f} dice {m[1]:.5f} {time.monotonic() - start:.1f}s"
            )
            if not np.isfinite(m).all():
                raise ValueError("Nonfinite loss")
            stats = []
        if step == a.steps or step % 1250 == 0:
            tmp = a.model.with_suffix(".tmp")
            torch.save(
                dict(
                    state=avg.state_dict(),
                    width=state["width"],
                    train=names,
                    seed=a.seed,
                    steps=step,
                    batch=a.batch,
                    lr=a.lr,
                    rows=a.rows,
                    threads=a.threads,
                    init=a.init.name,
                ),
                tmp,
            )
            tmp.replace(a.model)


@torch.inference_mode()
def predict(a, measure):
    start = time.monotonic()
    state = torch.load(a.model, map_location="cpu", weights_only=True)
    model = Hue(state["width"]).to(memory_format=torch.channels_last)
    model.load_state_dict(state["state"])
    model.eval()
    keys = {f.stem for f in a.root.glob("*.npz")}
    if set(state["train"]) & keys:
        raise ValueError("Overlap with training")
    a.out.mkdir(exist_ok=True, parents=True)
    roster = pd.read_csv(w.DATA / "dec17/family.csv", dtype={"id": str})
    select = roster[(roster.p7 + roster.p8 > 0.50) & roster.id.isin(keys)]
    protos = prototypes(a.families) if a.families else None
    for rec in measure[
        (measure.pure < 0.91) & (measure.id.isin(select.id))
    ].itertuples():
        path = a.root / (rec.id + ".npz")
        with np.load(path) as z:
            count, mass = salience(z["hist"])
            if count < 6:
                continue
            center = torch.from_numpy(z["center"]).float()
            lut = prism.codebook(z["hist"])
            if protos:
                simple = simplify(z["hist"], protos)
                if np.array_equal(lut, simple) and a.changed:
                    continue
                lut = simple
                count = int((lut != 8).sum())
        raw = torch.from_numpy(encode(np.load(path.with_suffix(".npy")), lut))
        parts = []
        for i in range(0, len(raw), a.batch):
            x = raw[i : i + a.batch, :, 16:-16]
            c = center[i : i + a.batch]
            heat = []
            cover = []
            for axes in ([], [1, 2], [1], [2]):
                d = c.flip(1) if 1 in axes else c
                p, g, h, _ = model(x.flip(axes), -d if 2 in axes else d)
                dims = [j + 1 for j in axes]
                heat.append(p.flip(dims))
                cover.append(
                    0.82 * g.flip(dims).sigmoid() + 0.18 * h.flip(dims).sigmoid()
                )
            stats, _ = scan_pens.stats(torch.stack(heat), torch.ones((1, len(x), 1)))
            value = torch.stack(cover).mean(0)
            peak, k = value.max(-1)
            mid = k.clamp(1, net.WIDTH - 2)
            left_val, m, r = value.gather(
                -1, mid[..., None] + torch.arange(-1, 2)
            ).unbind(-1)
            smooth = net.XX[k] + (
                0.5 * (r - left_val) / (2 * m - left_val - r).clamp(min=1.0e-5)
            ).clamp(-1.0, 1.0)
            alt = torch.stack([smooth, peak], -1).numpy().astype("f2")
            parts.append(np.concatenate([stats, alt], -1))
        values = np.concatenate(parts)
        print(
            rec.id,
            len(raw),
            count,
            round(mass, 3),
            round(float(values[..., 1].astype("f").mean()), 3),
        )
        trace = values[..., :6].copy()
        trace[..., 0] = values[..., 6]
        trace[..., 1] = values[..., 7] * trace[..., 2]
        np.savez(
            a.out / path.name,
            position=values[..., :6],
            trace=trace,
            colors=count,
            mass=mass,
        )
    print("Predicted in", round(time.monotonic() - start, 1), "s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("measures", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--init", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--families", type=Path)
    p.add_argument("--changed", action="store_true")
    p.add_argument("--steps", type=int, default=5600)
    p.add_argument("--rows", type=int, default=320)
    p.add_argument("--threads", type=int, default=18)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--lr", type=float, default=0.0019)
    p.add_argument("--seed", type=int, default=200528)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    (predict if a.out else fit)(a, pd.read_parquet(a.measures))
