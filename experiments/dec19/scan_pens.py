"""Average multi-view posterior estimates of the positions of named pens."""

import argparse
from pathlib import Path
import time
import math
import numpy as np
import torch
from torch.nn import functional as F

import graphite
import groupnet as net
import groups
import pen_net as pn
import style_net
import wells as w


def factory(path, name):
    cp = torch.load(path, map_location="cpu", weights_only=True)
    cls = {"graphite": graphite.Model, "style1": style_net.Model, "pens1": net.Net}[
        name
    ]
    model = (cls(cp["width"], True) if cls == net.Net else cls(cp["width"])).to(
        memory_format=torch.channels_last
    )
    model.load_state_dict(cp["state"])
    return model.eval(), set(cp["train"])


def stats(pred, counts):
    p = pred.softmax(-1)
    v = (pred.logsumexp(-1) - math.log(net.WIDTH)).sigmoid()
    vis = v.mean(0)
    mix = (p * v[..., None]).sum(0) / v.sum(0)[..., None].clamp(min=0.001)
    zz = F.pad(mix, (3, 3))
    q = sum(
        h * zz[..., i : i + net.WIDTH]
        for i, h in enumerate((0.055, 0.50, 0.945, 1.0, 0.945, 0.50, 0.055))
    )
    peak, best = q.max(-1)
    k = best.clamp(1, net.WIDTH - 2)
    a, b, c = q.gather(-1, k[..., None] + torch.arange(-1, 2)).unbind(-1)
    smooth = net.XX[best] + ((c - a) / (2 * b - a - c).clamp(min=1e-5)).clamp(-1.0, 1.0)
    d = net.XX - smooth[..., None]
    mean = (d * mix).sum(-1).clamp(-32, 32)
    spread = (d.square() * mix).sum(-1).sqrt()
    per_view = (p * net.XX).sum(-1)
    scatter = per_view.std(0, unbiased=False)
    parts = torch.stack((smooth, peak * vis, vis, mean, spread, scatter), -1)
    if not torch.isfinite(parts).all():
        raise ArithmeticError("Nonfinite pen estimates")
    return parts.numpy().astype(np.float16), counts.softmax(-1).mean(0).numpy()


@torch.inference_mode()
def run(a):
    model, training = factory(a.models / (a.name + ".pt"), a.name)
    files = sorted(a.root.glob("*.npz"))
    if training & set(f.stem for f in files):
        raise ValueError("Training overlap")
    left = groups.HALF - net.WIDTH
    t = time.monotonic()
    n = 0
    for j, path in enumerate(files):
        dst = a.dest / path.name
        if dst.is_file():
            continue
        with np.load(path) as z:
            if pn.purity(z["hist"]) < a.min_purity:
                continue
            slots = z["slots"]
        image = np.load(path.with_suffix(".npy"))
        hint = graphite.count_hint(torch.from_numpy((slots >= 0).sum(-1))).mean()
        style = torch.from_numpy(style_net.palette_style(image))
        pos, cnt = [], []
        for batch in torch.from_numpy(image).split(a.batch):
            y = []
            c = []
            for axes in ([], [1, 2], [2], [1])[: a.views]:
                pix = batch[:, :, left : left + 2 * net.WIDTH]
                if axes:
                    pix = pix.flip(axes)
                if a.name == "graphite":
                    est, count = model(pix, hint.expand(len(batch)))
                elif a.name == "style1":
                    est, count = model(pix, style.expand(len(batch), -1))
                else:
                    est, count = model(pix)
                y.append(est.flip([i + 1 for i in axes]) if axes else est)
                c.append(count)
            trace, count = stats(torch.stack(y), torch.stack(c))
            pos.append(trace)
            cnt.append(count)
        np.savez(dst, trace=np.concatenate(pos), count=np.concatenate(cnt))
        n += len(slots)
        if j < 2 or (j + 1) % 10 == 0:
            print(f"{j + 1}/{len(files)} {n} strips {time.monotonic() - t:.1f}s")
    print(f"Completed {a.name} {n} strips in {time.monotonic() - t:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("name", choices=("graphite", "pens1", "style1"))
    p.add_argument("--models", type=Path, default=w.DATA / "dec18")
    p.add_argument("--min-purity", type=float, default=0.88)
    p.add_argument("--threads", type=int, default=14)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--views", type=int, default=4, choices=(1, 2, 4))
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    a.dest.mkdir(exist_ok=True, parents=True)
    run(a)
