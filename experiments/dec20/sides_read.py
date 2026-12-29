"""Infer the outgoing and incoming pen depths on each proposed track."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

import sides_net as s


@torch.inference_mode()
def infer(a):
    cp = torch.load(a.model, map_location="cpu", weights_only=True)
    net = s.model(cp["width"])
    net.load_state_dict(cp["state"])
    net.eval()
    paths = sorted(a.root.glob("*.npz"))
    if set(cp["train"]) & {p.stem for p in paths}:
        raise ValueError("Training image in the inference set")
    print("Reader trained for", cp["epochs"], "epochs on", len(cp["train"]), "wells")
    start = time.monotonic()
    n = 0
    for j, p in enumerate(paths, 1):
        with np.load(p) as z:
            x = torch.from_numpy(z["x"])
            coords = z["coords"]
            width = torch.as_tensor(coords[:, 1] - coords[:, 0])
            meta = s.description(torch.full_like(width, int(z["mode"])), width)
        y = torch.zeros((len(x), s.ts.HEIGHT, s.ts.LEVEL))
        for i in range(0, len(x), a.batch):
            sl = slice(i, i + a.batch)
            b = x[sl].float().div_(127.5).sub_(1.0)
            for h, v in [(False, False), (False, True), (True, False), (True, True)][
                : a.views
            ]:
                u = b.flip(2) if h else b
                if v:
                    u = u.flip(1)
                f = net(u, meta[sl])
                y[sl] += s.reverse(f, h, v)
        n += len(y)
        out = (y / a.views).sigmoid()
        if not out.isfinite().all():
            raise ValueError(p.stem)
        with (a.dest / (p.stem + ".tmp")).open("wb") as f:
            np.savez(f, prob=out.half().numpy(), coords=coords)
        (a.dest / (p.stem + ".tmp")).replace(a.dest / p.name)
        if j % 100 == 0 or j == len(paths):
            print(f"{j} wells {n} tiles {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for nm in ("root", "model", "dest"):
        p.add_argument(nm, type=Path)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--views", type=int, choices=[1, 2, 4], default=4)
    a = p.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    infer(a)
