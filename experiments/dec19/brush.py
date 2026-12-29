"""Retain the spatial uncertainty of the sector model around every pen."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

import azimuth
import radius_net


@torch.inference_mode()
def bake(a):
    cp = torch.load(a.model, map_location="cpu", weights_only=True)
    model = radius_net.Radius(cp["width"]).to(memory_format=torch.channels_last)
    model.load_state_dict(cp["state"])
    model.eval()
    a.dest.mkdir(exist_ok=False, parents=True)
    data = pd.read_parquet(a.measures)
    files = {f.stem: f for f in a.source.glob("*.npz")}
    if set(files) & set(cp["train"]):
        raise ValueError("Training data in prediction")
    start = time.monotonic()
    n = 0
    for row in data[data.id.isin(files) & (data.pure > 0.9)].itertuples():
        path = files[row.id]
        with np.load(path) as f:
            center = torch.from_numpy(f["center"]).float()
        image = torch.from_numpy(np.load(path.with_suffix(".npy")))
        family = azimuth.layout(row)
        pieces = []
        for j in range(0, len(image), a.batch):
            x = image[j : j + a.batch, :, 16:-16]
            c = center[j : j + a.batch]
            acc = []
            for axes in ([], [1, 2], [2], [1]):
                cent = c.flip(1) if 1 in axes else c
                shape = torch.full((len(x),), family, dtype=torch.long)
                logits, wide, narrow, _ = model(
                    x.flip(axes) if axes else x, shape, -cent if 2 in axes else cent
                )
                probs = torch.stack(
                    [logits.softmax(-1), wide.sigmoid(), narrow.sigmoid()], dim=0
                )
                acc.append(probs.flip([axis + 2 for axis in axes]) if axes else probs)
            m = torch.stack(acc)
            p, wide, narrow = m.mean(0).unbind(0)
            u = m[:, 1].std(0, unbiased=False)
            raw = torch.stack([p.sqrt(), wide, narrow, 2.0 * u], -1)
            if not raw.isfinite().all():
                raise ArithmeticError("Bad probabilities")
            pieces.append((raw * 255).round().clamp(0, 255).byte().numpy())
        np.save(a.dest / path.with_suffix(".npy").name, np.concatenate(pieces))
        n += len(image)
        if n % 400 < len(image):
            print(f"{n} strips in {time.monotonic() - start:.1f}s")
    print(f"Finished {n} strips in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("measures", type=Path)
    p.add_argument("--threads", type=int, default=17)
    p.add_argument("--batch", type=int, default=10)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    bake(a)
