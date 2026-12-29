"""Save compact two-row trajectories for several views of the same strip."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

import groupnet
import groups


@torch.inference_mode()
def infer(a):
    state = torch.load(a.model, map_location="cpu", weights_only=True)
    if not state.get("full", False):
        raise ValueError("Requires a checkpoint fitted with --full-pixels")
    model = groupnet.Net(state["width"], True).to(memory_format=torch.channels_last)
    model.load_state_dict(state["state"])
    model.eval()
    data, _, index = groupnet.dataset(a.high, a.tag, 4, 0, None, full=True)
    dirs = ("normal", "reflect", "reverse", "both")
    for dx in a.offsets:
        start = time.time()
        left = groups.HALF - groupnet.WIDTH + dx
        if left < 0 or left + 2 * groupnet.WIDTH > groups.WD:
            raise ValueError(f"Offset {dx} extends past the image strip")
        for view in dirs:
            dest = a.out / f"offset{dx}-{view}"
            dest.mkdir(exist_ok=True, parents=True)
            axes = []
            if view in ("reverse", "both"):
                axes.append(1)
            if view in ("reflect", "both"):
                axes.append(2)
            for (_, key), sub in index.groupby(["tag", "id"]):
                out, count = [], []
                series = data[sub.index.to_numpy(copy=True)]
                for batch in torch.split(series, a.batch):
                    crop = batch[:, :, left : left + 2 * groupnet.WIDTH]
                    if axes:
                        crop = crop.flip(axes)
                    pred, cnt = model(crop)
                    if axes:
                        pred = pred.flip([d + 1 for d in axes])
                    out.append(groupnet.dense_paths(pred))
                    count.append(cnt.softmax(1).numpy())
                np.savez(dest / (key + ".npz"), trace=np.concatenate(out), count=np.concatenate(count))
            print(f"Offset {dx} {view} in {time.time() - start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("high", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--offsets", type=int, nargs="+", default=[0])
    parser.add_argument("--tag", choices=["test", "validation"], default="validation")
    parser.add_argument("--threads", type=int, default=22)
    parser.add_argument("--batch", type=int, default=16)
    a = parser.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    infer(a)


if __name__ == "__main__":
    main()
