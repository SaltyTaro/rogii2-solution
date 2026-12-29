"""The section-boundary network (kernels/secnet/secnet.py) over full scans. VM, CPU.

  python experiments/secnet_scan.py b12|test MODEL.pt [MODEL2.pt] --out NAME [--jobs 60]
        -> $ROGII_MAIN/secdet/net_<NAME>_<set>/<id>.npz: a, b = P(upper section ends) / P(lower one starts) per 4 rows
           (mean of the models' logits), H
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "kernels", "secnet"))
MAIN = os.environ.get("ROGII_MAIN", "/data/rogii")
OUT = f"{MAIN}/secdet"
Image.MAX_IMAGE_PIXELS = None
TW, DS, BIN = 512, 2, 4
CH, MARGIN = 512, 64            # input rows per chunk and the rows at each end whose output is not used
_NET = {}


def small_rgb(path):
    """The scan at half its rows and TW columns, RGB."""
    im = Image.open(path)
    W, H = im.size
    n = H // DS
    out = np.empty((max(n, 1), TW, 3), np.uint8)
    out[:] = 255
    if im.mode in ("RGB", "RGBA", "L"):
        a = np.asarray(im)
        full = None
    else:
        a, full = None, im.convert("RGB")
        a = np.asarray(full)
    step = 8192
    for r in range(0, n * DS, step):
        blk = a[r:min(r + step, n * DS)]
        if blk.ndim == 2:
            blk = np.repeat(blk[:, :, None], 3, 2)
        out[r // DS:(r + len(blk)) // DS] = cv2.resize(np.ascontiguousarray(blk[:, :, :3]), (TW, len(blk) // DS), interpolation=cv2.INTER_AREA)
    return out, H


def load(paths):
    import torch
    from secnet import SecNet
    torch.set_num_threads(1)
    nets = []
    for p in paths:
        d = torch.load(p, map_location="cpu")
        m = SecNet(d["name"], d["dim"], pretrained=False)
        m.load_state_dict({k: v.float() if v.dtype.is_floating_point else v for k, v in d["state"].items()})
        nets.append(m.eval().to(memory_format=torch.channels_last))
    return nets


def run(nets, D, bf16=True):
    """Logits (2, rows / BIN) of the scan D: chunks of CH rows, only their middle is kept."""
    import torch
    n = len(D)
    E = np.concatenate([np.full((MARGIN, TW, 3), 255, np.uint8), D, np.full((MARGIN + CH, TW, 3), 255, np.uint8)])
    use = CH - 2 * MARGIN
    nb = (n + 1) // 2
    z = np.zeros((2, nb + CH), np.float32)
    starts = list(range(0, n, use))
    with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16, enabled=bf16):
        for k in range(0, len(starts), 4):
            s = starts[k:k + 4]
            x = torch.from_numpy(np.stack([E[q:q + CH] for q in s])).permute(0, 3, 1, 2).float() / 255
            x = x.contiguous(memory_format=torch.channels_last)
            o = sum(m(x).float() for m in nets) / len(nets)
            o = o[:, :, MARGIN // 2:(CH - MARGIN) // 2].numpy()
            for q, v in zip(s, o):
                z[:, q // 2:q // 2 + use // 2] = v
    return z[:, :nb]


def job(item):
    wid, path, models, out = item
    f = f"{out}/{wid}.npz"
    if os.path.exists(f):
        return wid, 0, 0., 0.
    if "n" not in _NET:
        _NET["n"] = load(models)
    t0 = time.time()
    try:
        D, H = small_rgb(path)
    except Exception as e:  # noqa: BLE001
        print("FAILED", wid, repr(e), flush=True)
        return wid, -1, 0., 0.
    t1 = time.time()
    z = run(_NET["n"], D)
    p = 1 / (1 + np.exp(-z))
    np.savez_compressed(f + ".tmp.npz", a=p[0].astype(np.float16), b=p[1].astype(np.float16), H=H)
    os.replace(f + ".tmp.npz", f)
    return wid, z.shape[1], t1 - t0, time.time() - t1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=60)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.set == "test":
        paths = {f[:-4]: f"{MAIN}/{d}/{f}" for d in ("test_images_01", "test_images_02") for f in os.listdir(f"{MAIN}/{d}")}
        ids = list(pd.read_csv(f"{MAIN}/sample_submission.csv", dtype={"id": str}).id)
    else:
        ids = list(pd.read_csv(f"{MAIN}/train_curves_{a.set}.csv", dtype={"id": str}, usecols=["id"]).id)
        paths = {w: f"{MAIN}/train_images_{a.set}/{w}.tif" for w in ids}
    out = f"{OUT}/net_{a.out}_{a.set}"
    os.makedirs(out, exist_ok=True)
    ids.sort(key=lambda w: -os.path.getsize(paths[w]))
    if a.limit:
        ids = ids[len(ids) // 2:][:a.limit]
    t0, n, dec, net = time.time(), 0, 0., 0.
    with Pool(a.jobs) as pool:
        for k, (w, m, d, e) in enumerate(pool.imap_unordered(job, [(w, paths[w], a.models, out) for w in ids], chunksize=1)):
            n, dec, net = n + max(m, 0), dec + d, net + e
            if (k + 1) % 100 == 0:
                print(f"{k + 1}/{len(ids)} scans, {n * BIN / 1e6:.1f} M rows, {time.time() - t0:.0f} s (decode {dec:.0f}, network {net:.0f} core-s)", flush=True)
    print(f"== {a.set}: {len(ids)} scans, {n * BIN / 1e6:.1f} M rows, {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
