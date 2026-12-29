"""Strip CNN: piece quality q from the straightened image strip (run on the VM, CPU torch).

  python experiments/stripcnn.py cv  --train v4-pool4c:b12 v5b11-uplain:b11 [--epochs 4] [--folds 5] [--procs 6]
  python experiments/stripcnn.py fit --train ... --test v4-pool4c        (all labelled pieces -> test predictions)

Strips come from strips.py (strips_<split>.npy + index). Target q (best F vs any GT curve, from qlab_<split>.parquet;
unlabelled pieces are not trained on). cv: folds grouped by well on the FIRST set, with GroupKFold over its pieces in
pieces_<split>.parquet order, i.e. the same folds as selector.py / stage2.py; the other sets are always in training.
Every piece of the first set gets an out-of-fold score -> eval/NAME/cnn_oof.parquet (id, curve, ya, cnn_q).
fit: one model on all labelled pieces of all sets -> subs/TEST/cnn_test.parquet. Folds run as parallel processes.
"""
import argparse
import os
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

DATA = os.environ.get("ROGII_DATA", "/data/rogii")


def root_of(name, split):
    return f"{DATA}/{'subs' if split == 'test' else 'eval'}/{name}"


def load_set(spec):
    name, split = (spec.split(":") + ["b12"])[:2]
    r = root_of(name, split)
    idx = pd.read_parquet(f"{r}/strips_{split}_index.parquet")
    idx["row"] = np.arange(len(idx))
    if split != "test":
        ql = pd.read_parquet(f"{r}/qlab_{split}.parquet")[["id", "curve", "ya", "q"]]
        idx = idx.merge(ql, on=["id", "curve", "ya"], how="left")
    return dict(name=name, split=split, root=r, idx=idx, path=f"{r}/strips_{split}.npy")


def net():
    import torch.nn as nn

    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
    return nn.Sequential(blk(8, 24), nn.MaxPool2d(2), blk(24, 48), nn.MaxPool2d(2), blk(48, 96), nn.MaxPool2d(2),
                         blk(96, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, 1))


def run(job):
    """Train on (set, rows) lists, predict on others; returns predictions per predict-list entry."""
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(job["threads"])
    torch.manual_seed(job["seed"])
    rng = np.random.default_rng(job["seed"])
    arrs = {p: np.load(p, mmap_mode="r") for p in job["paths"]}
    # training data in RAM (uint8)
    Xs, ys = [], []
    for p, rows, y in job["train"]:
        Xs.append(np.asarray(arrs[p][np.sort(rows)]))
        ys.append(y[np.argsort(rows)])
    X = np.concatenate(Xs)
    y = np.concatenate(ys).astype(np.float32)
    n = len(X)
    m = net().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    bs = 256
    steps = job["epochs"] * (n // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    m.train()
    step = 0
    for ep in range(job["epochs"]):
        perm = rng.permutation(n)
        tot = 0.0
        for b in range(n // bs):
            ix = perm[b * bs:(b + 1) * bs]
            xb = torch.from_numpy(X[ix]).float().div_(255.0)
            if rng.random() < 0.5:   # left-right flip of the profiles
                xb = xb.flip(3)
            xb = xb.contiguous(memory_format=torch.channels_last)
            yb = torch.from_numpy(y[ix])
            loss = F.binary_cross_entropy_with_logits(m(xb).squeeze(1), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            tot += float(loss)
        print(f"[{job['tag']}] epoch {ep + 1}/{job['epochs']}: loss {tot / max(1, n // bs):.4f}, "
              f"{(time.time() - t0) / 60:.1f} min, {n} samples", flush=True)
    m.eval()
    out = []
    with torch.no_grad():
        for p, rows in job["predict"]:
            pr = np.zeros(len(rows), np.float32)
            for b in range(0, len(rows), 2048):
                r = rows[b:b + 2048]
                o = np.argsort(r)
                xb = torch.from_numpy(np.asarray(arrs[p][r[o]])).float().div_(255.0).contiguous(
                    memory_format=torch.channels_last)
                v = 0.5 * (torch.sigmoid(m(xb)) + torch.sigmoid(m(xb.flip(3)))).squeeze(1).numpy()
                pr[b + o] = v
            out.append(pr)
    return job["tag"], out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cv", "fit"])
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    sets = [load_set(s) for s in a.train]
    paths = [s["path"] for s in sets]
    threads = max(1, 62 // (a.folds if a.cmd == "cv" else 1))

    def lab_rows(s, mask=None):
        d = s["idx"] if mask is None else s["idx"][mask]
        d = d[d.q.notna()]
        return d.row.values, d.q.values

    jobs = []
    if a.cmd == "cv":
        from sklearn.model_selection import GroupKFold
        s0 = sets[0]
        pieces = pd.read_parquet(f"{s0['root']}/pieces_{s0['split']}.parquet")[["id", "curve", "ya"]]
        fold = np.zeros(len(pieces), int)
        for k, (_, va) in enumerate(GroupKFold(a.folds).split(pieces, groups=pieces.id.values)):
            fold[va] = k
        fw = pieces.assign(fold=fold).drop_duplicates("id").set_index("id").fold
        f0 = fw.reindex(s0["idx"].id).values
        assert not np.isnan(f0.astype(float)).any(), "strips index has wells the pieces file lacks"
        for k in range(a.folds):
            tr = [(s0["path"], *lab_rows(s0, f0 != k))] + [(s["path"], *lab_rows(s)) for s in sets[1:]]
            jobs.append(dict(tag=f"fold{k}", seed=k, threads=threads, epochs=a.epochs, paths=paths, train=tr,
                             predict=[(s0["path"], s0["idx"].row.values[f0 == k])]))
    else:
        te = load_set(f"{a.test}:test")
        paths.append(te["path"])
        jobs.append(dict(tag="all", seed=0, threads=62, epochs=a.epochs, paths=paths,
                         train=[(s["path"], *lab_rows(s)) for s in sets], predict=[(te["path"], te["idx"].row.values)]))
    with get_context("spawn").Pool(min(a.procs, len(jobs))) as pool:
        res = dict(pool.map(run, jobs, chunksize=1))
    if a.cmd == "cv":
        s0 = sets[0]
        pred = np.zeros(len(s0["idx"]), np.float32)
        for k in range(a.folds):
            pred[f0 == k] = res[f"fold{k}"][0]
        out = s0["idx"][["id", "curve", "ya"]].assign(cnn_q=pred)
        out.to_parquet(f"{s0['root']}/cnn_oof.parquet")
        from sklearn.metrics import roc_auc_score
        m = s0["idx"].q.notna().values
        g = (s0["idx"].q.values[m] >= 0.5).astype(int)
        print(f"strip CNN OOF on {s0['name']}: AUC vs good {roc_auc_score(g, pred[m]):.4f}, "
              f"corr with q {np.corrcoef(pred[m], s0['idx'].q.values[m])[0, 1]:.4f} -> {s0['root']}/cnn_oof.parquet")
    else:
        out = te["idx"][["id", "curve", "ya"]].assign(cnn_q=res["all"][0])
        out.to_parquet(f"{te['root']}/cnn_test.parquet")
        print(f"strip CNN test predictions: {len(out)} -> {te['root']}/cnn_test.parquet")


if __name__ == "__main__":
    main()
