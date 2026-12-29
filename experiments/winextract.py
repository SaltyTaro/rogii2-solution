"""Extract for round 6 (window-level chain choice): K finished chains, one row per 1,600-row block.

b12:  every scoring window of the metric (zone-clipped, as scored) -> labels true_<c> = the metric's window score of
      chain c (exact: their well means reproduce each chain's score), plus the label-free features below.
test: every block where any chain has a curve point -> the label-free features only.
Label-free features (computed the same way for b12 and test, on the whole block, no zone):
  agree_<i>_<j> = metric window score of chain i's curves against chain j's curves as the annotation (1 if both are
                  empty in the block, 0 if only chain j is)
  npts_<c>, ncurv_<c> = chain c's polyline vertices / curves with a vertex inside [ya, ya + 1600)
Also copies each chain's curves for the extract's wells (chain<c>.csv.zip: id, curves) and writes wells.csv (id,
mode, and for b12 the reporting-only n_gt bucket; never a feature).
  python experiments/winextract.py OUT --chains NAME0 NAME1 ... [--split test] [--wells FILE] [--exclude FILE]
  NAME = eval/<name> for b12, subs/<name> for test; chain 0 is the incumbent.  env JOBS (default 16)
"""
import argparse
import ctypes
import glob
import itertools
import os
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd

DATA = os.environ.get("ROGII_DATA", "/data/rogii")
sys.path.insert(0, DATA)
import metric as M  # noqa: E402

JOB = {}
BIG = 1e7
EMPTY = (np.zeros((0, 2)), np.zeros(0, np.int64), np.zeros(0, np.int64), 0)


def parsed(cell):
    """A curves cell -> (flattened arrays for the kernel, list of (n, 2) vertex arrays per curve)."""
    curves = M._parse_curves(cell if isinstance(cell, str) else "[]", ValueError, "curves")
    return M._flat(curves) + (len(curves),), [np.concatenate(c) if c else np.zeros((0, 2)) for c in curves]


def windows_of(g, p, zone):
    """The kernel's window results for ref g and pred p (flattened) inside zone."""
    zone = np.ascontiguousarray(zone, dtype=np.float64)
    n = ctypes.c_int64(0)
    ptr = M._NATIVE.wm_windows(
        g[0].ctypes.data_as(ctypes.c_void_p), len(g[1]), g[1].ctypes.data_as(ctypes.c_void_p),
        g[2].ctypes.data_as(ctypes.c_void_p), g[3],
        p[0].ctypes.data_as(ctypes.c_void_p), len(p[1]), p[1].ctypes.data_as(ctypes.c_void_p),
        p[2].ctypes.data_as(ctypes.c_void_p), p[3],
        zone.ctypes.data_as(ctypes.c_void_p), len(zone), float(M.WINDOW), ctypes.byref(n))
    if not ptr and n.value:
        raise RuntimeError("native kernel failed")
    return M._decode_windows(M._take(ptr, n))[0] if ptr else []


def score(ref, pred, zone):
    """Window score of pred against ref in a one-window zone; 1 if ref and pred are both empty there, 0 if ref only."""
    res = windows_of(ref, pred, zone)
    if res:
        return float(np.mean([r[0] for r in res]))
    return 1.0 if not windows_of(pred, ref, zone) else 0.0


def well(wid):
    chains = [parsed(s.get(wid)) for s in JOB["subs"]]
    K = len(chains)
    if JOB["split"] == "b12":
        gt = parsed(JOB["sol"].at[wid, "curves"])[0]
        zone = M._parse_zone(JOB["sol"].at[wid, "zone"])
        blocks = []
        for ya in np.arange(np.floor(zone[:, 1].min() / M.WINDOW) * M.WINDOW, zone[:, 3].max(), M.WINDOW):
            zc = zone.copy()
            zc[:, 1], zc[:, 3] = np.maximum(zc[:, 1], ya), np.minimum(zc[:, 3], ya + M.WINDOW)
            zc = zc[zc[:, 3] > zc[:, 1]]
            if len(zc) and windows_of(gt, EMPTY, zc):
                blocks.append((ya, zc))
    else:
        ys = np.concatenate([c[0][0][:, 1] for c in chains if len(c[0][0])] or [np.zeros(0)])
        blocks = [(ya, None) for ya in np.unique(np.floor(ys / M.WINDOW) * M.WINDOW)]
    rows = []
    for ya, zc in blocks:
        bz = np.array([[-BIG, ya, BIG, ya + M.WINDOW]])
        r = dict(id=wid, ya=int(ya))
        if zc is not None:
            for c in range(K):
                r[f"true_{c}"] = score(gt, chains[c][0], zc)
        for i, j in itertools.permutations(range(K), 2):
            r[f"agree_{i}_{j}"] = score(chains[j][0], chains[i][0], bz)
        for c in range(K):
            inb = [(v[:, 1] >= ya) & (v[:, 1] < ya + M.WINDOW) for v in chains[c][1]]
            r[f"npts_{c}"] = int(sum(m.sum() for m in inb))
            r[f"ncurv_{c}"] = int(sum(m.any() for m in inb))
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--chains", nargs="+", required=True)
    ap.add_argument("--split", default="b12", choices=["b12", "test"])
    ap.add_argument("--wells", help="only these ids (one per line)")
    ap.add_argument("--exclude", help="leave these ids out (one per line), e.g. the lock-box")
    a = ap.parse_args()
    assert M._NATIVE is not None, "needs the metric's native kernel (Linux x86_64)"
    kind = "eval" if a.split == "b12" else "subs"
    subs = [pd.read_csv(f"{DATA}/{kind}/{n}/submission.csv.zip", dtype={"id": str}).set_index("id")["curves"]
            for n in a.chains]
    mode = pd.read_csv(f"{DATA}/kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")["mode"]
    if a.split == "b12":
        sol = pd.read_csv(f"{DATA}/train_curves_b12.csv", dtype={"id": str}).set_index("id")
        JOB["sol"] = sol
        ids = list(sol.index)
    else:
        ids = list(subs[0].index)
        from PIL import Image   # scan mode from the TIFF header, as pipeline/pool_curves.py
        Image.MAX_IMAGE_PIXELS = None   # header only; some test scans exceed PIL's decompression-bomb limit
        mode = pd.Series({os.path.splitext(os.path.basename(f))[0]: Image.open(f).mode
                          for f in glob.glob(f"{DATA}/test_images_0*/*.tif")})
    if a.wells:
        keep = set(open(a.wells).read().split())
        ids = [w for w in ids if w in keep]
    if a.exclude:
        drop = set(open(a.exclude).read().split())
        ids = [w for w in ids if w not in drop]
    JOB.update(subs=subs, split=a.split)
    os.makedirs(a.out, exist_ok=True)
    with get_context("fork").Pool(int(os.environ.get("JOBS", "16"))) as pool:
        rows = [r for rs in pool.imap_unordered(well, ids, chunksize=2) for r in rs]
    df = pd.DataFrame(rows).sort_values(["id", "ya"], ignore_index=True)
    df.to_parquet(f"{a.out}/windows.parquet", index=False)
    w = pd.DataFrame({"id": ids})
    if mode is not None:
        w["mode"] = mode.reindex(ids).values
    if a.split == "b12":
        n_gt = pd.Series({i: len(M._parse_curves(JOB["sol"].at[i, "curves"], ValueError, "gt")) for i in ids})
        w["n_gt_bucket"] = pd.cut(n_gt.reindex(ids).values, [0, 1, 2, 4, 8, 16, 10**6],
                                  labels=["1", "2", "3-4", "5-8", "9-16", "17+"]).astype(str)
    w.to_csv(f"{a.out}/wells.csv", index=False)
    for c, s in enumerate(subs):
        s.reindex(ids).rename("curves").reset_index().to_csv(
            f"{a.out}/chain{c}.csv.zip", index=False, compression={"method": "zip", "archive_name": f"chain{c}.csv"})
    pd.Series(a.chains, name="chain").to_csv(f"{a.out}/chains.csv", index_label="c")
    print(f"{a.out}: {len(ids)} wells, {len(df)} blocks, chains {a.chains}")
    if a.split == "b12":
        for c in range(len(subs)):
            pw = df.groupby("id")[f"true_{c}"].mean()
            print(f"  chain {c} {a.chains[c]}: well mean {pw.mean():.6f} over {len(pw)} wells")


if __name__ == "__main__":
    main()
