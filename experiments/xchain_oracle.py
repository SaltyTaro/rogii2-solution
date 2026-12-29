"""Label ceiling of CURVE-level edits across finished chains (round 8 planning), on top of a base submission.

Window choice (rounds 6-7) takes ALL curves of one chain in a 1,600-row window. A curve-level edit keeps the base and,
per scoring window, ADDS one curve of another chain (its stretch inside the window, as a new curve: a curve cut between
windows costs nothing) or DROPS a base curve's stretch there. This measures, with the metric's own window scores:
  add1 / drop1   the best SINGLE add / drop in each window (or none)
  both           greedy over adds and drops together while the window score rises (at most MAX moves)
Candidates = every curve of every chain with a segment in the window (chains = eval names; duplicates of base curves
simply fail to raise the score). Curves keep only their segments touching the window band before scoring (the zone
is clipped to the band too, so the metric drops the rest; resampling phase can shift scores by ~1e-4).
  python experiments/xchain_oracle.py BASE --chains NAME0 NAME1 ... [--max 4] [--jobs 32] [--out FILE.parquet]
Prints the well mean / test-mix for base and each oracle by scan mode, the number of moves by kind, and how many
accepted adds come from each chain; --out writes one row per scoring window (id, ya, s_base, s_add1, s_drop1, s_both).
"""
import argparse
import ctypes
import os
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd

DATA = os.environ.get("ROGII_DATA", "/data/rogii")
sys.path.insert(0, DATA)
import metric as M  # noqa: E402

# sources may be uncapped candidate pools: the 300-curve / point limits apply to submissions, not to reading
M.MAX_CURVES, M.MAX_POINTS = 10 ** 7, 10 ** 12

W = M.WINDOW
MIX = {"RGB": .569, "1": .192, "P": .184, "RGBA": .051}
JOB = {}


def windows_of(g, p, zone):
    zone = np.ascontiguousarray(zone, dtype=np.float64)
    n = ctypes.c_int64(0)
    ptr = M._NATIVE.wm_windows(
        g[0].ctypes.data_as(ctypes.c_void_p), len(g[1]), g[1].ctypes.data_as(ctypes.c_void_p),
        g[2].ctypes.data_as(ctypes.c_void_p), g[3],
        p[0].ctypes.data_as(ctypes.c_void_p), len(p[1]), p[1].ctypes.data_as(ctypes.c_void_p),
        p[2].ctypes.data_as(ctypes.c_void_p), p[3],
        zone.ctypes.data_as(ctypes.c_void_p), len(zone), float(W), ctypes.byref(n))
    if not ptr and n.value:
        raise RuntimeError("native kernel failed")
    return M._decode_windows(M._take(ptr, n))[0] if ptr else []


def flat(curves):
    """list of curves, each a list of (n, 2) parts -> the kernel's flattened arrays."""
    return M._flat(curves) + (len(curves),)


def score(gt, curves, zc):
    res = windows_of(gt, flat(curves), zc)
    return float(np.mean([r[0] for r in res])) if res else 0.0


def prep(curve):
    """A parsed curve (list of (n, 2) parts) -> list of (part, ymin, ymax), parts with >= 2 vertices."""
    return [(p, p[:, 1].min(), p[:, 1].max()) for p in curve if len(p) > 1]


def clip(curve, lo, hi):
    """Keep every segment of the curve that touches rows [lo, hi] (whole segments: the metric's zone, clipped to the
    window, drops what lies outside). -> list of parts, [] when nothing touches the band."""
    out = []
    for part, ymin, ymax in curve:
        if ymax < lo or ymin > hi:
            continue
        y = part[:, 1]
        seg = (np.minimum(y[:-1], y[1:]) <= hi) & (np.maximum(y[:-1], y[1:]) >= lo)
        d = np.diff(np.r_[0, seg.astype(np.int8), 0])
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            out.append(part[a:b + 1])
    return out


def greedy(gt, zc, base, cands, kinds, mx):
    """Greedy moves ('add' from cands, 'drop' from base) while the window score rises. -> (score, moves)."""
    cur, pool, s, moves = list(base), list(cands), score(gt, base, zc), []
    for _ in range(mx):
        best = (s + 1e-9, None)
        if "add" in kinds:
            for j, (src, c) in enumerate(pool):
                v = score(gt, cur + [c], zc)
                if v > best[0]:
                    best = (v, ("add", j, src))
        if "drop" in kinds:
            for j in range(len(cur)):
                v = score(gt, cur[:j] + cur[j + 1:], zc)
                if v > best[0]:
                    best = (v, ("drop", j, None))
        if best[1] is None:
            break
        s, (kind, j, src) = best[0], best[1]
        if kind == "add":
            cur.append(pool.pop(j)[1])
        else:
            cur.pop(j)
        moves.append((kind, src))
    return s, moves


def well(wid):
    sol = JOB["sol"]
    gt = flat(M._parse_curves(sol.at[wid, "curves"], ValueError, "gt"))
    zone = M._parse_zone(sol.at[wid, "zone"])
    base = [prep(c) for c in M._parse_curves(JOB["base"].get(wid, "[]") or "[]", ValueError, "base")]
    chains = [[prep(c) for c in M._parse_curves(s.get(wid, "[]") or "[]", ValueError, "chain")] for s in JOB["subs"]]
    rows = []
    for ya in np.arange(np.floor(zone[:, 1].min() / W) * W, zone[:, 3].max(), W):
        zc = zone.copy()
        zc[:, 1], zc[:, 3] = np.maximum(zc[:, 1], ya), np.minimum(zc[:, 3], ya + W)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if not len(zc) or not windows_of(gt, flat([]), zc):
            continue
        lo, hi = ya, ya + W
        b = [c for c in (clip(cv, lo, hi) for cv in base) if c]
        cands = [(k, c) for k, ch in enumerate(chains) for c in (clip(cv, lo, hi) for cv in ch) if c]
        s0 = score(gt, b, zc)
        r = dict(id=wid, ya=int(ya), s_base=s0, n_base=len(b), n_cand=len(cands))
        # single best add / drop (first greedy step), then the greedy over both kinds
        add1 = max([score(gt, b + [c], zc) for _, c in cands] or [s0])
        drop1 = max([score(gt, b[:j] + b[j + 1:], zc) for j in range(len(b))] or [s0])
        r["s_add1"], r["s_drop1"] = max(add1, s0), max(drop1, s0)
        s, mv = greedy(gt, zc, b, cands, ("add", "drop"), JOB["max"])
        r["s_both"], r["n_both"] = s, len(mv)
        r["n_both_add"] = sum(m[0] == "add" for m in mv)
        for k in range(len(chains)):
            r[f"add_from_{k}"] = sum(m == ("add", k) for m in mv)
        rows.append(r)
    return rows


def init(job):
    JOB.update(job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--chains", nargs="+", required=True)
    ap.add_argument("--max", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--wells", help="only these ids (one per line)")
    ap.add_argument("--out")
    a = ap.parse_args()
    rd = lambda n: pd.read_csv(f"{DATA}/eval/{n}/submission.csv.zip", dtype={"id": str}).set_index("id")["curves"]
    sol = pd.read_csv(f"{DATA}/train_curves_b12.csv", dtype={"id": str}).set_index("id")
    ids = list(sol.index)
    if a.wells:
        keep = set(open(a.wells).read().split())
        ids = [i for i in ids if i in keep]
    job = dict(sol=sol, base=rd(a.base), subs=[rd(n) for n in a.chains], max=a.max)
    with get_context("fork").Pool(a.jobs, initializer=init, initargs=(job,)) as pool:
        rows = [r for rs in pool.imap_unordered(well, ids, chunksize=2) for r in rs]
    df = pd.DataFrame(rows)
    if a.out:
        df.to_parquet(a.out, index=False)
    mode = pd.read_csv(f"{DATA}/kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")["mode"]
    print(f"{df.id.nunique()} wells, {len(df)} scoring windows, base curves / window {df.n_base.mean():.2f}, "
          f"candidates / window {df.n_cand.mean():.1f}")
    pw = f"{DATA}/eval/{a.base}/per_well.csv"
    if os.path.exists(pw):   # the band clipping must reproduce the official per-well scores of the base
        off = pd.read_csv(pw, dtype={"id": str}).set_index("id")["score"]
        d = (df.groupby("id").s_base.mean() - off.reindex(df.id.unique())).abs()
        print(f"base vs its official per_well.csv: max |diff| {d.max():.2e}, wells off by > 1e-6: {(d > 1e-6).sum()}")
    base = None
    for col in ("s_base", "s_add1", "s_drop1", "s_both"):
        per = df.groupby("id")[col].mean()
        g = per.groupby(mode.reindex(per.index).values).mean()
        tm = sum(MIX[m] * g[m] for m in g.index if m in MIX) / sum(MIX[m] for m in g.index if m in MIX)
        if base is None:
            base = (per.mean(), tm, g)
        print(f"{col:7s} b12 {per.mean():.5f} ({per.mean() - base[0]:+.5f})  test-mix {tm:.5f} ({tm - base[1]:+.5f})  "
              + "  ".join(f"{k} {g[k] - base[2][k]:+.4f}" for k in sorted(g.index)))
    print(f"greedy moves per window {df.n_both.mean():.3f} ({df.n_both_add.mean():.3f} adds); windows changed "
          f"{(df.n_both > 0).mean():.3f}; one add helps in {(df.s_add1 > df.s_base + 1e-9).mean():.3f} of windows, one "
          f"drop in {(df.s_drop1 > df.s_base + 1e-9).mean():.3f}")
    print("accepted adds by source chain (both): " + "  ".join(
        f"{n}: {int(df[f'add_from_{k}'].sum())}" for k, n in enumerate(a.chains)))


if __name__ == "__main__":
    main()
