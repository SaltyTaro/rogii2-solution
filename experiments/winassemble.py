"""Assemble a submission from a window-level chain choice (round 6): every row y belongs to the block
floor(y / 1600); each chain keeps the vertices of its curves that fall in the blocks chosen for it, and its curves are
split with a null wherever they leave those blocks (a curve cut between windows is not penalised: pieces joined with
null gaps count as one curve). Blocks missing from the choice take chain 0 (the incumbent).

Segments that cross a block boundary are split there first (vertices at rows B - 1 and B + 1, x interpolated), so
each block keeps its stretch; the shared boundary row B itself is kept by neither chain where the two windows' chains
differ (without it, the medoid check lost 0.0018 to dropped long straight segments). If a well
would exceed the metric's 300 curves, it falls back to chain 0 entirely (counted in the report).
  python experiments/winassemble.py OUT --chains NAME0 NAME1 ... --choice CHOICE.parquet [--split test]
  b12: writes eval/OUT/submission.csv.zip and prints the official metric (mean, test-mix, modes) for it and for
       chain 0; test: writes subs/OUT/submission.csv.zip (then run experiments/check_sub.py on it)
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

DATA = os.environ.get("ROGII_DATA", "/data/rogii")
CAP = 300
W = 1600
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slotpack as SP  # noqa: E402  (ROGII_PACK=0: the old cap by reverting blocks)


def split_runs(points, keep):
    """Vertices (list, None = gap) -> parts of consecutive kept vertices (lists of [x, y])."""
    parts, cur = [], []
    for p, k in zip(points, keep):
        if p is not None and k:
            cur.append(p)
        else:
            if len(cur) > 1:
                parts.append(cur)
            cur = []
    if len(cur) > 1:
        parts.append(cur)
    return parts


def densify(curve):
    """Split every segment that crosses a block boundary B with vertices at rows B - 1 and B (x interpolated), so
    that cutting at block boundaries keeps each block's stretch of the segment. Long straight segments (bridged
    annotation gaps, 40-100+ rows) would otherwise vanish from both windows when they are cut."""
    out = []
    for k, p in enumerate(curve):
        if k and p is not None and curve[k - 1] is not None:
            (x0, y0), (x1, y1) = curve[k - 1], p
            if y0 != y1:
                lo, hi = min(y0, y1), max(y0, y1)
                rows = set()
                # every boundary B in [lo, hi], endpoints included: round 3's cuts leave vertices ON boundary rows
                # (a straight segment from y = 1600.0 to 3200.0 must keep its stretch 1601..3199)
                for b in range(int(math.ceil(lo / W)), int(math.floor(hi / W)) + 1):
                    for y in (b * W - 1, b * W + 1):
                        if lo < y < hi:
                            rows.add(y)
                for y in sorted(rows, reverse=y1 < y0):
                    t = (y - y0) / (y1 - y0)
                    out.append([int(round(x0 + t * (x1 - x0))), int(y)])
        out.append(p)
    return out


def owns(owner, y, c, default):
    """Does chain c own row y? Row B = k * 1600 lies in BOTH windows around it: where their chains differ, nobody
    keeps it (a horizontal stroke on it would be a spurious curve in the other chain's window)."""
    b = int(y // W) * W
    if y == b and owner.get(b - W, default) != owner.get(b, default):
        return False
    return owner.get(b, default) == c


def assemble(cells, owner, default=0):
    """cells: per chain the curves JSON; owner: dict block start -> chain (others: default). -> list of curves."""
    out = []
    for c, cell in enumerate(cells):
        for curve in json.loads(cell) if isinstance(cell, str) else []:
            curve = densify(curve)
            keep = [p is not None and owns(owner, p[1], c, default) for p in curve]
            if not any(keep):
                continue
            parts = split_runs(curve, keep)
            if parts:
                merged = []
                for k, part in enumerate(parts):
                    if k:
                        merged.append(None)
                    merged.extend(part)
                out.append(merged)
    return out


def fit_cap(cells, own):
    """Over the metric's 300 curves: revert switched blocks to chain 0 one at a time, each time the block whose
    reversion removes the most curves (a curve counts once if it keeps a vertex in a block its chain owns), until the
    well fits. Returns (remaining switches, number reverted)."""
    blocks = []   # per chain, per curve: the set of block starts of its vertices
    for cell in cells:
        blocks.append([{int(p[1] // W) * W for p in cv if p is not None}
                       for cv in (json.loads(cell) if isinstance(cell, str) else [])])
    own = dict(own)

    def count(o):
        n = 0
        for c, curves in enumerate(blocks):
            for bs in curves:
                if any(o.get(b, 0) == c for b in bs):
                    n += 1
        return n

    n, rev = count(own), 0
    while n > CAP and own:
        best = min(own, key=lambda b: count({k: v for k, v in own.items() if k != b}))
        del own[best]
        rev += 1
        n = count(own)
    return own, rev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--chains", nargs="+", required=True)
    ap.add_argument("--choice", required=True)
    ap.add_argument("--split", default="b12", choices=["b12", "test"])
    ap.add_argument("--default", type=int, default=0, help="chain of the blocks missing from the choice (test: 0)")
    a = ap.parse_args()
    kind = "eval" if a.split == "b12" else "subs"
    subs = [pd.read_csv(f"{DATA}/{kind}/{n}/submission.csv.zip", dtype={"id": str}).set_index("id")["curves"]
            for n in a.chains]
    ch = pd.read_parquet(a.choice)
    owners = {w: dict(zip(g.ya.astype(int), g.chain.astype(int))) for w, g in ch.groupby("id")}
    rows, fallback, switched, reverted, packed = [], 0, 0, 0, 0
    for wid in subs[0].index:
        own = {ya: c for ya, c in owners.get(wid, {}).items() if c != a.default}
        if not own and a.default == 0:
            rows.append((wid, subs[0][wid]))
            continue
        cells = [s.get(wid) for s in subs]
        curves = assemble(cells, own, a.default)
        if len(curves) > CAP and SP.PACK:   # slot packing instead of reverting blocks (same window scores)
            packed += 1
            curves = SP.fit_json(curves, CAP)
        if len(curves) > CAP and a.default == 0:
            own, n_rev = fit_cap(cells, own)
            reverted += n_rev
            curves = assemble(cells, own, 0) if own else None
        if curves is None or len(curves) > CAP:
            fallback += 1
            rows.append((wid, subs[0][wid]))
            continue
        switched += 1
        rows.append((wid, json.dumps(curves, separators=(",", ":"))))
    os.makedirs(f"{DATA}/{kind}/{a.out}", exist_ok=True)
    pd.DataFrame(rows, columns=["id", "curves"]).to_csv(
        f"{DATA}/{kind}/{a.out}/submission.csv.zip", index=False,
        compression={"method": "zip", "archive_name": "submission.csv"})
    print(f"{kind}/{a.out}: {len(rows)} wells, {switched} with switched blocks, {reverted} switched blocks reverted "
          f"to chain 0 to stay within {CAP} curves, {fallback} wells fell back to chain 0 entirely; {packed} wells "
          f"over {CAP} curves slot-packed")
    if a.split == "b12":
        sys.path.insert(0, DATA)
        import metric as M
        sol = pd.read_csv(f"{DATA}/train_curves_b12.csv", dtype={"id": str})
        mode = pd.read_csv(f"{DATA}/kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")["mode"]
        mix = pd.Series({"RGB": .569, "1": .192, "P": .184, "RGBA": .051})
        for name, sub in (("chain 0", subs[0].reset_index()), (a.out, pd.DataFrame(rows, columns=["id", "curves"]))):
            per = pd.Series(M.score_per_well(sol, sub, "id")).dropna()
            g = per.groupby(mode.reindex(per.index).values).mean()
            tm = (g * mix.reindex(g.index)).sum() / mix.reindex(g.index).sum()
            print(f"  {name}: official b12 {per.mean():.6f}  test-mix {tm:.6f}  "
                  + "  ".join(f"{k} {v:.4f}" for k, v in g.items()))
            per.rename("score").rename_axis("id").reset_index().to_csv(
                f"{DATA}/eval/{a.out}/per_well.csv" if name == a.out else os.devnull, index=False)


if __name__ == "__main__":
    main()
