"""Assemble a submission from round-8 curve-level edits (xchain_extract.py pieces): drop base stretches, add chain stretches.

  python experiments/xchain_assemble.py OUT --base NAME --chains NAME0 ... --edits EDITS.parquet [--actions A.parquet]
         [--merge] [--split test]
--merge: a replacement's new stretch is inserted into the very curve whose stretch it replaces (null gaps): pieces
joined by null gaps count as one curve and each window sees only its own stretch, so window scores are unchanged but
no new curve slot is used; only pure additions take slots.

EDITS: id, ya, src, c. src == len(chains) DROPS base curve c in window ya: its vertices in rows [ya, ya + 1600] are cut
out (null gaps; boundary crossings get vertices at B - 1 / B + 1 first, as winassemble.py, so the neighbouring
windows keep their stretch). src < len(chains) ADDS chain src's curve c in window ya as a NEW curve: its vertices in
rows [ya + 1, ya + 1599] (both boundary rows left out: a stroke on a shared boundary row would count in the
neighbouring window too). If a well would exceed the metric's 300 curves, adds are reverted: with --actions (round 8's
port) the lowest-priority action first, and its paired withdrawn base stretch (base_c) is restored with it (reverting
only the add of a replacement turned a +0.0036 policy into a loss); without it, the shortest add first.
b12: writes eval/OUT, prints the official metric (mean, test-mix, modes) for the base and OUT, writes per_well.csv;
test: writes subs/OUT (then run experiments/check_sub.py on it).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from winassemble import densify, split_runs  # noqa: E402
import slotpack as SP  # noqa: E402  (ROGII_PACK=0: the old cap by reverting adds)

DATA = os.environ.get("ROGII_DATA", "/data/rogii")
CAP = 300
W = 1600


def merged(parts):
    out = []
    for k, part in enumerate(parts):
        if k:
            out.append(None)
        out.extend(part)
    return out


def drop_blocks(curve, blocks):
    """Cut the rows [ya, ya + W] of every ya in blocks out of the curve (list of [x, y] / None). -> curve or None."""
    curve = densify(curve)
    keep = [p is not None and not any(ya <= p[1] <= ya + W for ya in blocks) for p in curve]
    parts = split_runs(curve, keep)
    return merged(parts) if parts else None


def stretch(curve, ya):
    """The curve's vertices in rows [ya + 1, ya + W - 1] as a new curve (null gaps between runs), or None."""
    curve = densify(curve)
    keep = [p is not None and ya + 1 <= p[1] <= ya + W - 1 for p in curve]
    parts = split_runs(curve, keep)
    return merged(parts) if parts else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--base", required=True)
    ap.add_argument("--chains", nargs="+", required=True)
    ap.add_argument("--edits", required=True)
    ap.add_argument("--split", default="b12", choices=["b12", "test"])
    ap.add_argument("--actions", help="actions.parquet (id, ya, src, c, base_c, priority): paired cap rollback")
    ap.add_argument("--merge", action="store_true",
                    help="put each paired replacement's new stretch into the base curve it replaces (no new slot)")
    a = ap.parse_args()
    kind = "eval" if a.split == "b12" else "subs"
    rd = lambda n: pd.read_csv(f"{DATA}/{kind}/{n}/submission.csv.zip", dtype={"id": str}).set_index("id")["curves"]
    base, subs = rd(a.base), [rd(n) for n in a.chains]
    K = len(subs)
    full = pd.read_parquet(a.edits)
    ed = full[["id", "ya", "src", "c"]]
    act = None
    if a.actions:   # paired rollback: an add's base_c (>= 0) is the base curve it replaces in that window
        act = pd.read_parquet(a.actions)[["id", "ya", "src", "c", "base_c", "priority"]]
    elif {"base_c", "priority"} <= set(full.columns):   # round 8's eight-column edits carry the pairing themselves
        act = full.loc[full.src < K, ["id", "ya", "src", "c", "base_c", "priority"]]
    if act is not None:
        act = {w: g for w, g in act.groupby("id")}
    by = {w: g for w, g in ed.groupby("id")}
    rows, n_add, n_drop, reverted, over, n_packed = [], 0, 0, 0, 0, 0
    merged_total = [0]
    for wid, cell in base.items():
        g = by.get(wid)
        if g is None:
            rows.append((wid, cell))
            continue
        curves = json.loads(cell) if isinstance(cell, str) else []
        drops = {(int(r.ya), int(r.c)) for r in g[g.src == K].itertuples(index=False)}
        cache = {}

        def chain_curve(k, c):
            if k not in cache:
                cell_k = subs[k].get(wid)
                cache[k] = json.loads(cell_k) if isinstance(cell_k, str) else []
            return cache[k][c] if c < len(cache[k]) else None

        adds = {}   # (ya, src, c) -> (stretch, base_c, priority)
        ga = act.get(wid) if act is not None else None
        meta = ({(int(r.ya), int(r.src), int(r.c)): (int(r.base_c), float(r.priority))
                 for r in ga.itertuples(index=False)} if ga is not None else {})
        for r in g[g.src < K].itertuples(index=False):
            key = (int(r.ya), int(r.src), int(r.c))
            cv = chain_curve(key[1], key[2])
            st = stretch(cv, key[0]) if cv else None
            if st:
                bc, pr = meta.get(key, (-1, float(sum(p is not None for p in st))))   # default: shortest first
                adds[key] = (st, bc, pr)

        def paired(key, bc):
            return bc >= 0 and (key[0], bc) in drops

        def build():
            """-> (base curves with dropped stretches cut out, curves added on their own). With --merge a paired
            replacement's new stretch goes INTO the curve it replaces (null gaps): same window scores, no new slot."""
            into = {}
            if a.merge:
                for key, (st, bc, _) in adds.items():
                    if paired(key, bc):
                        into.setdefault(bc, []).append(st)
            out = []
            for c, cv in enumerate(curves):
                blocks = [ya for ya, cc in drops if cc == c]
                if blocks:
                    cv = drop_blocks(cv, blocks)
                for st in into.get(c, []):
                    cv = (cv + [None] + st) if cv else list(st)
                if cv:
                    out.append(cv)
            own = [v[0] for key, v in adds.items() if not (a.merge and paired(key, v[1]))]
            return out, own

        new, own = build()
        final = None
        if SP.PACK and len(new) + len(own) > CAP:   # slot packing instead of reverting adds (same window scores)
            fit = SP.fit_json(new + own, CAP)
            if len(fit) <= CAP:
                final, n_packed = fit, n_packed + 1
        while final is None and len(new) + len(own) > CAP and adds:
            # revert the lowest-priority action that takes a slot (with --merge, paired replacements take none);
            # with pairing information its withdrawn base stretch comes back too
            cand = [k for k, v in adds.items() if not (a.merge and paired(k, v[1]))] or list(adds)
            key = min(cand, key=lambda k: adds[k][2])
            bc = adds.pop(key)[1]
            if act is not None and bc >= 0 and (key[0], bc) in drops:
                drops.discard((key[0], bc))
            new, own = build()
            reverted += 1
        if final is None and len(new) + len(own) > CAP:
            over += 1
        n_add += len(adds)
        n_drop += len(drops)
        n_merged = len(adds) - len(own)
        merged_total[0] += n_merged
        rows.append((wid, json.dumps(final if final is not None else new + own, separators=(",", ":"))))
    os.makedirs(f"{DATA}/{kind}/{a.out}", exist_ok=True)
    sub = pd.DataFrame(rows, columns=["id", "curves"])
    sub.to_csv(f"{DATA}/{kind}/{a.out}/submission.csv.zip", index=False,
               compression={"method": "zip", "archive_name": "submission.csv"})
    print(f"{kind}/{a.out}: {len(rows)} wells, {len(by)} edited; {n_drop} dropped stretches, {n_add} added curves, "
          f"{reverted} adds reverted for the {CAP}-curve cap, {over} wells still over it; "
          f"{merged_total[0]} replacements merged into the curve they replace; {n_packed} wells over {CAP} curves "
          f"slot-packed")
    if a.split == "b12":
        sys.path.insert(0, DATA)
        import metric as M
        sol = pd.read_csv(f"{DATA}/train_curves_b12.csv", dtype={"id": str})
        mode = pd.read_csv(f"{DATA}/kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")["mode"]
        mix = pd.Series({"RGB": .569, "1": .192, "P": .184, "RGBA": .051})
        for name, s in (("base", base.reset_index()), (a.out, sub)):
            per = pd.Series(M.score_per_well(sol, s, "id")).dropna()
            g = per.groupby(mode.reindex(per.index).values).mean()
            tm = (g * mix.reindex(g.index)).sum() / mix.reindex(g.index).sum()
            print(f"  {name}: official b12 {per.mean():.6f}  test-mix {tm:.6f}  "
                  + "  ".join(f"{k} {v:.4f}" for k, v in g.items()))
            if name == a.out:
                per.rename("score").rename_axis("id").reset_index().to_csv(f"{DATA}/eval/{a.out}/per_well.csv",
                                                                         index=False)


if __name__ == "__main__":
    main()
