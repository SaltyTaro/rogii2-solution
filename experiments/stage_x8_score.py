"""Round 8 scorer: curve-level edits (add chain pieces, drop base pieces) -> b12 / test-mix gain over the base.

Exact: data/windows.pkl holds, per scoring window, the metric's pair score F of every piece alone against every
annotated curve, so any set of pieces scores as the metric does: Hungarian on F, pairs need F >= 0.5,
S = sum F / (pairs + 0.5 missed + 0.5 spurious) over the PRESENT pieces chosen (a piece the metric would ignore in
that window, under 50 px inside the zone, never counts). Window scores are averaged per well, wells averaged (b12),
and scan-mode means weighted RGB .569, 1-bit .192, P .184, RGBA .051 (test-mix). The base = the pieces of source K
(see data/sources.csv); its score reproduces the base submission's official per-well scores to ~2e-5.
  python score.py EDITS.parquet [--data DIR]    EDITS: columns id, ya, src, c (a piece key in pieces.parquet); a row
                                                 with src < K ADDS that chain piece, a row with src == K DROPS that base
                                                 piece. Pieces outside scoring windows are ignored.
  python score.py --control                      the base and each chain's own score (all its pieces in every window)
  python score.py --oracle [--max 3]             greedy label oracle per window (adds and drops), reference only
"""
import argparse
import hashlib
import os
import pickle

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

MIX = {"RGB": .569, "1": .192, "P": .184, "RGBA": .051}


def wscore(F, ng):
    """The metric's window score of the rows of F (all present)."""
    if not len(F):
        return 0.0
    r, c = linear_sum_assignment(-F)
    ok = F[r, c] >= 0.5
    pairs = int(ok.sum())
    return float(F[r, c][ok].sum() / (pairs + 0.5 * (ng - pairs) + 0.5 * (len(F) - pairs)))


def load(d):
    pieces = pd.read_parquet(os.path.join(d, "pieces.parquet"), columns=["id", "ya", "src", "c", "present", "w_idx"])
    with open(os.path.join(d, "windows.pkl"), "rb") as f:
        wins = pickle.load(f)
    wells = pd.read_csv(os.path.join(d, "wells.csv"), dtype={"id": str}).set_index("id")
    K = int(pd.read_csv(os.path.join(d, "sources.csv")).src.max())
    return pieces, wins, wells, K


def summarize(per, wells):
    g = per.groupby(wells["mode"].reindex(per.index).values).mean()
    wsum = sum(MIX[m] for m in g.index if m in MIX)
    mix = sum(MIX[m] * g[m] for m in g.index if m in MIX) / wsum if wsum else float("nan")
    return per.mean(), mix, g


def report(name, per, base, wells):
    b, m, g = summarize(per, wells)
    b0, m0, g0 = summarize(base, wells)
    d = per - base
    half = per.index.map(lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2)
    hv = [(summarize(per[half == h], wells)[0] - summarize(base[half == h], wells)[0],
           summarize(per[half == h], wells)[1] - summarize(base[half == h], wells)[1]) for h in (0, 1)]
    keep = ~per.index.isin(d.sort_values().index[-5:])
    d5 = (summarize(per[keep], wells)[0] - summarize(base[keep], wells)[0],
          summarize(per[keep], wells)[1] - summarize(base[keep], wells)[1])
    print(f"{name}: b12 {b:.6f} ({b - b0:+.6f})  test-mix {m:.6f} ({m - m0:+.6f})  wells better {(d > 1e-9).sum()} "
          f"worse {(d < -1e-9).sum()}")
    print("  modes: " + "  ".join(f"{k} {g[k] - g0[k]:+.5f}" for k in sorted(g.index)))
    print(f"  halves: {hv[0][0]:+.6f} / {hv[0][1]:+.6f} and {hv[1][0]:+.6f} / {hv[1][1]:+.6f}")
    print(f"  top-5 gaining wells removed: {d5[0]:+.6f} / {d5[1]:+.6f}")
    if "n_gt_bucket" in wells:
        bk = wells["n_gt_bucket"].reindex(per.index)
        print("  curves per well: " + "  ".join(f"{k} {(per[bk == k] - base[bk == k]).mean():+.5f}"
                                                for k in ["1", "2", "3-4", "5-8", "9-16", "17+"] if (bk == k).any()))


def per_well(scores, keys):
    return pd.Series(scores, index=pd.Index([k[0] for k in keys])).groupby(level=0).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("edits", nargs="?")
    ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--max", type=int, default=3)
    ap.add_argument("--write-oracle", help="also write the oracle's edits (id, ya, src, c) to this parquet")
    a = ap.parse_args()
    pieces, wins, wells, K = load(a.data)
    keys = list(wins)
    src = pieces.src.to_numpy()

    def base_mask(v):
        return (src[v["rows"]] == K) & v["present"]

    base = per_well([wscore(v["F"][base_mask(v)], v["ng"]) for v in wins.values()], keys)
    if a.control or not (a.edits or a.oracle):
        b, m, _ = summarize(base, wells)
        print(f"base (source {K}): b12 {b:.6f}  test-mix {m:.6f}  ({len(base)} wells, {len(keys)} scoring windows)")
        for k in range(K):
            s = per_well([wscore(v["F"][(src[v["rows"]] == k) & v["present"]], v["ng"]) for v in wins.values()], keys)
            b, m, _ = summarize(s, wells)
            print(f"chain {k} (all its pieces): b12 {b:.6f}  test-mix {m:.6f}")
    if a.oracle:
        out, flips = [], []
        for v in wins.values():
            sel = base_mask(v).copy()
            s = wscore(v["F"][sel], v["ng"])
            for _ in range(a.max):
                best, arg = s + 1e-9, None
                for j in np.flatnonzero(v["present"]):
                    if src[v["rows"][j]] == K and not sel[j]:
                        continue   # a dropped base piece is not re-added
                    t = sel.copy()
                    t[j] = ~t[j]
                    val = wscore(v["F"][t], v["ng"])
                    if val > best:
                        best, arg = val, j
                if arg is None:
                    break
                sel[arg] = ~sel[arg]
                flips.append(v["rows"][arg])
                s = best
            out.append(s)
        report("greedy label oracle", per_well(out, keys), base, wells)
        if a.write_oracle:
            pieces.iloc[np.asarray(flips, np.int64)][["id", "ya", "src", "c"]].to_parquet(a.write_oracle, index=False)
    if a.edits:
        ed = pd.read_parquet(a.edits)[["id", "ya", "src", "c"]]
        ix = pieces.reset_index().merge(ed, on=["id", "ya", "src", "c"], how="inner")["index"].to_numpy()
        flip = np.zeros(len(pieces), bool)
        flip[ix] = True
        miss = len(ed) - len(ix)
        out, nchg = [], 0
        for v in wins.values():
            sel = base_mask(v) ^ (flip[v["rows"]] & v["present"])
            nchg += bool((flip[v["rows"]] & v["present"]).any())
            out.append(wscore(v["F"][sel], v["ng"]))
        report(os.path.basename(a.edits), per_well(out, keys), base, wells)
        print(f"  edits: {len(ed)} rows ({miss} not found), adds {int((ed.src < K).sum())}, drops "
              f"{int((ed.src == K).sum())}; scoring windows changed {nchg / len(keys):.3f}")


if __name__ == "__main__":
    main()
