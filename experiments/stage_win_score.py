"""Rounds 6-7 scorer: a per-window chain choice -> b12 / test-mix gain over the control (chain 0 everywhere, or the
choice given with --base: round 7's control is round 6's policy).

Exact: data/windows.parquet holds the metric's own window score of every chain in every scoring window (true_<c>),
and a well's score is the mean of its scoring windows, b12 = mean over wells, test-mix = scan-mode means weighted
RGB .569, 1-bit .192, P .184, RGBA .051 (the test's mix). Checked: the chains' well means reproduce the
official metric to 1e-6, and verifies hand-offs by assembling real submissions.
  python score.py CHOICE.parquet [--data DIR]     CHOICE: columns id, ya, chain (int); missing windows -> chain 0
  python score.py --control                       control and per-chain numbers
  python score.py --oracle                        label oracle (best chain per window), for reference only
  --base BASE.parquet                             the control is this choice (same format) instead of chain 0
"""
import argparse
import hashlib
import os

import numpy as np
import pandas as pd

MIX = {"RGB": .569, "1": .192, "P": .184, "RGBA": .051}


def load(d):
    w = pd.read_parquet(os.path.join(d, "windows.parquet"))
    wells = pd.read_csv(os.path.join(d, "wells.csv"), dtype={"id": str}).set_index("id")
    K = len([c for c in w.columns if c.startswith("true_")])
    return w, wells, K


def summarize(per, wells):
    g = per.groupby(wells["mode"].reindex(per.index).values).mean()
    mix = sum(MIX[m] * g[m] for m in g.index if m in MIX) / sum(MIX[m] for m in g.index if m in MIX)
    return per.mean(), mix, g


def per_well(w, chosen):
    return pd.Series(chosen, index=w.index).groupby(w["id"].values).mean()


def report(name, per, base, wells):
    b, m, g = summarize(per, wells)
    b0, m0, g0 = summarize(base, wells)
    d = per - base
    half = per.index.map(lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2)
    halves = [(summarize(per[half == h], wells)[0] - summarize(base[half == h], wells)[0],
               summarize(per[half == h], wells)[1] - summarize(base[half == h], wells)[1]) for h in (0, 1)]
    top5 = d.sort_values().index[-5:]
    keep = ~per.index.isin(top5)
    drop5 = (summarize(per[keep], wells)[0] - summarize(base[keep], wells)[0],
             summarize(per[keep], wells)[1] - summarize(base[keep], wells)[1])
    print(f"{name}: b12 {b:.6f} ({b - b0:+.6f})  test-mix {m:.6f} ({m - m0:+.6f})  wells better {(d > 1e-9).sum()} "
          f"worse {(d < -1e-9).sum()}")
    print("  modes: " + "  ".join(f"{k} {g[k] - g0[k]:+.5f}" for k in sorted(g.index)))
    print(f"  halves: {halves[0][0]:+.6f} / {halves[0][1]:+.6f} and {halves[1][0]:+.6f} / {halves[1][1]:+.6f}")
    print(f"  top-5 gaining wells removed: {drop5[0]:+.6f} / {drop5[1]:+.6f}")
    if "n_gt_bucket" in wells:
        bk = wells["n_gt_bucket"].reindex(per.index)
        print("  curves per well: " + "  ".join(f"{k} {(per[bk == k] - base[bk == k]).mean():+.5f}"
                                                for k in ["1", "2", "3-4", "5-8", "9-16", "17+"] if (bk == k).any()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("choice", nargs="?")
    ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--base", help="control choice (id, ya, chain) instead of chain 0 everywhere")
    a = ap.parse_args()
    w, wells, K = load(a.data)
    T = w[[f"true_{c}" for c in range(K)]].to_numpy()

    def chosen(path):
        ch = pd.read_parquet(path)[["id", "ya", "chain"]]
        m = w[["id", "ya"]].merge(ch, on=["id", "ya"], how="left")
        c = m["chain"].fillna(0).astype(int).to_numpy()
        assert ((c >= 0) & (c < K)).all(), "chain index out of range"
        return c

    base = per_well(w, T[:, 0])
    if a.base:
        cb = chosen(a.base)
        base = per_well(w, T[np.arange(len(w)), cb])
        b, m, _ = summarize(base, wells)
        print(f"control = {os.path.basename(a.base)}: b12 {b:.6f}  test-mix {m:.6f}  windows not on chain 0 "
              f"{(cb != 0).mean():.3f}")
    if a.control or not (a.choice or a.oracle):
        for c in range(K):
            b, m, _ = summarize(per_well(w, T[:, c]), wells)
            print(f"chain {c}: b12 {b:.6f}  test-mix {m:.6f}" + ("  (control)" if c == 0 and not a.base else ""))
        print(f"{len(wells)} wells, {len(w)} scoring windows")
    if a.oracle:
        report("label oracle", per_well(w, T.max(1)), base, wells)
    if a.choice:
        c = chosen(a.choice)
        report(os.path.basename(a.choice), per_well(w, T[np.arange(len(w)), c]), base, wells)
        print(f"  windows not on chain 0: {(c != 0).mean():.3f}")


if __name__ == "__main__":
    main()
