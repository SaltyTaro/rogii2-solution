"""Compare eval runs well by well, by scan mode and weighted to the test's mode mix (run on the VM).

  python experiments/compare_modes.py BASE NEW [NEW ...] [--batch b12]

Reads $ROGII_DATA/eval/<name>/per_well.csv (eval_b12.py) or scores eval/<name>/submission.csv.zip with the metric.
"""
import argparse
import os
import sys

import pandas as pd

DATA = os.environ.get("ROGII_DATA", "/data/rogii")
MIX = pd.Series({"RGB": .569, "1": .192, "P": .184, "RGBA": .051})


def per_well(name, batch):
    f = f"{DATA}/eval/{name}/per_well.csv"
    if os.path.exists(f):
        return pd.read_csv(f, dtype={"id": str}).set_index("id").score.dropna()
    sys.path.insert(0, DATA)
    import metric as M
    sol = pd.read_csv(f"{DATA}/train_curves_{batch}.csv", dtype={"id": str})
    sol["Usage"] = "Public"
    sub = pd.read_csv(f"{DATA}/eval/{name}/submission.csv.zip", dtype={"id": str})
    return pd.Series(M.score_per_well(sol, sub, "id")).dropna()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--batch", default="b12")
    a = ap.parse_args()
    a.names = [n for n in a.names if os.path.exists(f"{DATA}/eval/{n}/submission.csv.zip") or os.path.exists(f"{DATA}/eval/{n}/per_well.csv") or print(f"({n}: from an earlier cycle, not part of this run)")]
    if not a.names:
        return
    mode = pd.read_csv(f"{DATA}/kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")["mode"]
    rows = {}
    for n in a.names:
        s = per_well(n, a.batch)
        g = s.groupby(mode.reindex(s.index).values).mean()
        mix = MIX.reindex(g.index) / MIX.reindex(g.index).sum()
        rows[n] = dict(wells=len(s), mean=s.mean(), test_mix=(g * mix).sum(), **g.to_dict())
    t = pd.DataFrame(rows).T
    print(t.round(4).to_string())
    base = a.names[0]
    for n in a.names[1:]:
        print(f"{n} - {base}: " + ", ".join(f"{c} {t.loc[n, c] - t.loc[base, c]:+.4f}" for c in t.columns if c != "wells"))


if __name__ == "__main__":
    main()
