"""Official metric of b12 submissions on a subset of wells (e.g. the lock-box). VM.

  python experiments/score_wells.py WELLS NAME [NAME ...]     WELLS: a file of ids, or a csv with an id column
Prints, per eval/<NAME>, the mean over those wells, the test-mix (RGB .569, 1-bit .192, P .184, RGBA .051) and the
per-mode means, then the difference of each NAME to the first.
"""
import os
import sys

import pandas as pd

DATA = os.environ.get("ROGII_DATA", "/data/rogii")
sys.path.insert(0, DATA)
import metric as M  # noqa: E402

MIX = pd.Series({"RGB": .569, "1": .192, "P": .184, "RGBA": .051})


def main():
    wf, names = sys.argv[1], [n for n in sys.argv[2:] if os.path.exists(f"{DATA}/eval/{n}/submission.csv.zip") or os.path.exists(f"{DATA}/eval/{n}/per_well.csv") or print(f"({n}: from an earlier cycle, not part of this run)")]
    ids = (set(pd.read_csv(wf, dtype={"id": str}).id) if wf.endswith(".csv") else set(open(wf).read().split()))
    sol = pd.read_csv(f"{DATA}/train_curves_b12.csv", dtype={"id": str})
    sol = sol[sol.id.isin(ids)]
    mode = pd.read_csv(f"{DATA}/kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")["mode"]
    res = {}
    for n in names:
        s = pd.read_csv(f"{DATA}/eval/{n}/submission.csv.zip", dtype={"id": str})
        per = pd.Series(M.score_per_well(sol, s[s.id.isin(ids)], "id")).dropna()
        g = per.groupby(mode.reindex(per.index).values).mean()
        tm = (g * MIX.reindex(g.index)).sum() / MIX.reindex(g.index).sum()
        res[n] = per
        line = f"{n}: {len(per)} wells  b12 {per.mean():.6f}  test-mix {tm:.6f}  " + "  ".join(
            f"{k} {v:.4f}" for k, v in g.items())
        if n != names[0]:
            d = per - res[names[0]].reindex(per.index)
            b0 = res[names[0]]
            g0 = b0.groupby(mode.reindex(b0.index).values).mean()
            tm0 = (g0 * MIX.reindex(g0.index)).sum() / MIX.reindex(g0.index).sum()
            line += f"\n  vs {names[0]}: {per.mean() - b0.mean():+.6f} / {tm - tm0:+.6f}  better {(d > 1e-9).sum()} worse {(d < -1e-9).sum()}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
