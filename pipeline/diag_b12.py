"""Where does a b12 eval lose score? Per-window pairs / missed / spurious, bucketed by curves per well.

  python pipeline/diag_b12.py NAME [NAME ...]      # eval names under $ROGII_DATA/eval/

For each eval: the metric's per-well details (window means of score, pairs, missed, spurious), then two
what-ifs per well, computed from those means: no spurious curves, and no missed curves (pairs keep their F).
mean F of a pair = score * (pairs + 0.5 missed + 0.5 spurious) / pairs.
"""
import json
import os
import sys

import pandas as pd

DATA = os.environ.get("ROGII_DATA", "/data/rogii")
sys.path.insert(0, DATA)
import metric  # noqa: E402


def diag(name, sol):
    sub = pd.read_csv(f"{DATA}/eval/{name}/submission.csv.zip", dtype={"id": str})
    det = metric.score_per_well(sol, sub, "id", details=True)
    rows = []
    for wid, d in det.items():
        if d is None:
            continue
        s, p, m, sp = d
        f = s * (p + 0.5 * m + 0.5 * sp) / p if p > 0 else 0.0
        rows.append(dict(id=wid, score=s, pairs=p, missed=m, spurious=sp, pair_f=f,
                         no_spur=f * p / (p + 0.5 * m) if p + m > 0 else 0.0,
                         no_miss=f * p / (p + 0.5 * sp) if p + sp > 0 else 0.0))
    d = pd.DataFrame(rows)
    n_gt = sol.set_index("id").curves.map(lambda c: len(json.loads(c)))
    d["n_gt"] = d.id.map(n_gt)
    d["bucket"] = pd.cut(d.n_gt, [0, 1, 2, 4, 8, 16, 1000], labels=["1", "2", "3-4", "5-8", "9-16", "17+"])
    cols = ["score", "pairs", "missed", "spurious", "pair_f", "no_spur", "no_miss"]
    print(f"\n== {name}: {len(d)} wells")
    print(d[cols].mean().round(3).to_string())
    t = d.groupby("bucket", observed=True)[cols].mean().round(3)
    t.insert(0, "wells", d.groupby("bucket", observed=True).size())
    print(t.to_string())
    d.to_csv(f"{DATA}/eval/{name}/diag.csv", index=False)


def main():
    sol = pd.read_csv(f"{DATA}/train_curves_b12.csv", dtype={"id": str})
    sol["Usage"] = "Public"
    for name in [n for n in sys.argv[1:] if os.path.exists(f"{DATA}/eval/{n}/submission.csv.zip") or os.path.exists(f"{DATA}/eval/{n}/per_well.csv") or print(f"({n}: from an earlier cycle, not part of this run)")]:
        diag(name, sol)


if __name__ == "__main__":
    main()
