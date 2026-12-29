"""Does the round-11 count scorer (score.py) reproduce the official metric? VM.

  python experiments/stage_r11/check.py PACK/full/t14n BASE GATED [--also NAME:FILE ...]
      BASE: eval name of the file the intervals were extracted from; GATED: eval/<GATED> = that file with the
      control's intervals applied (p_ctl > 0.55). Compares, per well and in total, the official score change
      GATED - BASE with the scorer's estimate for the same decisions.
  --apply TAKE.parquet NAME EXTRACT: apply a hand-off's decisions (iv, take) officially: eval/NAME from BASE and
      the re-traced file eval/EXTRACT, scored against BASE (all wells and the lock-box).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import retrace_edit as RE  # noqa: E402
import score as S  # noqa: E402

D, M = RE.D, RE.M


def official(sol, name):
    sub = pd.read_csv(f"{D}/eval/{name}/submission.csv.zip", dtype={"id": str})
    return pd.Series(M.score_per_well(sol, sub, "id", n_jobs=32))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("base")
    p.add_argument("gated")
    p.add_argument("--apply", nargs=3, metavar=("TAKE", "NAME", "EXTRACT"))
    a = p.parse_args()
    T = S.load(a.data)
    t, w = T["t"], T["wells"]
    sol = pd.read_csv(f"{D}/train_curves_b12.csv", dtype={"id": str})
    sol["Usage"] = "Public"
    ob = official(sol, a.base).reindex(w.id).fillna(0.0).values
    lock = set(open(f"{D}/rounds/lockbox-v4-pool8.txt").read().split())
    lk = w.id.isin(lock).values

    def cmp(name, take, off_new):
        est = S.per_well(T, take)
        do = off_new - ob
        r, ro = S.summary(T, est), S.summary(T, do)
        print(f"{name}: official b12 {ro['b12']:+.6f} test-mix {ro['test_mix']:+.6f} | scorer {r['b12']:+.6f} "
              f"{r['test_mix']:+.6f} | per well: corr {np.corrcoef(est, do)[0, 1]:.4f}, mean |diff| "
              f"{np.abs(est - do).mean():.6f}, max |diff| {np.abs(est - do).max():.4f}, wells with |diff| > 0.005: "
              f"{int((np.abs(est - do) > 0.005).sum())}; lock-box official {do[lk].mean():+.6f} scorer "
              f"{est[lk].mean():+.6f}", flush=True)

    cmp(f"control ({a.gated})", (t.p_ctl > S.CUT).values, official(sol, a.gated).reindex(w.id).fillna(0.0).values)
    if a.apply:
        take_f, name, ext = a.apply
        d = pd.read_parquet(take_f).set_index("iv").reindex(t.iv.values)
        take = d["take"].fillna(False).values.astype(bool)
        so = pd.read_csv(f"{D}/eval/{a.base}/submission.csv.zip", dtype={"id": str})
        sr = pd.read_csv(f"{D}/eval/{ext}/submission.csv.zip", dtype={"id": str})
        RE.save(RE.apply(so, sr, t, pd.Series(take, t.index)), f"{D}/eval/{name}/submission.csv.zip")
        cmp(f"hand-off ({name})", take, official(sol, name).reindex(w.id).fillna(0.0).values)


if __name__ == "__main__":
    main()
