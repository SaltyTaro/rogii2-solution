"""Copy a pool's selector inputs with extra per-piece feature columns merged into its pieces file (run on the VM).

  python experiments/addfeat.py SRC NEW --split b12 --feat eval/SRC/cnn_oof.parquet
  python experiments/addfeat.py SRC NEW --split test --feat subs/SRC/cnn_test.parquet

Symlinks submission.csv.zip, qlab_*, pairs_*, n_a.csv from eval/SRC (subs/SRC for test) into eval/NEW (subs/NEW) and
writes pieces_<split>.parquet = SRC's pieces + the feature columns (left join on id, curve, ya). Then selector.py
cv / apply run on NEW unchanged and pick the new columns up as features.
"""
import argparse
import os

import pandas as pd

DATA = os.environ.get("ROGII_DATA", "/data/rogii")

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("new")
ap.add_argument("--split", required=True)
ap.add_argument("--feat", nargs="+", required=True)
a = ap.parse_args()
kind = "subs" if a.split == "test" else "eval"
src, new = f"{DATA}/{kind}/{a.src}", f"{DATA}/{kind}/{a.new}"
os.makedirs(new, exist_ok=True)
for f in ("submission.csv.zip", f"qlab_{a.split}.parquet", f"pairs_{a.split}.parquet", "n_a.csv"):
    if os.path.exists(f"{src}/{f}") and not os.path.exists(f"{new}/{f}"):
        os.symlink(f"{src}/{f}", f"{new}/{f}")
p = pd.read_parquet(f"{src}/pieces_{a.split}.parquet")
n = len(p)
for f in a.feat:
    x = pd.read_parquet(f if f.startswith("/") else f"{DATA}/{f}")
    p = p.drop(columns=[c for c in x.columns if c in p.columns and c not in ("id", "curve", "ya")])
    p = p.merge(x, on=["id", "curve", "ya"], how="left")
assert len(p) == n, "feature file has duplicate keys"
miss = {c: float(p[c].isna().mean()) for c in p.columns[-len(x.columns) + 3:]}
p.to_parquet(f"{new}/pieces_{a.split}.parquet")
print(f"{new}/pieces_{a.split}.parquet: {n} pieces, new columns missing share {miss}")
