"""Subset a round-8 extract (xchain_extract.py) to some wells, and write the sources' curve archives for them. VM.

  python experiments/xchain_subset.py IN OUT (--exclude FILE | --wells FILE) [--archives] [--split b12|test]

Keeps pieces.parquet rows of the chosen wells in order, remaps windows.pkl's row numbers and w_idx, filters wells.csv,
copies sources.csv; --archives also writes src<k>.csv.zip (id, curves) for every source (eval|subs/<name>; the base is
the last source) restricted to those wells, so the search can rebuild every piece's geometry.
"""
import argparse
import os
import pickle
import shutil

import numpy as np
import pandas as pd

DATA = os.environ.get("ROGII_DATA", "/data/rogii")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--exclude")
    ap.add_argument("--wells")
    ap.add_argument("--archives", action="store_true")
    ap.add_argument("--split", default="b12", choices=["b12", "test"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pc = pd.read_parquet(f"{a.inp}/pieces.parquet")
    ids = pc.id.unique()
    if a.wells:
        keep = set(open(a.wells).read().split())
    else:
        drop = set(open(a.exclude).read().split())
        keep = {i for i in ids if i not in drop}
    m = pc.id.isin(keep).to_numpy()
    new_row = np.full(len(pc), -1, np.int64)
    new_row[m] = np.arange(m.sum())
    sub = pc[m].reset_index(drop=True)
    if os.path.exists(f"{a.inp}/windows.pkl"):
        with open(f"{a.inp}/windows.pkl", "rb") as f:
            wins = pickle.load(f)
        out = {}
        for key, v in wins.items():
            if key[0] in keep:
                v = dict(v)
                v["rows"] = new_row[v["rows"]]
                assert (v["rows"] >= 0).all()
                v["w_idx"] = len(out)
                out[key] = v
        w_idx = np.full(len(sub), -1, np.int64)
        for v in out.values():
            w_idx[v["rows"]] = v["w_idx"]
        sub["w_idx"] = w_idx
        with open(f"{a.out}/windows.pkl", "wb") as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"windows: {len(out)} of {len(wins)}")
    sub.to_parquet(f"{a.out}/pieces.parquet", index=False)
    if os.path.exists(f"{a.inp}/profiles.npz"):
        pr = np.load(f"{a.inp}/profiles.npz")
        np.savez(f"{a.out}/profiles.npz", **{k: pr[k][m] for k in pr.files})
    wl = pd.read_csv(f"{a.inp}/wells.csv", dtype={"id": str})
    wl[wl.id.isin(keep)].to_csv(f"{a.out}/wells.csv", index=False)
    shutil.copy(f"{a.inp}/sources.csv", f"{a.out}/sources.csv")
    print(f"pieces: {len(sub)} of {len(pc)}; wells {sub.id.nunique()}")
    if a.archives:
        kind = "eval" if a.split == "b12" else "subs"
        for k, name in pd.read_csv(f"{a.inp}/sources.csv").itertuples(index=False):
            name = name.split(" ", 1)[1] if name.startswith("BASE ") else name
            s = pd.read_csv(f"{DATA}/{kind}/{name}/submission.csv.zip", dtype={"id": str})
            s[s.id.isin(keep)].to_csv(f"{a.out}/src{k}.csv.zip", index=False,
                                      compression={"method": "zip", "archive_name": f"src{k}.csv"})
        print("archives written")


if __name__ == "__main__":
    main()
