"""Hybrid of two files that Kaggle has already scored: one file's cells on colour scans (RGB, RGBA),
the other's on 1-bit, palette and greyscale scans. No cell is edited.

Why: the December 20 removal stages lean on an image model that counts the curves of a track. On held-out
training wells that model is sound on colour scans (count error 23 %, false "fewer curves" alarms 3-4 %)
and poor on 1-bit and palette scans (error 47-52 %, 87-89 % in crowded tracks; false alarms 7-11 %, 36-40 %
in crowded tracks). So the stages built on it are taken only where it can be trusted.

    python hybrid.py test COLOUR_NAME OTHER_NAME OUT.csv.zip     # names under $ROGII_DATA/subs
    python hybrid.py b12  COLOUR_NAME OTHER_NAME OUT.csv.zip     # names under $ROGII_DATA/eval, scores it
"""
import hashlib
import os
import sys

import pandas as pd

D = os.environ.get("ROGII_DATA", "/data/rogii")
sys.path.insert(0, D)
COLOUR = {"RGB", "RGBA"}


def read(folder, name):
    d = pd.read_csv(f"{D}/{folder}/{name}/submission.csv.zip", dtype=str)
    d.columns = ["id", "curves"]
    return d


def main():
    split, colour, other, out = sys.argv[1:5]
    folder = "subs" if split == "test" else "eval"
    a, b = read(folder, colour), read(folder, other)
    assert list(a.id) == list(b.id), "the two files list the wells in a different order"
    if split == "test":
        modes = pd.read_csv(f"{D}/test_modes.csv", dtype=str).set_index("id")["mode"]
        sample = pd.read_csv(f"{D}/sample_submission.csv", dtype=str)
        assert list(sample.id) == list(a.id), "ids differ from sample_submission"
    else:
        import metric as M
        crops = pd.read_csv(f"{D}/kaggle_ds/train-zone/crops.csv", dtype=str)
        modes = crops[crops.batch == "b12"].set_index("id")["mode"]
    m = a.id.map(modes)
    assert m.notna().all(), "a well without a scan mode"
    use_a = m.isin(COLOUR)
    h = a.copy()
    h.loc[~use_a, "curves"] = b.curves[~use_a]
    assert (h.curves[use_a] == a.curves[use_a]).all() and (h.curves[~use_a] == b.curves[~use_a]).all()
    print(f"wells {len(h)}: {int(use_a.sum())} from {colour} ({m[use_a].value_counts().to_dict()}), "
          f"{int((~use_a).sum())} from {other} ({m[~use_a].value_counts().to_dict()})")
    print(f"cells that differ between the two sources: colour group {int((a.curves != b.curves)[use_a].sum())}, "
          f"other group {int((a.curves != b.curves)[~use_a].sum())}; empty cells {int((h.curves.str.len() < 5).sum())}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    h.to_csv(out, index=False, compression=dict(method="zip", archive_name="submission.csv"))
    back = pd.read_csv(out, dtype=str)
    assert list(back.columns) == ["id", "curves"] and (back.id == h.id).all() and (back.curves == h.curves).all()
    print("wrote", out, os.path.getsize(out), "bytes, sha256", hashlib.sha256(open(out, "rb").read()).hexdigest())
    if split != "test":
        gt = pd.read_csv(f"{D}/train_curves_b12.csv", dtype=str, usecols=["id", "curves", "zone"])
        s = {n: pd.Series(M.score_per_well(gt, d, "id", n_jobs=48)).astype(float) for n, d in ((colour, a), (other, b), ("hybrid", h))}
        for n, v in s.items():
            print(f"b12 {n}: {v.mean():.6f}")
        d = s["hybrid"] - s[other]
        print(f"hybrid over {other}: {d.mean():+.6f}; wells better {(d > 1e-9).sum()} worse {(d < -1e-9).sum()}")


if __name__ == "__main__":
    main()
