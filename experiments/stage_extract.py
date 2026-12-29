"""Build a compact b12 extract of one chain's selection stage for a search round (run on the VM).

  SETSEL_POOL=v4-pool8-cnn SETSEL_SEL=v4-pool8-cnn-sel SETSEL_REF=v4-pool8-cnnsel-ref6 SETSEL_TAG=-v4-pool8 \
  SETSEL_THR=0.6 SETSEL_DTHR=0.6 python experiments/stage_extract.py OUT_DIR [--all-wells]

Needs residual.py's matrices.pkl / oof_additions and withdraw.py's oof_withdrawals for that pool (post_v7c.sh ran).
Writes, for the SEARCH wells (b12 minus a fixed 25 % lock-box that the search never sees; --all-wells keeps all 415,
for verifying the scorer against residual.py / withdraw.py's own numbers):
  windows.pkl        {(id, ya): dict(ng, fixed, fixed_ids, raw, raw_ids)}: per scored window the metric's F matrices
                     (F < 0.5 already zeroed) of the incumbent's refined kept curves (fixed, rows = fixed_ids = their
                     pool piece ids) and of every pool piece (raw, rows = raw_ids), columns = the window's GT curves
  pieces.parquet     the pool's piece features (selector inputs) + qh (selector OOF q-hat) + kept (the selector's
                     choice) + t_q / t_paired / t_g (GT-derived TARGETS: best F vs any GT curve, Hungarian-paired,
                     best GT index; never features)
  pairs.parquet      overlapping piece pairs (s = share of i near j, identity distances, ...) + p_dup (OOF P(dup))
  control_add.parquet, control_withdraw.parquet   the deployed set-aware decisions (OOF): raw pieces added,
                     kept pieces withdrawn (both keyed id, ya, curve = pool piece id)
  wells.csv          id, mode, n_gt, bucket, half (a fixed split for consistency checks)
  pool_curves.csv.zip, ref_curves.csv.zip, gt_curves.csv.zip   geometry (pool, incumbent refined output, GT + zone)
  crops.csv          zone-crop offsets and scan mode
The lock-box well list goes to OUT_DIR/../lockbox_<TAG>.txt (keep it away from the search).
"""
import argparse
import hashlib
import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "setmodels"))
import residual as A  # noqa: E402
import withdraw as W  # noqa: E402

DATA = A.DATA


def h(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--all-wells", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res, wd = A.OUT, A.EVAL / f"stage_withdraw{A.TAG}"
    with (res / "matrices.pkl").open("rb") as f:
        matrix = W.JOB["matrix"] = pickle.load(f)

    # wells: mode, GT count, bucket; lock-box = every 4th well by hash within each mode
    sol = pd.read_csv(DATA / "train_curves_b12.csv", dtype={"id": str}).set_index("id")
    crops = pd.read_csv(DATA / "kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")
    wells = pd.DataFrame(index=sorted(matrix))
    wells["mode"] = crops["mode"].reindex(wells.index)
    wells["n_gt"] = sol.curves.reindex(wells.index).map(lambda c: len(json.loads(c)))
    wells["bucket"] = pd.cut(wells.n_gt, [0, 1, 2, 4, 8, 16, 1000],
                             labels=["1", "2", "3-4", "5-8", "9-16", "17+"]).astype(str)
    wells["rank"] = [h(w + "lockbox") for w in wells.index]
    wells["lockbox"] = False
    for _, g in wells.groupby("mode"):
        order = g.sort_values("rank").index
        wells.loc[order[3::4], "lockbox"] = True
    wells["half"] = [h(w + "half") % 2 for w in wells.index]
    lock = sorted(wells.index[wells.lockbox])
    (out.parent / f"lockbox{A.TAG}.txt").write_text("\n".join(lock) + "\n")
    keep = set(wells.index) if a.all_wells else set(wells.index[~wells.lockbox])
    print(f"wells {len(wells)}, lock-box {len(lock)}, extract {len(keep)}", flush=True)

    # fixed rows -> pool piece ids (withdraw.py's verified reconstruction of the refined incumbent)
    features = pd.read_parquet(A.POOL / "pieces_b12.parquet")
    features["qh"] = pd.read_parquet(A.POOL / "selector_oof.parquet").q.to_numpy()
    features, _ = A.survivor_features(features)
    by_curve = features[~features.kept].groupby(["id", "curve"]).ya.agg(set)
    W.JOB["rejected"] = {w: f.droplevel("id").to_dict() for w, f in by_curve.groupby(level="id")}

    def read(tag):
        return pd.read_csv(A.EVAL / tag / "submission.csv.zip", dtype={"id": str}).set_index("id").curves

    raw, sel, refined = map(read, [A.POOL_NAME, A.SEL_NAME, A.REF_NAME])
    W.JOB["sources"] = {w: (raw[w], sel[w], refined[w], A.R.M._parse_zone(sol.zone[w])) for w in wells.index}
    with Pool(12) as pool:
        maps = list(pool.imap_unordered(W.map_well, list(wells.index)))
    fixed_rows = {}
    for _, _, rows in maps:
        for w, ya, pool_id, j, _, _ in rows:
            fixed_rows.setdefault((w, int(ya)), {})[int(j)] = int(pool_id)
    labels = pd.read_parquet(A.POOL / "qlab_b12.parquet").sort_values("curve")
    raw_ids = labels.groupby(["id", "ya"]).curve.agg(list).to_dict()

    win = {}
    for w, well in matrix.items():
        if w not in keep:
            continue
        for ya, (fixed, pooled) in well.items():
            k = (w, int(ya))
            fr = fixed_rows.get(k, {})
            assert sorted(fr) == list(range(len(fixed))), (k, sorted(fr), len(fixed))
            rid = raw_ids.get(k, [])
            assert len(rid) == len(pooled), (k, len(rid), len(pooled))
            win[k] = dict(ng=int(fixed.shape[1]), fixed=fixed.astype(np.float32),
                          fixed_ids=np.array([fr[j] for j in range(len(fixed))], int),
                          raw=pooled.astype(np.float32), raw_ids=np.array(rid, int))
    with (out / "windows.pkl").open("wb") as f:
        pickle.dump(win, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"windows {len(win)}", flush=True)

    pieces = features[features.id.isin(keep)].copy()
    lab = labels.rename(columns={"q": "t_q", "paired": "t_paired", "g": "t_g"})
    pieces = pieces.merge(lab[["id", "curve", "ya"] + [c for c in ("t_q", "t_paired", "t_g") if c in lab]],
                          on=["id", "curve", "ya"], how="left")
    for c in pieces.select_dtypes("float64"):
        pieces[c] = pieces[c].astype(np.float32)
    pieces.to_parquet(out / "pieces.parquet", index=False)
    pr = pd.read_parquet(A.POOL / "pairs_b12.parquet")
    pr = pr[pr.id.isin(keep)]
    dp = pd.read_parquet(A.POOL / "dup_pairs.parquet")
    dp = dp[dp.id.isin(keep)].rename(columns={"p": "p_dup"})
    pr = pr.merge(dp[["id", "ya", "i", "j", "p_dup"]], on=["id", "ya", "i", "j"], how="left")
    for c in pr.select_dtypes("float64"):
        pr[c] = pr[c].astype(np.float32)
    pr.to_parquet(out / "pairs.parquet", index=False)
    print(f"pieces {len(pieces)} x {pieces.shape[1]}, pairs {len(pr)} x {pr.shape[1]}", flush=True)

    add = pd.read_parquet(res / "oof_additions.parquet")
    wdr = pd.read_parquet(wd / "oof_withdrawals.parquet")
    add[add.id.isin(keep)][["id", "ya", "curve"]].to_parquet(out / "control_add.parquet", index=False)
    wdr[wdr.id.isin(keep)][["id", "ya", "curve"]].to_parquet(out / "control_withdraw.parquet", index=False)
    wells.loc[sorted(keep), ["mode", "n_gt", "bucket", "half"]].rename_axis("id").to_csv(out / "wells.csv")
    crops.loc[sorted(keep)].to_csv(out / "crops.csv")
    z = dict(method="zip", archive_name="curves.csv")
    pd.DataFrame({"curves": raw.reindex(sorted(keep))}).rename_axis("id").to_csv(out / "pool_curves.csv.zip",
                                                                                compression=z)
    pd.DataFrame({"curves": refined.reindex(sorted(keep))}).rename_axis("id").to_csv(out / "ref_curves.csv.zip",
                                                                                    compression=z)
    sol.loc[sorted(keep)].to_csv(out / "gt_curves.csv.zip", compression=z)
    print("done", flush=True)


if __name__ == "__main__":
    main()
