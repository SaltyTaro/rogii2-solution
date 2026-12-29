"""Measure perfect annotated-mask complementarity and cross-model teachers on b12 palette/bilevel wells.

Run on the VM with python experiments/setmodels/domain.py. Results stay in eval/stage_domain.
The curves and confidence scores used to choose pseudo-labels are held out by well.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

DATA = Path(os.environ.get("ROGII_DATA", "/data/rogii"))
sys.path.insert(0, str(DATA))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import metric as M
from levers import parse

EVAL = DATA / "eval"
OUT = EVAL / "stage_domain"
CURRENT = "cnnsel-ref6"
MASK = "gt-now"
V5 = "v5-plain"
POOL = "v4-pool4c-cnn"
TEST_WEIGHTS = {"P": 0.184 / 0.996, "1": 0.192 / 0.996}
CELLS = {}
TEACHERS = {}


def curve_matrix(pred, gt):
    f = np.zeros((len(pred), len(gt)))
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            if (p.bbox[2] + M.TAU < g.bbox[0] or g.bbox[2] + M.TAU < p.bbox[0]
                    or p.bbox[3] + M.TAU < g.bbox[1] or g.bbox[3] + M.TAU < p.bbox[1]):
                continue
            value = M._pair_f(p, g)
            if value >= M.PAIR_F_MIN:
                f[i, j] = value
    return f


def optimum(f, mandatory_count):
    """Keep the first mandatory_count rows; optimize optional rows under the PQ denominator."""
    f = np.asarray(f)
    required = np.arange(len(f)) < mandatory_count
    value = 0.0
    for _ in range(20):
        profit = np.maximum(2 * f - value * (~required[:, None]), 0)
        rows, cols = linear_sum_assignment(-profit)
        good = (f[rows, cols] > 0) & ((profit[rows, cols] > 0) | required[rows])
        rows, cols = rows[good], cols[good]
        new = 2 * f[rows, cols].sum() / (f.shape[1] + mandatory_count + (~required[rows]).sum())
        if abs(new - value) < 1e-12:
            return new
        value = new
    raise RuntimeError("subset score failed to converge")


def indexed_window(parts, z):
    idx = np.flatnonzero((parts.ymax >= z[:, 1].min()) & (parts.ymin <= z[:, 3].max()))
    result, indices = [], []
    for i in idx:
        c = M._prepare_sampled([parts.curves[i]], z)
        if c is not None:
            result.append(c)
            indices.append(i)
    return indices, result


def run_well(wid):
    gt_cell, zone_cell, current_cell, pool_cell, mask_cell, v5_cell = CELLS[wid]
    zone = np.asarray(json.loads(zone_cell), float)
    gt, current = parse(gt_cell), parse(current_cell)
    native = M.score_well(gt, current, zone, chunk=M.WINDOW)
    truth, selected, pooled, perfect_mask = map(M._Parts, (gt, current, parse(pool_cell), parse(mask_cell)))
    v5 = M._Parts(parse(v5_cell))
    rows = []
    for ya in range(int(zone[:, 1].min() // M.WINDOW) * M.WINDOW, int(np.ceil(zone[:, 3].max())), M.WINDOW):
        z = zone.copy()
        z[:, 1] = np.maximum(z[:, 1], ya)
        z[:, 3] = np.minimum(z[:, 3], ya + M.WINDOW)
        z = z[z[:, 3] > z[:, 1]]
        if not len(z):
            continue
        g = truth.window(z)
        if not g:
            continue
        pi, p = indexed_window(pooled, z)
        s = curve_matrix(selected.window(z), g)
        p = curve_matrix(p, g)
        m = curve_matrix(perfect_mask.window(z), g)
        v = curve_matrix(v5.window(z), g)
        base = np.vstack((s, p))
        r = dict(id=wid, ya=ya, n_gt=len(g), current=optimum(s, len(s)),
                 gt_linker=optimum(m, len(m)), add_mask=optimum(np.vstack((s, m)), len(s)),
                 oracle_current=optimum(s, 0), oracle_base=optimum(base, 0),
                 oracle_plus_mask=optimum(np.vstack((base, m)), 0),
                 add_v5=optimum(np.vstack((s, v)), len(s)), oracle_plus_v5=optimum(np.vstack((base, v)), 0))
        for teacher_name, subset in TEACHERS.get((wid, ya), {}).items():
            hit = p[[i in subset for i in pi]]
            q = hit.max(axis=1) if len(hit) else np.array([])
            r[teacher_name + "_n"] = len(q)
            r[teacher_name + "_good"] = (q >= .8).sum()
            r[teacher_name + "_bad"] = (q < .5).sum()
            r[teacher_name + "_covered"] = (hit.max(axis=0) >= .8).sum() if len(hit) else 0
        rows.append(r)
    actual = np.mean([r["current"] for r in rows])
    assert native is not None and abs(actual - native) < 1e-5, (wid, native, actual)
    return rows


def load_teachers(target_ids):
    # One candidate per source-0 traversal; source-2 is the other model's plain tracker.
    features = pd.read_parquet(EVAL / POOL / "pieces_b12.parquet", columns=["id", "ya", "curve", "src"])
    scores = pd.read_parquet(EVAL / POOL / "selector_oof.parquet", columns=["q"])
    assert len(scores) == len(features)
    features["qh"] = scores.q.to_numpy()
    features = features[features.id.isin(target_ids)]
    strong = features[(features.src == 0) & (features.qh >= .85)][["id", "ya", "curve"]]
    other = features[(features.src == 2) & (features.qh >= .85)][["id", "ya", "curve"]]
    edges = pd.read_parquet(EVAL / POOL / "pairs_b12.parquet")
    edges = edges[(edges.s >= .8) & edges.id.isin(target_ids)][["id", "ya", "i", "j"]]
    symmetric = edges.merge(edges.rename(columns={"i": "j", "j": "i"}), on=["id", "ya", "i", "j"])
    matched = (symmetric.merge(strong.rename(columns={"curve": "i"}), on=["id", "ya", "i"])
               .merge(other.rename(columns={"curve": "j"}), on=["id", "ya", "j"]))
    consensus = matched[["id", "ya", "i"]].drop_duplicates().rename(columns={"i": "curve"})
    for name, df in (("confidence", strong), ("consensus", consensus)):
        for k, group in df.groupby(["id", "ya"]):
            TEACHERS.setdefault(k, {})[name] = set(group.curve)


def summarize(windows, modes):
    scores = ["current", "gt_linker", "add_mask", "oracle_current", "oracle_base", "oracle_plus_mask",
              "add_v5", "oracle_plus_v5"]
    by_well = windows.groupby("id")[scores].mean()
    by_well["gain_add"] = by_well.add_mask - by_well.current
    by_well["gain_source"] = by_well.oracle_plus_mask - by_well.oracle_base
    by_well["gain_policy_pool"] = by_well.oracle_base - by_well.current
    by_well["gain_v5_source"] = by_well.oracle_plus_v5 - by_well.oracle_base
    by_well["gain_v5_add"] = by_well.add_v5 - by_well.current
    for teacher in ("confidence", "consensus"):
        counts = windows.groupby("id")[["n_gt"] + [teacher + k for k in ("_n", "_good", "_bad", "_covered")]].sum()
        n = counts[teacher + "_n"]
        by_well[teacher + "_quality_given_any"] = counts[teacher + "_good"] / n.where(n > 0)
        by_well[teacher + "_bad_given_any"] = counts[teacher + "_bad"] / n.where(n > 0)
        by_well[teacher + "_has_seeds"] = (n > 0).astype(float)
        by_well[teacher + "_coverage"] = counts[teacher + "_covered"] / counts.n_gt
    by_well["mode"] = modes.reindex(by_well.index)
    by_well.to_csv(OUT / "wells.csv")
    windows.to_parquet(OUT / "windows.parquet", index=False)
    print("wells", by_well["mode"].value_counts().to_dict(), "windows", len(windows))
    print(by_well.groupby("mode").mean().T.round(4).to_string())
    # Paired bootstrap, stratified by scan mode; other scan modes held at the incumbent.
    rng = np.random.default_rng(20261122)
    for col in ("gain_add", "gain_source", "gain_policy_pool", "gain_v5_add", "gain_v5_source"):
        point = 0.0
        boot = np.zeros(10000)
        for mode, weight in TEST_WEIGHTS.items():
            x = by_well.loc[by_well["mode"] == mode, col].to_numpy()
            point += weight * x.mean()
            boot += weight * rng.choice(x, size=(len(boot), len(x)), replace=True).mean(axis=1)
        print(f"{col} all-test-mix increment {point:.5f}, well bootstrap 95% {np.quantile(boot, [.025, .975]).round(5)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    crops = pd.read_csv(DATA / "kaggle_ds/train-zone/crops.csv", dtype={"id": str, "mode": str}).set_index("id")
    ids = set(crops[(crops.batch == "b12") & crops["mode"].isin(TEST_WEIGHTS)].index)
    sol = pd.read_csv(DATA / "train_curves_b12.csv", dtype={"id": str}).set_index("id").loc[sorted(ids)]
    subs = [pd.read_csv(EVAL / tag / "submission.csv.zip", dtype={"id": str}).set_index("id").curves
            for tag in (CURRENT, POOL, MASK, V5)]
    for w, row in sol.iterrows():
        CELLS[w] = (row.curves, row.zone, *(s.at[w] for s in subs))
    load_teachers(ids)
    print("Scoring", len(ids), "wells", flush=True)
    ordered = sorted(ids, key=lambda w: -len(CELLS[w][0]))
    output = []
    with Pool(a.workers) as pool:
        for i, rows in enumerate(pool.imap_unordered(run_well, ordered), start=1):
            output.extend(rows)
            if i % 10 == 0:
                print("wells finished", i, flush=True)
    windows = pd.DataFrame(output).fillna(0)
    summarize(windows, crops["mode"])


if __name__ == "__main__":
    main()
