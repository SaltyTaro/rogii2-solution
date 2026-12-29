"""Estimate whether a curve is supported by its neighbours across windows.

Prediction uses the full scan and the geometry from earlier decoders. The
only labels are single-curve changes in score computed on development wells.
"""

import argparse
from pathlib import Path
import time
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

import wells as w
from junctions import KEYS, SIG, CON

SUMMARY = """span all_std all_fg all_prob all_count all_ghost all_dispersion
    excess sup field fg cost dup v_best v_near v_steady fine twin_f
    anyalt peers surplus alone drop_cost otherink support min_assigned
    max_assigned max_lost min_lost min_margin""".split()


def attributes(a):
    x = pd.read_parquet(a.junctions).sort_values(KEYS).reset_index(drop=True)
    other = pd.read_parquet(a.alternative).query("side == 0")
    panel = pd.read_parquet(a.panel)
    panel = panel.drop(columns=["risk", "matched", "binary", "short", "mode", "i"])
    vert = (
        pd.read_parquet(a.vertical).query("truth == 0").drop(columns=["truth", "track"])
    )
    vert = vert.rename(columns={c: "v_" + c for c in vert if c not in KEYS})
    for df in [other, panel, vert]:
        x = x.merge(df, on=KEYS, how="left", validate="1:1", suffixes=["", "_other"])
    x = x.rename(columns={"span_other": "horiz"})
    x["color"] = x["mode"].map({"1": 0, "L": 1, "P": 1, "RGBA": 2, "RGB": 3})
    x["ends"] = x.up_exists + x.down_exists
    x["joined"] = (x.up_assigned > 0.03).astype(int) + (x.down_assigned > 0.03).astype(
        int
    )
    x["inside"] = x.all_med / x.width
    x["upper"] = x.ya
    x["lower"] = x.height - x.ya - 1600
    x["xedge"] = np.minimum(x.inside, 1 - x.inside)
    x["asym"] = abs(x.start_shift - x.end_shift)
    x["copies"] = x.crowd + 1 - x.predcount
    x["contrast"] = x.soloink - x.otherink
    x["distance"] = abs(x.start_med - x.end_med)
    x["overlap"] = x.shared - x.choices
    ext = {}
    for first, second, labels in [("up_", "down_", CON), ("start_", "end_", SIG)]:
        for name in labels:
            b, c = x[first + name], x[second + name]
            prefix = "edge_" if first == "start_" else ""
            ext[prefix + "min_" + name] = np.minimum(b, c)
            ext[prefix + "max_" + name] = np.maximum(b, c)
    x = pd.concat([x, pd.DataFrame(ext)], axis=1)
    mat = x[SUMMARY]
    z = [x]
    lookup = x.set_index(["id", "index"])
    hop = np.arange(len(x), dtype=np.int64)
    first = hop - x["index"].to_numpy()
    for direction, link in [("back", "prev"), ("ahead", "after")]:
        pre = hop
        indices = first + x[link].to_numpy()
        if not np.all((x[link] < 0) | (x.id.to_numpy()[indices] == x.id)):
            raise ValueError("Inconsistent trace indexing")
        if (
            lookup.index.duplicated().any()
            or (x["index"] != x.groupby("id").cumcount()).any()
        ):
            raise ValueError("Incorrect trace order")
        indices[x[link] < 0] = len(x)
        next_one = np.r_[indices, len(x)]
        seen = np.zeros(len(x))
        total = np.zeros(mat.shape)
        weight = np.zeros(mat.shape)
        for k in range(7):
            pre = next_one[pre]
            seen += pre < len(x)
            if k in [0, 2, 6]:
                z.append(pd.DataFrame({direction + str(k): seen.copy()}))
            if k < 4:
                cur = mat.reindex(pre).reset_index(drop=True)
                if k == 0:
                    z.append(cur.add_prefix(direction + "_"))
                total += cur.fillna(0).to_numpy()
                weight += cur.notna().to_numpy()
        mean = pd.DataFrame(total / np.maximum(weight, 1), columns=SUMMARY).where(
            weight > 0
        )
        z.append((mat - mean).add_prefix(direction + "_gap_"))
    by_panel = x.groupby(["id", "ya", "x0", "x1"])
    by_scan = x.groupby("id")
    by_win = x.groupby(["id", "ya"])
    for nm, g in [("track", by_panel), ("scan", by_scan), ("strip", by_win)]:
        avg = g[SUMMARY].transform("mean")
        z.append((mat - avg).add_prefix(nm + "_diff_"))
        if nm == "scan":
            z.append(avg.add_prefix(nm + "_"))
    return pd.concat(z, axis=1)


def fit(data, a):
    labels = pd.read_parquet(a.targets)
    keys = np.array(sorted(labels.id.unique()), object)
    if w.roster(pd.Index(keys)).reserved.any():
        raise ValueError("Training labels include reserved wells")
    exclude = KEYS + ["index", "prev", "after", "mode", "side"]
    features = list(data.drop(columns=exclude).columns)
    if len(features) != len(set(features)):
        raise ValueError("Repeated feature names")
    local = [
        c
        for c in features
        if not c.startswith(("ahead", "back", "strip_", "scan_", "track_"))
    ]
    reduced = [
        c
        for c in features
        if not c.startswith(
            ("v_", "scan_", "strip_", "track_", "start_", "end_", "up_", "down_")
        )
    ]
    df = data.merge(labels, on=KEYS, validate="1:1")
    for source, reference, panel, vertical, changes in a.extra:
        more = attributes(
            argparse.Namespace(
                junctions=source, alternative=reference, panel=panel, vertical=vertical
            )
        )
        if not more.columns.equals(data.columns):
            raise ValueError("Decoder feature mismatch")
        target = pd.read_parquet(changes)
        if not target.id.isin(keys).all():
            raise ValueError("Unknown labels")
        df = pd.concat(
            [df, more.merge(target, on=KEYS, validate="1:1")], ignore_index=True
        )
    size = df.groupby("id").ya.transform("size") / (1 + len(a.extra))
    weight = (120 / size.clip(30, 350)) ** 0.4
    if a.short:
        weight = weight[df.span < 0.99]
        df = df.loc[weight.index]
    seed = a.seed
    r = []
    t0 = time.monotonic()
    for it in range(a.rounds):
        for j, (tr, va) in enumerate(
            KFold(5, shuffle=True, random_state=seed + it).split(keys)
        ):
            include = df.id.isin(keys[tr])
            models = []
            for k in range(4):
                columns = [features, local, reduced, features][k]
                objective = ["binary", "cross_entropy", "cross_entropy", "regression"][
                    k
                ]
                params = dict(
                    objective=objective,
                    learning_rate=0.045,
                    max_bin=63,
                    num_leaves=[13, 10, 17, 11][k],
                    max_depth=6,
                    min_data_in_leaf=[27, 34, 25, 30][k]
                    if a.short
                    else [55, 76, 48, 64][k],
                    lambda_l2=4.0,
                    feature_fraction=0.48,
                    bagging_freq=2,
                    bagging_fraction=0.84,
                    verbosity=-1,
                    force_col_wise=True,
                    deterministic=True,
                    seed=seed + 1000 * it + 4 * j + k,
                    num_threads=a.threads,
                )
                target = (1 - df.benefit).clip(0, 1)
                if k == 0:
                    target = (df.remove > 0).astype(float)
                if k == 3:
                    target = 0.5 + 0.5 * df.original - df.benefit
                ds = lgb.Dataset(
                    df.loc[include, columns].astype(np.float32),
                    label=target[include],
                    weight=weight[include] if k in (0, 1, 3) else None,
                )
                model = lgb.train(params, ds, num_boost_round=[196, 189, 173, 186][k])
                models.append((model.model_to_string(), columns))
            r.append((list(keys[tr]), list(keys[va]), models))
            print(f"Groups {len(r)} at {time.monotonic() - t0:.1f}s")
    with a.models.open("xb") as f:
        pickle.dump(r, f)
    return r


def infer(data, folds, a):
    v = np.zeros((len(data), 4))
    n = np.zeros(len(data), int)
    for train, held, models in folds:
        choose = ~data.id.isin(train)
        if not a.targets and not a.replay and not choose.all():
            raise ValueError("Overlap with training wells")
        n[choose] += 1
        for k, (txt, cols) in enumerate(models):
            model = lgb.Booster(model_str=txt)
            v[choose, k] += model.predict(
                data.loc[choose, cols].astype(np.float32), num_threads=a.threads
            )
    if not np.isin(n, [len(folds), len(folds) // 5]).all():
        raise ValueError("Incomplete held-out predictions")
    keep = (
        KEYS
        + "mode fraction joined ends min_assigned max_assigned min_lost max_lost min_margin max_margin span twin_f all_prob all_fg all_count all_std sup field excess cost num v_best v_near v_spread direct support drop_cost shared peers reverse choices window nalt v_weight height width".split()
    )
    df = data[keep].copy()
    df[["prob", "local", "linked", "net"]] = v / n[:, None]
    df["unlikely"] = 0.25 * (df.prob + df.local + df.linked + df.net)
    df.to_parquet(a.out, index=False)
    if a.targets:
        q = df.merge(pd.read_parquet(a.targets), on=KEYS)
        q["gain"] = 1e6 * q.remove / q.nwin / q.id.nunique()
        for score in ["prob", "local", "linked", "net", "unlikely"]:
            for threshold in [0.5, 0.6, 0.7]:
                y = (
                    q[q[score] > threshold]
                    .sort_values(score, ascending=False)
                    .drop_duplicates(["id", "ya"])
                )
                gains = y.groupby("id").gain.sum()
                print(
                    f"{score} > {threshold} {len(y)} changes, {(gains > 0).sum()}/{(gains < 0).sum()} {gains.sum():.1f} trimmed {gains.sort_values().iloc[:-5].sum():.1f}"
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for path in ["junctions", "alternative", "panel", "vertical", "models", "out"]:
        p.add_argument(path, type=Path)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--targets", type=Path)
    p.add_argument("--seed", type=int, default=64264)
    p.add_argument("--extra", type=Path, nargs=5, action="append", default=[])
    p.add_argument("--short", action="store_true")
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    t0 = time.monotonic()
    data = attributes(a)
    print(data.shape)
    if a.targets:
        folds = fit(data, a)
    else:
        with a.models.open("rb") as f:
            folds = pickle.load(f)
    infer(data, folds, a)
    print(f"Elapsed {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
