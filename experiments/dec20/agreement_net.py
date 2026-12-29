"""Estimate the expected matched value of each stroke, excluding its well."""

import argparse
from pathlib import Path
import pickle
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import wells as w

KEYS = ["id", "ya", "view", "slot"]
META = KEYS + ["closest", "win"]
SUMMARY = """rows start end mid sd width ink high weak count pure pureink purefg
    sideink novel deficit spare peer_best peer_margin peer_unique zone_nearby
    zone_section mean_best mean_benefit mean_cont mean_both mean_orig mean_twice
    mean_surrounded max_cont prior_best prior_benefit""".split()
KEEP = """family height wide position startx endx zone_xmin zone_xmax zone_block zone_edge zone_pieces
    mean_precision mean_recall mean_area mean_prev mean_future mean_avoid mean_deep mean_margin
    mean_largest mean_growth mean_gap mean_attached mean_lastseen mean_firstseen std_benefit max_benefit
    rival_rows rival_start rival_end rival_pure rival_ink trace_cont prior_margin pureink""".split()


def features(root):
    d = pd.read_parquet(root, use_threads=False)
    d = d.dropna(subset=["ya"]).sort_values(KEYS).reset_index(drop=True)
    d["group"] = (d.view > 0).astype(int)
    d["kind"] = d.view.clip(upper=2)
    d["farther"] = np.maximum(d.start, d.end)
    d["nearer"] = np.minimum(d.start, d.end)
    d["edge"] = np.minimum(d.mid, d.wide - d.mid)
    d["relative"] = d.mid / d.wide
    d["missing"] = d.mean_benefit - d.prior_benefit
    d.loc[d.view == 1, "missing"] = 0.0
    d["amount"] = d.rows * d.pure
    d["contrast"] = d.pureink - d.sideink
    d["explained"] = d.pure * d.pureink
    d["when"] = np.minimum(d.position, 1 - d.position)
    d["wide_ratio"] = d.width / d.wide
    d["depth"] = np.minimum(d.below, d.ya)
    # Deviations from typical support, excluding the competing candidates
    # when summarising the submitted path itself.
    fields = [d]
    for group, axes in [("scan", ["id", "view"]), ("bin", ["id", "view", "ya"])]:
        avg = d.groupby(axes, sort=False)[SUMMARY].transform("mean")
        fields.append((d[SUMMARY] - avg).add_prefix(group + "_"))
    return pd.concat(fields, axis=1)


def train(a, dev):
    feat = [x for x in dev if x not in META]
    frames = []
    for src, truth in [(None, a.labels)] + a.extra:
        x = dev if src is None else features(src)
        y = pd.read_parquet(truth)
        frames.append(x.merge(y, on=KEYS, validate="1:1"))
    d = pd.concat(frames, ignore_index=True)
    ids = pd.Index(sorted(d.id.unique()))
    meta = w.roster(ids)
    if len(ids) != 313 or meta.reserved.any():
        raise ValueError("Ineligible training well")
    print(len(d), "training pieces", len(feat), "features")
    out = []
    start = time.monotonic()
    for seed in range(a.repeats):
        cv = StratifiedKFold(5, shuffle=True, random_state=a.seed + seed)
        for h, (tr, va) in enumerate(cv.split(ids, meta["mode"])):
            incl = d.id.isin(ids[tr])
            models = []
            rel = d.contribution - 0.5 * d.original
            for task in range(3):
                columns = [
                    f
                    for f in feat
                    if not (
                        task == 1
                        and f.startswith(
                            (
                                "rival_",
                                "delta_",
                                "max_",
                                "min_",
                                "std_",
                                "scan_",
                                "bin_",
                                "versus_",
                            )
                        )
                    )
                ]
                if task == 2:
                    columns = [
                        f
                        for f in feat
                        if not f.startswith(
                            ("scan_", "bin_", "zone_", "delta_", "min_", "std_")
                        )
                    ]
                objective, target = [
                    ("cross_entropy", d.contribution.clip(0, 1)),
                    ("regression", (0.5 + rel * 0.92).clip(0, 1)),
                    ("binary", (rel > 0).astype(float)),
                ][task]
                size = d.groupby("id").ya.transform("size") / len(frames)
                wt = (180.0 / size.clip(50, 1000)) ** [0.25, 0.46, 0.06][task]
                # Very crowded windows have nearly tied alternatives.
                if task == 2:
                    wt *= 0.35 + rel.abs().clip(0, 0.6)
                params = dict(
                    objective=objective,
                    num_leaves=[15, 12, 13][task],
                    learning_rate=0.045,
                    feature_fraction=[0.46, 0.70, 0.48][task],
                    bagging_fraction=0.88,
                    bagging_freq=3,
                    verbosity=-1,
                    max_depth=7,
                    min_data_in_leaf=[65, 80, 72][task],
                    lambda_l2=[4.0, 9.0, 4.0][task],
                    deterministic=True,
                    seed=a.seed + seed * 50 + h * 3 + task,
                    num_threads=a.threads,
                    max_bin=63,
                    force_col_wise=True,
                )
                ds = lgb.Dataset(
                    d.loc[incl, columns].astype(np.float32),
                    label=target[incl],
                    weight=wt[incl],
                )
                m = lgb.train(params, ds, num_boost_round=[188, 173, 171][task])
                models.append((columns, m.model_to_string()))
            out.append((ids[tr].tolist(), ids[va].tolist(), models))
            print(f"{len(out)} folds in {time.monotonic() - start:.1f}s")
    with a.model.open("xb") as f:
        pickle.dump(out, f)
    return out


def predict(a, data, models):
    y = np.zeros((len(data), 3))
    count = np.zeros(len(data), int)
    for tr, va, group in models:
        hold = ~data.id.isin(tr)
        if a.mode == "test" and not hold.all():
            raise ValueError("Overlap with training data")
        for i, (features, model) in enumerate(group):
            net = lgb.Booster(model_str=model)
            y[hold, i] += net.predict(
                data.loc[hold, features].astype(np.float32), num_threads=a.threads
            )
        count[hold] += 1
    if not np.isin(count, [len(models) // 5, len(models)]).all():
        raise ValueError("Unexpected fold count")
    columns = list(dict.fromkeys(META + SUMMARY + KEEP))
    d = data[columns].copy()
    d[["support", "value", "likely"]] = y / count[:, None]
    d["strength"] = 0.38 * d.support + 0.30 * d.value + 0.32 * d.likely
    d.to_parquet(a.out, index=False)
    print(len(d), "predictions", d.id.nunique(), "wells")
    return d


def report(pred, labels):
    z = pred.merge(pd.read_parquet(labels), on=KEYS, validate="1:1")
    z["gain"] = 1e6 * z.delta / z.nwin / 313
    for add in (False, True):
        base = z[(z.view > 0) == add].copy()
        print("add" if add else "drop")
        for field in ["support", "value", "likely", "strength"]:
            rank = base[field] if add else 1.0 - base[field]
            t = (
                base.assign(rank=rank)
                .sort_values("rank", ascending=False)
                .drop_duplicates(["id", "ya"])
            )
            r = []
            for level in (0.42, 0.5, 0.55, 0.60, 0.65, 0.70, 0.77):
                x = t[t["rank"] > level]
                g = x.groupby("id").gain.sum()
                r.append(
                    f"{level}: {len(x)} {(g > 0).sum()}/{(g < 0).sum()} {g.sum():.0f}({g.sort_values().iloc[:-5].sum():.0f})"
                )
            print(field, " ".join(r))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["fit", "replay", "test"])
    for name in ["features", "model", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--extra", type=Path, nargs=2, action="append", default=[])
    p.add_argument("--labels", type=Path)
    p.add_argument("--threads", type=int, default=15)
    p.add_argument("--seed", type=int, default=200037)
    p.add_argument("--repeats", type=int, default=2)
    a = p.parse_args()
    start = time.monotonic()
    data = features(a.features)
    if a.mode == "fit":
        models = train(a, data)
    else:
        with a.model.open("rb") as f:
            models = pickle.load(f)
    d = predict(a, data, models)
    if a.labels:
        report(d, a.labels)
    print(f"Finished in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
