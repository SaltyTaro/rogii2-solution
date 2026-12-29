"""Estimate a curve's contribution from foreground and print evidence.

The training target is the loss in matched F from excluding a curve. A
second model estimates the probability of improving the window with the
same edit. Training splits are always at well level.
"""

import argparse
from pathlib import Path
import pickle
import time
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import wells as w

KEYS = ["id", "ya", "slot"]
PANEL = ["id", "x0", "x1", "y0", "y1"]
SHORT = [
    "field",
    "fg",
    "strong",
    "cost",
    "best",
    "one",
    "sup",
    "perpen",
    "duration",
    "dup",
    "unique",
    "spread",
    "straight",
    "flat",
    "against",
    "next",
    "outside",
    "edge",
    "pos",
    "length",
]


def attributes(q):
    df = q.copy()
    df["assigned"] = df.duration * (1.1 - df.outside) * np.sqrt(df.pl * df.pr)
    df["side"] = np.minimum(df.pos, 1.0 - df.pos)
    df["closest"] = np.minimum(df.left_gap, df.right_gap)
    df["widen"] = df.spread / df.width
    df["place"] = df.x0 / df.wscan
    df["layout"] = df.x1 / df.wscan
    df["part"] = df.ya / df.height
    df["rate"] = df.length / (df.depth + 5.0)
    df["row"] = df.length / df.live
    df["center"] = df.n / df.mass
    df["margin"] = df.pl * df.pr
    df["relative"] = df.peak * (df.num - df.maximum)
    df["color"] = df["mode"].map({"1": 0, "L": 1, "P": 1, "RGB": 2, "RGBA": 3})
    df["rank"] = df.groupby(KEYS).assigned.rank(method="first", ascending=False)
    df["scales"] = df.groupby(KEYS).assigned.transform("size")
    prior = df.sort_values(["id", "ya", "i", "pos"])
    seg = prior.groupby(PANEL)
    sub = prior.groupby(["id", "i"])
    desc = [
        "num",
        "mass",
        "avg",
        "prob_less",
        "excess",
        "surplus",
        "peak",
        "npen",
        "conf",
        "sup_high",
        "best_high",
        "cost_high",
        "width",
        "fg",
        "field",
    ]
    mods = [prior]
    center = sub[SHORT].transform("mean")
    mods.append((prior[SHORT] - center).add_prefix("z_"))
    mods.append(center.add_prefix("avg_"))
    mods.append(sub[SHORT[:11]].rank(pct=True).add_prefix("pct_"))
    mods.append(seg[desc].transform("mean").add_prefix("region_"))
    mods.append(seg[desc].transform("std").add_prefix("var_"))
    # Group by lateral order for stable, repeated traces across windows.
    ranks = sub.pos.rank(method="first")
    order = prior.groupby([*(prior[c] for c in PANEL), ranks])
    mods.append(order[SHORT].transform("mean").add_prefix("pen_"))
    mods.append(order[SHORT[:10]].transform("std").add_prefix("variation_"))
    final = pd.concat(mods, axis=1)
    return final[final["rank"] == 1].sort_values(KEYS).reset_index(drop=True)


def features(df):
    remove = KEYS + ["mode", "i", "x0", "x1", "y0", "y1", "rank"]
    return list(df.drop(columns=remove).columns)


def models(data, a):
    labels = pd.read_parquet(a.targets)
    fit = labels.id.unique()
    keep = w.roster(pd.Index(fit))
    if keep.reserved.any():
        raise ValueError("A reserved well is present in the training table")
    columns = features(data)
    df = data[data.id.isin(fit)].merge(labels, on=KEYS)
    df = df[(df.n <= 7) & (df.duration > 0.08)].reset_index(drop=True)
    names = np.array(sorted(set(df.id)), object)
    checkpoint = []
    start = time.monotonic()
    X = df[columns].astype(np.float32)
    count = df.groupby("id").slot.transform("size")
    for it in range(a.rounds):
        folds = KFold(5, shuffle=True, random_state=a.seed + it)
        for j, (tr, va) in enumerate(folds.split(names)):
            train = names[tr]
            held = names[va]
            inside = df.id.isin(train)
            z = 3 * (j + 5 * it) + a.seed
            rate = 0.056 if it % 2 == 0 else 0.036
            n = int(9.0 / rate)
            pred = []
            for k in range(3):
                suffix = ("binary", "cross_entropy", "cross_entropy")[k]
                if k == 0:
                    y = (df.remove > 0).astype(float)
                else:
                    y = (1.0 - df.benefit).clip(0.0, 1.0)
                weight = np.power(100 / count.clip(25, 260), (0.3, 0.45, 0.0)[k])
                pick = (
                    columns
                    if k != 2
                    else [
                        c
                        for c in columns
                        if not c.startswith(
                            ("pen_", "variation_", "region_", "var_", "pct_", "avg_")
                        )
                    ]
                )
                ds = lgb.Dataset(
                    X.loc[inside, pick], label=y[inside], weight=weight[inside]
                )
                params = dict(
                    objective=suffix,
                    verbosity=-1,
                    learning_rate=rate,
                    num_leaves=[11, 9, 16][k],
                    max_depth=5,
                    min_data_in_leaf=[64, 92, 44][k],
                    lambda_l2=6.0,
                    num_threads=a.threads,
                    feature_fraction=0.66,
                    bagging_freq=3,
                    bagging_fraction=0.88,
                    max_bin=63,
                    force_col_wise=True,
                    seed=z + k,
                    deterministic=True,
                )
                model = lgb.train(params, ds, num_boost_round=n)
                pred.append((model.model_to_string(), pick))
            checkpoint.append((train.tolist(), held.tolist(), pred))
        print(f"{it + 1} rounds in {time.monotonic() - start:.1f}s")
    with open(a.models, "xb") as f:
        pickle.dump(checkpoint, f)
    return infer(data, a)


def assign(df, scores):
    z = df[KEYS].copy()
    for j, k in enumerate(["binary", "matched", "short"]):
        z[k] = scores[:, j]
    z["risk"] = scores.mean(1)
    return z


def infer(data, a):
    with open(a.models, "rb") as f:
        checkpoint = pickle.load(f)
    scores = np.zeros((len(data), 3))
    used = np.zeros(len(data), np.int32)
    for train, _, blocks in checkpoint:
        choose = ~data.id.isin(train)
        if not (a.targets or a.replay) and not choose.all():
            raise ValueError("Training overlap")
        used[choose] += 1
        for k, (text, cols) in enumerate(blocks):
            model = lgb.Booster(model_str=text)
            scores[choose, k] += model.predict(
                data.loc[choose, cols].astype(np.float32), num_threads=a.threads
            )
    if not np.isin(used, [len(checkpoint), len(checkpoint) // 5]).all():
        raise ValueError("Incomplete fold coverage")
    return data.merge(assign(data, scores / used[:, None]), on=KEYS)


def report(d, a):
    results = d.merge(pd.read_parquet(a.targets), on=KEYS)
    results["delta"] = 1.0e6 * results.remove / 313 / results.nwin
    results = results.query("n<=6 and duration>=.20 and outside<.28")
    for name in ("binary", "matched", "short", "risk"):
        for thr in [0.50, 0.60, 0.70, 0.80]:
            picked = (
                results[results[name] >= thr]
                .sort_values(name, ascending=False)
                .drop_duplicates(["id", "i"])
            )
            t = picked.groupby("id").delta.sum()
            print(
                f"{name} {thr:.2f} {len(picked)} curves in {len(t)} wells, cumulative estimate {t.sum():+.1f}, trim {t.sort_values().iloc[:-5].sum():+.1f} ({(t > 0).sum()}/{(t < 0).sum()})"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--targets", type=Path)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seed", type=int, default=19046)
    p.add_argument("--threads", type=int, default=9)
    a = p.parse_args()
    data = attributes(pd.read_parquet(a.input))
    print(data.shape)
    y = models(data, a) if a.targets else infer(data, a)
    y[
        KEYS
        + [
            "binary",
            "matched",
            "short",
            "risk",
            "i",
            "num",
            "n",
            "duration",
            "outside",
            "mode",
            "excess",
            "sup",
            "field",
            "dup",
            "pos",
            "close",
            "cost",
            "x0",
            "x1",
            "width",
            "fg",
            "pl",
            "pr",
            "assigned",
        ]
    ].to_parquet(a.out, index=False)
    if a.targets:
        report(y, a)
