"""Estimate the score change for an individual missing or surplus pen.

Compare a printed interval with its other depths and the spatial evidence
around each path. The folds include two different decodes of each well.
"""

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
BASE = """rows sd width ink high weak count pure pureink purefg sideink novel deficit spare
peer_best peer_margin peer_unique zone_nearby zone_section mean_best mean_benefit mean_cont
mean_both mean_orig mean_twice mean_surrounded max_cont prior_best prior_benefit
zone_pieces mean_precision mean_recall mean_area mean_prev mean_future mean_avoid mean_deep
mean_margin mean_largest mean_growth mean_gap mean_attached mean_lastseen mean_firstseen
std_benefit max_benefit rival_rows rival_start rival_end rival_pure rival_ink
trace_cont prior_margin""".split()
COUNT = """span visible whole mass total current steady amount expected nhere nlower nhigher
vhere vlower vhigher vmean nmean nmean_baseline vmean_baseline expected_baseline
visible_common visible_std whole_common whole_std mass_common mass_std""".split()
CONTEXT = """rows sd width ink high count pure pureink spare peer_best mean_best mean_benefit
mean_both mean_orig mean_cont trace_cont area2_free area5_free area5_unique area11_faint""".split()
AREA = [
    "area" + str(r) + "_" + s
    for r in (2, 5, 11)
    for s in "valid fraction support available free strong faint isolated many need unique left".split()
]
KEEP = "win strength rows ink pure peer_best mean_both mean_surrounded mean_cont span visible visible_common vmean vhigher vlower area2_valid area5_unique area5_free".split()


def read(root, tag, name):
    return pd.read_parquet(root / (tag + name + ".parquet"))


def features(root, tag):
    k = KEYS + ["region"]
    d = read(root, tag, "near").merge(read(root, tag, "pm"), on=k, validate="1:1")
    d = d.sort_values(k).reset_index(drop=True)
    x = d[BASE + COUNT + AREA].copy()
    extra = {
        "source": d.view.clip(upper=2),
        "family": d.family,
        "panel_width": d.xhigh - d.xlow,
        "near_edge": np.minimum(d.mid - d.xlow, d.xhigh - d.mid),
        "within": (d.mid - d.xlow) / (d.xhigh - d.xlow).clip(lower=1.0),
        "left_p": d.p0,
        "right_p": d.p1,
        "filled": d.rows * 1600 / d.span.clip(lower=100),
        "start": d.start,
        "end": d.end,
        "cut": np.maximum(d.start, d.end),
        "margin": np.minimum(d.start, d.end),
        "covered": d.visible - d.current,
        "long": d.whole - d.steady,
        "confidence": d.vpeak,
        "stable": d.npeak,
        "consistent": d.vmean - d.vmean_baseline,
        "change": d.nmean - d.nmean_baseline,
        "delta": d.expected - d.expected_baseline,
        "surplus": d.current - d.vmean,
        "higher": d.steady - d.nmean,
        "density": d.amount - d.expected,
        "usual": d.visible - d.vmean_baseline,
        "wider": d.expected_baseline - d.mass,
        "position": d.ya / d.height.clip(lower=1600),
        "adjacent": np.minimum(d.mean_prev, d.mean_future),
        "conflict": d.mean_both - d.peer_best,
        "hidden": d.mean_best - d.peer_best,
    }
    for prefix in ["visible", "whole", "mass"]:
        cur = d[prefix]
        usual = d[prefix + "_common"]
        extra[prefix + "_relative"] = cur - usual
        extra[prefix + "_shift"] = cur - d[prefix + "_mean"]
        for n in ["", "2"]:
            a = d[prefix + "_before" + n]
            b = d[prefix + "_after" + n]
            extra[prefix + "_low" + n] = np.minimum(a, b) - cur
            extra[prefix + "_high" + n] = np.maximum(a, b) - cur
            extra[prefix + "_avg" + n] = (a + b) * 0.5 - cur
            extra[prefix + "_abs" + n] = np.abs(b - a)
    # Per-track and per-window evidence helps distinguish a single extra
    # pen from a whole panel of faint ink. Compute separately by decoder.
    f = d[CONTEXT]
    for idx, name in [
        ([d.id, d.region, d.view], "track"),
        ([d.id, d.region, d.ya, d.view], "piece"),
    ]:
        grouped = f.groupby(idx, sort=False)
        rel = f - grouped.transform("mean")
        for col in CONTEXT:
            extra[name + "_" + col] = rel[col]
    # Use only image and tracking measurements here. Outputs of the
    # December 20 agreement classifier are reserved for diagnostics.
    m = d[KEYS + KEEP].copy()
    m["which"] = tag
    x = pd.concat([x, pd.DataFrame(extra)], axis=1).astype(np.float32)
    if np.isinf(x.values).any() or x.columns.duplicated().any():
        raise ValueError("Invalid feature table")
    return m, x


def fit(a, frames):
    pieces = []
    labels = []
    ids = []
    for tag, (m, x) in frames.items():
        ref = read(a.root, tag, "balance")
        ix = m[KEYS].assign(ix=np.arange(len(m))).merge(ref, on=KEYS, validate="1:1")
        den = (ix.n_p + ix.n_g) * 0.5
        # Normalize each gain by the approximate cost of a missed or extra stroke.
        value = 2 * ix.delta * (den + np.where(ix.view > 0, 0.5, -0.5))
        target = pd.DataFrame(dict(change=value.clip(-1, 1), size=den, windows=ix.nwin))
        pieces.append(x.iloc[ix.ix])
        ids.append(ix.id)
        labels.append(target)
    x = pd.concat(pieces, ignore_index=True)
    y = pd.concat(labels, ignore_index=True)
    id_col = pd.concat(ids, ignore_index=True)
    roster = w.roster(w.truth().index)
    well = roster[~roster.reserved]
    if not id_col.isin(well.index).all() or len(well) != 313:
        raise ValueError("Ineligible training IDs")
    print(len(y), len(x.columns), "features", id_col.nunique(), "eligible wells")
    started = time.monotonic()
    bank = []
    for rep in range(a.repeats):
        cv = StratifiedKFold(5, shuffle=True, random_state=a.seed + rep)
        for i, (train, held) in enumerate(cv.split(well, well["mode"])):
            tr = well.index[train]
            use = id_col.isin(tr).values
            scores = []
            for task in range(3):
                cols = list(x)
                if task == 1:
                    cols = [
                        k
                        for k in cols
                        if not k.startswith(
                            ("track_", "piece_", "area11", "rival_", "max_")
                        )
                        and k
                        not in [
                            "panel_width",
                            "within",
                            "family",
                            "position",
                            "left_p",
                            "right_p",
                        ]
                    ]
                if task == 2:
                    cols = [
                        k
                        for k in cols
                        if not k.startswith(
                            (
                                "area5_",
                                "area2_",
                                "piece_",
                                "visible_",
                                "whole_",
                                "mass_",
                            )
                        )
                    ]
                positive = y.change > 0
                if task == 0:
                    objective = "binary"
                    target = positive.astype(float)
                    weight = y.change.abs().clip(lower=0.001)
                else:
                    objective = "cross_entropy" if task == 1 else "regression"
                    target = 0.5 + y.change * 0.5
                    weight = np.ones(len(x))
                weight = weight * (5.0 / y["size"].clip(2, 16)) ** 0.3
                weight *= (20.0 / y.windows.clip(7, 55)) ** [0.1, 0.45, 0.2][task]
                # Multiple raw hypotheses on a window describe the same ink.
                weight *= np.where(x.source == 0, 1.0, 0.54)
                spec = dict(
                    objective=objective,
                    verbosity=-1,
                    seed=a.seed + rep * 29 + i * 3 + task,
                    max_depth=7,
                    num_leaves=[12, 18, 14][task],
                    learning_rate=0.045,
                    feature_fraction=0.57,
                    bagging_fraction=0.78,
                    bagging_freq=3,
                    max_bin=63,
                    lambda_l2=3.0,
                    min_data_in_leaf=[64, 88, 78][task],
                    deterministic=True,
                    num_threads=a.threads,
                    force_col_wise=True,
                )
                dataset = lgb.Dataset(
                    x.loc[use, cols], label=target[use], weight=weight[use]
                )
                model = lgb.train(spec, dataset, num_boost_round=[172, 174, 155][task])
                scores.append((cols, model.model_to_string()))
            bank.append((list(tr), list(well.index[held]), scores))
            print(len(bank), "folds", round(time.monotonic() - started, 1), "s")
    with a.model.open("xb") as f:
        pickle.dump(bank, f)
    return bank


def score(a, m, x, bank):
    votes = np.zeros(len(m), int)
    pred = np.zeros((len(m), 3))
    for tr, held, configs in bank:
        use = ~m.id.isin(tr)
        if set(tr) & set(held) or (a.test and not use.all()):
            raise ValueError("Unexpected training overlap")
        for j, (cols, model) in enumerate(configs):
            net = lgb.Booster(model_str=model)
            pred[use, j] += net.predict(x.loc[use, cols], num_threads=a.threads)
        votes[use] += 1
    if not np.isin(votes, [len(bank) // 5, len(bank)]).all():
        raise ValueError("Unexpected fold coverage")
    result = m.copy()
    result[["chance", "stable", "reg"]] = pred / votes[:, None]
    result["value"] = 0.45 * result.chance + 0.33 * result.stable + 0.22 * result.reg
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("tags", nargs="+")
    p.add_argument("--fit", action="store_true")
    p.add_argument("--test", action="store_true")
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--seed", type=int, default=200353)
    p.add_argument("--repeats", type=int, default=2)
    a = p.parse_args()
    if a.fit and a.test:
        p.error("No fitting on test")
    frames = {tag: features(a.root, tag) for tag in a.tags}
    if a.fit:
        models = fit(a, frames)
    else:
        with a.model.open("rb") as f:
            models = pickle.load(f)
    results = [score(a, m, x, models) for m, x in frames.values()]
    pd.concat(results, ignore_index=True).to_parquet(a.out, index=False)


if __name__ == "__main__":
    main()
