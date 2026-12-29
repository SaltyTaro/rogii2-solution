"""Estimate the number of sector traces from well-wide stroke statistics.

The group model uses strips of individual windows. A well-wide estimate can
also use consistent differences in pen thickness, dashes and colours.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from lightgbm import LGBMClassifier

import wells as w


def features(image):
    # X is sampled at four-row intervals in normalized strips.
    r, g, b = np.moveaxis(image[:, :, 14:-14].astype(np.int16), -1, 0)
    light = np.maximum(np.maximum(r, g), b)
    dark = np.minimum(np.minimum(r, g), b)
    masks = {
        "red": (r > g + 50) & (r > b + 50),
        "green": (g > r + 50) & (g > b + 50),
        "blue": (b > r + 50) & (b > g + 50),
        "black": light < 75,
        "color": (light - dark) > 50,
        "ink": ((light - dark) > 50) | (light < 75),
        "grid": ((light - dark) < 30) & (light > 90) & (light < 170),
    }
    out = {}

    def stats(k, v):
        out[k + "_mean"] = np.mean(v)
        out[k + "_sd"] = np.std(v)
        for i, z in zip([5, 25, 50, 75, 95], np.percentile(v, [5, 25, 50, 75, 95])):
            out[k + str(i)] = z

    for key, m in masks.items():
        pixels = np.count_nonzero(m, -1)
        runs = np.count_nonzero(m[:, :, :-1] & ~m[:, :, 1:], -1)
        stats(key + "_amount", pixels)
        stats(key + "_local", pixels.reshape(-1, 20).mean(-1))
        stats(key + "_area", pixels.mean(-1))
        stats(key + "_runs", runs)
        stats(key + "_avg_runs", runs.reshape(-1, 20).mean(-1))
        for i in range(1, 5):
            out[key + "_runs" + str(i)] = np.mean(runs >= i)
        stats(key + "_size", pixels.sum(-1) / np.maximum(1, runs.sum(-1)))
        for i in range(1, 9):
            out[key + "_width" + str(i)] = np.mean(m[:, :, :-i] & m[:, :, i:]) / (m.mean() + 1e-4)
        for i in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 21):
            out[key + "_dash" + str(i)] = np.mean((pixels[:, i:] > 0) & (pixels[:, :-i] > 0))
            out[key + "_diff" + str(i)] = np.abs(pixels[:, i:] - pixels[:, :-i]).mean()
    areas = np.array([out[c + "_amount_mean"] for c in ("red", "green", "blue", "black")])
    for i, x in enumerate(areas / np.maximum(1e-4, areas.sum())):
        out["share" + str(i)] = x
    return out


def extract(job):
    folder, tag, key, indices, n = job
    image = np.load(folder / tag / (key + ".npy"), mmap_mode="r")[indices]
    return {"id": key, "tag": tag, "label": n, "windows": len(indices), **features(image)}


def collect(a):
    jobs = []
    for name in ("train", "validation", "test"):
        frame = pd.read_csv(a.folder / (name + ".csv"), dtype={"id": str})
        for (tag, key), s in frame.groupby(["tag", "id"]):
            s = s[s["count"] >= (4 if a.families else 6)]
            if not len(s):
                continue
            n = int(round(s["count"].median()))
            jobs.append((a.folder, tag, key, s.idx.to_numpy(), n))
    with w.fork().Pool(a.jobs) as pool:
        items = []
        for i, row in enumerate(pool.imap(extract, jobs)):
            items.append(row)
            if i % 200 == 0:
                print(f"Read {i + 1} of {len(jobs)} wells", flush=True)
    data = pd.DataFrame(items)
    data.to_csv(a.save, index=False)
    return data


def family(a, d):
    # The log formats with fewer than seven traces look different. Their exact
    # counts vary between sections, hence these classes are kept separate.
    train = d.tag.str.startswith("b") & (d.windows >= 3) & (d.label <= 8)
    idx = np.flatnonzero(train)
    xt = np.flatnonzero(~train)
    X = d.iloc[:, 4:]
    y = d.label.to_numpy()
    score = np.zeros((len(d), 5))
    for seed, clf in [
        (872, ExtraTreesClassifier(n_estimators=240, n_jobs=a.jobs, min_samples_leaf=2, random_state=777)),
        (
            471,
            LGBMClassifier(
                n_estimators=75,
                num_leaves=9,
                learning_rate=0.065,
                reg_lambda=0.5,
                colsample_bytree=0.5,
                min_child_samples=10,
                n_jobs=6,
                verbosity=-1,
                random_state=377,
            ),
        ),
    ]:
        for f, g in StratifiedKFold(5, shuffle=True, random_state=seed).split(idx, y[idx]):
            fit, valid = idx[f], idx[g]
            clf.fit(X.iloc[fit], y[fit])
            assert list(clf.classes_) == [4, 5, 6, 7, 8]
            score[valid] += clf.predict_proba(X.iloc[valid]) * 0.5
            score[xt] += clf.predict_proba(X.iloc[xt]) * 0.1
    out = d[["tag", "id", "label", "windows"]].copy()
    for j in range(4, 9):
        out["p" + str(j)] = score[:, j - 4]
    out.to_csv(a.out, index=False)
    print("Out-of-fold estimates by image type")
    print(pd.crosstab(y[idx], score[idx].argmax(1) + 4).to_string())
    print(
        pd.crosstab(
            y[idx], pd.cut(score[idx, :2].sum(1), [-0.01, 0.1, 0.25, 0.5, 0.75, 0.90, 1.01])
        ).to_string()
    )
    return out


def run(a):
    d = pd.read_csv(a.save, dtype={"id": str}) if a.save.exists() else collect(a)
    if a.families:
        return family(a, d)
    train = d.tag.str.startswith("b") & (d.windows >= 12) & d.label.isin([7, 8])
    X = d.iloc[:, 4:]
    Y = d.label.to_numpy() == 8
    train_idx = np.flatnonzero(train)
    test_idx = np.flatnonzero(~train)
    scores = []
    for seed, model in [
        (411, ExtraTreesClassifier(n_estimators=320, n_jobs=a.jobs, min_samples_leaf=2, random_state=144)),
        (
            127,
            LGBMClassifier(
                n_estimators=115,
                num_leaves=12,
                learning_rate=0.052,
                reg_lambda=0.3,
                colsample_bytree=0.5,
                min_child_samples=12,
                n_jobs=6,
                verbosity=-1,
                random_state=137,
            ),
        ),
    ]:
        s = np.zeros(len(d))
        for f, g in StratifiedKFold(5, shuffle=True, random_state=seed).split(train_idx, Y[train]):
            fit, valid = train_idx[f], train_idx[g]
            model.fit(X.iloc[fit], Y[fit])
            s[valid] = model.predict_proba(X.iloc[valid])[:, 1]
            s[test_idx] += model.predict_proba(X.iloc[test_idx])[:, 1] / 5
        print(f"{type(model).__name__} OOF AUC {roc_auc_score(Y[train], s[train]):.4f}")
        print("Strongest features", X.columns[np.argsort(-model.feature_importances_)[:8]].tolist())
        scores.append(s)
    out = d[["tag", "id", "label", "windows"]].copy()
    out["p8"] = np.mean(scores, axis=0)
    out.to_csv(a.out, index=False)
    print(
        pd.crosstab(
            out.loc[train, "label"],
            pd.cut(out.loc[train, "p8"], np.arange(0.0, 1.01, 0.1), include_lowest=True),
        )
    )
    if a.dev:
        diag = pd.read_csv(a.dev, dtype={"id": str}).groupby("id").agg({"truth": "median", "n": "mean"})
        table = out.join(diag, on="id").dropna()
        table = table[table.truth.isin([7, 8]) & (table.windows >= 12)]
        print("Development AUC", roc_auc_score(table.truth == 8, table.p8))
        print(
            pd.crosstab(
                table.truth, pd.cut(table.p8, [0, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95, 1.0], include_lowest=True)
            ).to_string()
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dev", type=Path)
    parser.add_argument("--families", action="store_true")
    run(parser.parse_args())
