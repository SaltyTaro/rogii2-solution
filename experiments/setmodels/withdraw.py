"""Held-out well test of withdrawing one low marginal-value incumbent per window.

Use after residual.py. Outcomes for adding and withdrawing pieces are evaluated
on the frozen refined incumbent, both separately and together. The row map from
the raw pool to the refined output is verified against the saved pre-refine CSV.
"""
import argparse
import json
import pickle
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

import residual as A

R = A.R
RES = A.OUT                                   # residual.py's outputs (main re-points A.OUT at OUT for A.report)
OUT = A.EVAL / f"stage_withdraw{A.TAG}"
JOB = {}


def serialize_well(wid):
    cells, drops, gt, zone = JOB["save"][wid]
    if drops:
        curves = R.parse(cells)
        cells = R.to_cell([R.cut(curve, drops[i]) if i in drops else curve for i, curve in enumerate(curves)])
    R.M._parse_curves(cells, R.M.ParticipantVisibleError, "OOF edits")
    scores = R.M._native_well(gt, cells, R.M._parse_zone(zone), R.W)
    assert scores is not None
    return wid, cells, np.mean([r[0] for r in scores[0]])


def serialize():
    decisions = pd.read_parquet(OUT / "oof_withdrawals.parquet").query("refined_id >= 0")
    sets = decisions.groupby(["id", "refined_id"]).ya.agg(set)
    drop = {w: xs.droplevel("id").to_dict() for w, xs in sets.groupby(level="id")}
    extra = pd.read_csv(RES / "submission.csv.zip", dtype={"id": str}).set_index("id")
    sol = pd.read_csv(A.DATA / "train_curves_b12.csv", dtype={"id": str}).set_index("id")
    JOB["save"] = {w: (extra.curves[w], drop.get(w, {}), r.curves, r.zone) for w, r in sol.iterrows()}
    with Pool(12) as pool:
        result = list(pool.imap_unordered(serialize_well, sol.index))
    out = pd.DataFrame(result, columns=["id", "curves", "serialized"]).set_index("id").sort_index()
    out[["curves"]].to_csv(OUT / "submission.csv.zip", compression={"method": "zip", "archive_name": "submission.csv"})
    per = pd.read_parquet(OUT / "wells.parquet")[["base", "both", "mode"]].join(out.serialized)
    per.to_parquet(OUT / "serialized_wells.parquet")
    group = per.drop(columns="mode").groupby(per["mode"]).mean()
    mix = A.MIX / A.MIX.sum()
    print("b12 serialized", per.drop(columns="mode").mean().round(6).to_dict())
    print("weighted serialized", group.mul(mix, axis=0).sum().round(6).to_dict())
    print(group.round(5).to_string())


def map_well(wid):
    raw, selected, refined, zone = JOB["sources"][wid]
    rejected = JOB["rejected"].get(wid, {})
    parts = R.parse(raw)
    retained = [(i, R.cut(p, rejected[i]) if i in rejected else p) for i, p in enumerate(parts)]
    retained = [(i, p) for i, p in retained if p]
    if len(retained) > R.M.MAX_CURVES:
        retained.sort(key=lambda item: -(sum(map(len, item[1])) + len(item[1]) - 1))
        retained = retained[:R.M.MAX_CURVES]
    if json.loads(R.to_cell([p for _, p in retained])) != json.loads(selected):
        raise ValueError("Reconstructed kept curve indices disagree with the saved selector")
    retained = [(i, p) for i, p in retained if any(np.ptp(q[:, 1]) >= 1 for q in p)]
    refined = R.parse(refined)
    assert len(refined) == len(retained)
    pool_ids = np.array([i for i, _ in retained], int)
    prepared = R.M._Parts(refined)
    targets = []
    for ya, (fixed, _) in JOB["matrix"][wid].items():
        z = zone.copy()
        z[:, 1] = np.maximum(z[:, 1], ya)
        z[:, 3] = np.minimum(z[:, 3], ya + R.W)
        z = z[z[:, 3] > z[:, 1]]
        ids = np.flatnonzero((prepared.ymax >= z[:, 1].min()) & (prepared.ymin <= z[:, 3].max()))
        ids = [i for i in ids if R.M._prepare_sampled([prepared.curves[i]], z) is not None]
        assert len(ids) == len(fixed)
        total = A.numerator(fixed)
        for j, refined_id in enumerate(ids):
            loss = total - A.numerator(np.delete(fixed, j, axis=0))
            targets.append((wid, ya, pool_ids[refined_id], j, refined_id, loss))
    return wid, list(pool_ids), targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serialize-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.serialize_only:
        serialize()
        return
    with (RES / "matrices.pkl").open("rb") as stream:
        matrix = JOB["matrix"] = pickle.load(stream)
    features = pd.read_parquet(A.POOL / "pieces_b12.parquet")
    features["qh"] = pd.read_parquet(A.POOL / "selector_oof.parquet").q.to_numpy()
    features, _ = A.survivor_features(features)
    by_curve = features[~features.kept].groupby(["id", "curve"]).ya.agg(set)
    JOB["rejected"] = {w: f.droplevel("id").to_dict() for w, f in by_curve.groupby(level="id")}
    def read(tag):
        return pd.read_csv(A.EVAL / tag / "submission.csv.zip", dtype={"id": str}).set_index("id").curves
    raw, sel, refined = map(read, [A.POOL_NAME, A.SEL_NAME, A.REF_NAME])
    zones = pd.read_csv(A.DATA / "train_curves_b12.csv", usecols=["id", "zone"], dtype={"id": str}).set_index("id")
    JOB["sources"] = {w: (raw[w], sel[w], refined[w], R.M._parse_zone(z)) for w, z in zones.zone.items()}
    with Pool(12) as pool:
        maps = list(pool.imap_unordered(map_well, zones.index))
    targets = pd.DataFrame([r for _, _, rows in maps for r in rows], columns=A.KEY + ["row", "refined_id", "loss"])
    cols = [c for c in features if c not in {*A.KEY, "label", "q", "paired", "kept"}]
    df = features.merge(targets, on=A.KEY, how="left", validate="one_to_one")
    valid = df.loss.notna() & df.kept & A.not_dropped(df.id)
    df["drop_score"] = 1.
    window_counts = pd.Series({w: len(well) for w, well in matrix.items()})
    for tr, va in GroupKFold(5).split(df, groups=df.id):
        tr = tr[valid.to_numpy()[tr]]
        va = va[df.kept.to_numpy()[va]]
        wt = 1. / df.id.iloc[tr].map(window_counts).to_numpy()
        reg = HistGradientBoostingRegressor(**A.gbm_kw(13))
        reg.fit(df.loc[tr, cols], df.loss.iloc[tr], sample_weight=wt / wt.mean())
        df.loc[va, "drop_score"] = reg.predict(df.loc[va, cols])
    choices = df[df.kept & (df.drop_score < .4)].sort_values("drop_score").drop_duplicates(["id", "ya"])
    chosen = choices.set_index(["id", "ya"]).row.to_dict()
    # Also retain selections outside the hidden zone, where the score effect is zero.
    maps = {w: {pool_id: i for i, pool_id in enumerate(pool_ids)} for w, pool_ids, _ in maps}
    choices = choices[A.KEY].copy()
    choices["refined_id"] = [maps[w].get(c, -1) for w, c in zip(choices.id, choices.curve)]
    choices.to_parquet(OUT / "oof_withdrawals.parquet", index=False)
    additions = pd.read_parquet(RES / "oof_additions.parquet").groupby(["id", "ya"]).curve.agg(set)
    labels = pd.read_parquet(A.POOL / "qlab_b12.parquet").sort_values("curve").groupby(["id", "ya"]).curve.agg(list)
    stats = []
    for w, well in matrix.items():
        for ya, (fixed, pooled) in well.items():
            k = w, ya
            idx = chosen.get(k, np.nan)
            kept = np.delete(fixed, int(idx), axis=0) if np.isfinite(idx) else fixed
            ids = additions.get(k, set())
            extra = pooled[[i for i, cid in enumerate(labels.get(k, [])) if cid in ids]]
            def score(f):
                return 2 * A.numerator(f) / sum(f.shape)
            stats.append(dict(id=w, ya=ya, base=score(fixed), withdraw=score(kept),
                              add=score(np.vstack((fixed, extra))), both=score(np.vstack((kept, extra)))))
    summary = pd.DataFrame(stats)
    A.OUT = OUT
    A.report(summary)
    serialize()


if __name__ == "__main__":
    main()
