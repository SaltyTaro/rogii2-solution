"""Apply the set-aware add / withdraw models (experiments/setmodels/residual.py, withdraw.py) to the test set (VM).

  python experiments/setsel_test.py prep                 # b12 dup_pairs.parquet for a new pool (before residual.py)
  python experiments/setsel_test.py sens                 # b12: add-threshold sensitivity (0.3 / 0.4 / 0.5)
  python experiments/setsel_test.py check [--split-out NAME]   # b12 rebuild from the OOF decisions
  python experiments/setsel_test.py test --out NAME      # test submission

Test inputs: subs/v4-pool4c-cnn (raw 4-source pool + pieces_test with cnn_q, pairs_test), subs/v4p4cnn (selector
output: thr 0.55, P(dup) 0.6) and subs/v4p4cnn-ref6 (refined). Another pool: set SETSEL_POOL / SEL / REF / TAG / THR /
DTHR (see setmodels/residual.py) and SETSEL_TEST_SEL / SETSEL_TEST_REF (the test selector output and its refinement), as
pipeline/post_v7c.sh does. Steps:
  1. test q-hat and P(duplicate) exactly as selector.py apply computes them (same fits), saved as
     subs/v4-pool4c-cnn/selector_test_q.parquet and dup_pairs.parquet (the file name survivor_features reads)
  2. survivor features (residual.survivor_features, unchanged) on b12 and test
  3. add model: residual.py's targets (delta of the Hungarian numerator), fit on ALL b12 training rows, predict the
     test pieces the selector rejected, add per window those >= 0.4 that no added piece suppresses (P(dup) >= 0.6)
  4. withdraw model: withdraw.py's targets (numerator loss), fit on all b12 kept rows, drop at most one kept piece per
     window if its predicted loss < 0.4
  5. rebuild: pool curve -> refined curve map (verified against subs/v4p4cnn exactly, as withdraw.map_well), cut the
     withdrawn windows from the refined curves, append the added raw pieces (cut to their windows), cap 300 curves
     (lowest-scored additions go first), check every row with the metric's parser.
"""
import argparse
import json
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "setmodels"))
sys.path.insert(0, str(HERE.parent / "pipeline"))
import residual as A  # noqa: E402
import withdraw as Wd  # noqa: E402
import selector as S  # noqa: E402
import slotpack as SP  # noqa: E402

R = A.R
M = R.M
DATA = A.DATA
# SETSEL_TEST_POOL: a test pool built from other decodes than the b12 pool the models are fitted on (pool14x_rest.sh)
TEST_POOL = DATA / "subs" / os.environ.get("SETSEL_TEST_POOL", A.POOL_NAME)
TEST_SEL = os.environ.get("SETSEL_TEST_SEL", "v4p4cnn")         # selector.py apply's test output
TEST_REF = os.environ.get("SETSEL_TEST_REF", "v4p4cnn-ref6")    # the same, refined
KEY = A.KEY
JOB = {}


def test_scores():
    """selector.py apply's q-hat and P(dup) for the test pieces (same training data and models)."""
    out_q, out_d = TEST_POOL / "selector_test_q.parquet", TEST_POOL / "dup_pairs.parquet"
    if out_q.exists() and out_d.exists():
        return pd.read_parquet(out_q).q.values, pd.read_parquet(out_d)
    sets, tr, ql, pr, tag = S.load_sets([A.POOL_NAME])
    te = pd.read_parquet(TEST_POOL / "pieces_test.parquet").reset_index(drop=True)
    cols = S.feat_cols(tr)
    T, lab = S.targets(tr)
    y, reg = T["q"]
    ww = S.well_w(tr, lab)                    # SEL_WT: the same training weights as selector.py cv / apply
    wr = S.row_w(tr.id.values, ww)
    q_te = S.predict(S.fit_w(S.gbm(reg), tr[cols].values[lab], y[lab], None if wr is None else wr[lab]),
                     te[cols].values, reg)
    oofq = pd.read_parquet(f"{sets[0]['root']}/selector_oof{tag}.parquet")
    tr["qh"], te["qh"] = oofq.q.values, q_te
    x = S.pair_frame(tr, pr)
    valid, yd = S.dup_labels(x, ql)
    xt = S.pair_frame(te, pd.read_parquet(TEST_POOL / "pairs_test.parquet"))
    pc = S.pair_feats(x)
    wx = S.row_w(x.id.values, ww)
    p = S.predict(S.fit_w(S.gbm(), x[pc].values[valid], yd[valid], None if wx is None else wx[valid]),
                  xt[pc].values, False)
    pd.DataFrame({"q": q_te}).to_parquet(out_q)
    d = pd.DataFrame({"id": xt.id.values, "ya": xt.ya.values.astype(np.int64), "i": xt.i.values.astype(np.int64),
                      "j": xt.j.values.astype(np.int64), "p": p, "s": xt.s.values})
    d.to_parquet(out_d)
    return q_te, d


def b12_frames():
    """b12 training frame with survivor features, the add targets (delta) and the withdraw targets (loss)."""
    with (A.OUT / "matrices.pkl").open("rb") as f:
        A.JOB["matrices"] = pickle.load(f)
    windows, targets = A.make_targets()
    df = pd.read_parquet(A.POOL / "pieces_b12.parquet").reset_index(drop=True)
    df["qh"] = pd.read_parquet(A.POOL / "selector_oof.parquet").q.to_numpy()
    df, suppressed = A.survivor_features(df)
    df = df.merge(targets, on=KEY, how="left", validate="one_to_one")
    return df, windows, targets, suppressed


def add_weights(df, windows):
    nwin = windows.assign(nwin=windows.groupby("id").ya.transform("size")).set_index(["id", "ya"]).nwin
    return df.join(nwin, on=["id", "ya"]).nwin.fillna(1).to_numpy()


def add_model():
    return HistGradientBoostingRegressor(**A.gbm_kw(11))


def cmd_sens(a):
    """Add threshold sensitivity on b12 (OOF, matrix-based scores as residual.learn reports them)."""
    df, windows, targets, suppressed = b12_frames()
    real = A.additional_curves
    res = {}
    for thr in (0.3, 0.4, 0.5):
        A.additional_curves = lambda g, b, t=thr: [c for c in _pick(g, b, t)]
        learned, _ = A.learn(targets, windows)
        w = pd.concat((windows, learned), axis=1)
        per = w.groupby("id")[["base", "oof_multi"]].mean()
        crops = pd.read_csv(DATA / "kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")
        g = per.groupby(crops["mode"].reindex(per.index).values).mean()
        mix = A.MIX.reindex(g.index) / A.MIX.reindex(g.index).sum()
        res[thr] = (per.base.mean(), per.oof_multi.mean(), (g.base * mix).sum(), (g.oof_multi * mix).sum())
        print(f"add thr {thr}: b12 {res[thr][0]:.5f} -> {res[thr][1]:.5f}, test mix {res[thr][2]:.5f} -> {res[thr][3]:.5f}",
              flush=True)
    A.additional_curves = real


def _pick(group, blocked, thr):
    chosen = []
    for cid, pred in group[["curve", "pred"]].itertuples(index=False, name=None):
        if pred < thr:
            break
        if set(chosen).isdisjoint(blocked.get(cid, ())):
            chosen.append(cid)
    return chosen


def withdraw_targets(features):
    """withdraw.py's per kept piece numerator loss on b12 (its map_well, unchanged)."""
    Wd.JOB["matrix"] = A.JOB["matrices"]
    by_curve = features[~features.kept].groupby(["id", "curve"]).ya.agg(set)
    Wd.JOB["rejected"] = {w: f.droplevel("id").to_dict() for w, f in by_curve.groupby(level="id")}

    def read(tag):
        return pd.read_csv(A.EVAL / tag / "submission.csv.zip", dtype={"id": str}).set_index("id").curves
    raw, sel, refined = map(read, [A.POOL_NAME, A.SEL_NAME, A.REF_NAME])
    zones = pd.read_csv(DATA / "train_curves_b12.csv", usecols=["id", "zone"], dtype={"id": str}).set_index("id")
    Wd.JOB["sources"] = {w: (raw[w], sel[w], refined[w], M._parse_zone(z)) for w, z in zones.zone.items()}
    with Pool(48) as pool:
        maps = list(pool.imap_unordered(Wd.map_well, zones.index))
    return pd.DataFrame([r for _, _, rows in maps for r in rows], columns=KEY + ["row", "refined_id", "loss"])


def test_map(wid):
    """Pool curve id -> refined curve index for one test well (withdraw.map_well's reconstruction, verified)."""
    raw, selected, refined = JOB["src"][wid]
    rejected = JOB["rejected"].get(wid, {})
    parts = R.parse(raw)
    retained = [(i, R.cut(p, rejected[i]) if i in rejected else p) for i, p in enumerate(parts)]
    retained = [(i, p) for i, p in retained if p]
    if len(retained) > M.MAX_CURVES:
        retained.sort(key=lambda item: -(sum(map(len, item[1])) + len(item[1]) - 1))
        retained = retained[:M.MAX_CURVES]
    ok = json.loads(R.to_cell([p for _, p in retained])) == json.loads(selected)
    retained = [(i, p) for i, p in retained if any(np.ptp(q[:, 1]) >= 1 for q in p)]
    n_ref = len(json.loads(refined)) if isinstance(refined, str) else 0
    ok = ok and n_ref == len(retained)
    return wid, ok, [i for i, _ in retained]


def build_well(wid):
    refined, raw = JOB["cells"][wid]
    drops = JOB["drops"].get(wid, {})          # refined index -> windows to cut
    adds = JOB["adds"].get(wid)                # frame: curve, ya, pred
    curves = R.parse(refined)
    curves = [R.cut(c, drops[i]) if i in drops else c for i, c in enumerate(curves)]
    curves = [c for c in curves if c]
    extras = []
    if adds is not None and len(adds):
        pieces = R.parse(raw)
        for cid, g in adds.groupby("curve"):
            parts = pieces[cid]
            start = int(min(p[:, 1].min() for p in parts) // R.W) * R.W
            stop = int(max(p[:, 1].max() for p in parts) // R.W) * R.W
            extra = R.cut(parts, set(range(start, stop + R.W, R.W)).difference(g.ya))
            if extra:
                extras.append((float(g.pred.max()), extra))
    room = M.MAX_CURVES - len(curves)
    extras.sort(key=lambda t: -t[0])
    if SP.PACK:   # no cap: every addition is written, and a merged cell over 300 curves is slot-packed
        capped = 0
        kept_extras = [e for _, e in extras]
        cell = SP.fit_cell(R.to_cell(curves + kept_extras))
    else:
        capped = max(0, len(extras) - max(room, 0))
        kept_extras = [e for _, e in extras[:max(room, 0)]]
        cell = R.to_cell(curves + kept_extras)
    M._parse_curves(cell, M.ParticipantVisibleError, f"well {wid}")
    return wid, cell, len(extras), capped, R.to_cell(curves), R.to_cell(kept_extras)


def test_pieces(q_te):
    te = pd.read_parquet(TEST_POOL / "pieces_test.parquet").reset_index(drop=True)
    te["qh"] = q_te
    pool_dir = A.POOL
    try:
        A.POOL = TEST_POOL                   # survivor_features reads POOL / dup_pairs.parquet
        return A.survivor_features(te)
    finally:
        A.POOL = pool_dir


def test_decisions(te, sup_te):
    """Replay the original set models, including addition confidences used for ordering and the cap."""
    df, windows, targets, _ = b12_frames()
    wt = add_weights(df, windows)
    cols = [c for c in df if c not in {*KEY, "label", "delta", "kept", "q", "paired"}]
    missing = set(cols) - set(te.columns)
    assert not missing, missing
    # 3. add model
    tr = (df.delta.notna() & ~df.kept).to_numpy() & A.not_dropped(df.id)
    w = 1 / wt[tr]
    m = add_model().fit(df.loc[tr, cols], df.delta.to_numpy()[tr], sample_weight=w / w.mean())
    cand = te[~te.kept].copy()
    cand["pred"] = m.predict(cand[cols])
    picks = []
    for key, g in cand.sort_values("pred", ascending=False).groupby(["id", "ya"]):
        for c in _pick(g, sup_te.get(key, {}), 0.4):
            picks.append((key[0], key[1], c))
    adds = pd.DataFrame(picks, columns=["id", "ya", "curve"]).merge(cand[KEY + ["pred"]], on=KEY)
    print(f"additions: {len(adds)} pieces in {adds[['id', 'ya']].drop_duplicates().shape[0]} windows "
          f"(test windows with pieces {te[['id', 'ya']].drop_duplicates().shape[0]})", flush=True)
    # 4. withdraw model
    wtg = withdraw_targets(df)
    dfw = df.merge(wtg, on=KEY, how="left", validate="one_to_one")
    cols_w = [c for c in dfw if c not in {*KEY, "label", "q", "paired", "kept", "delta", "row", "refined_id", "loss"}]
    valid = (dfw.loss.notna() & dfw.kept).to_numpy() & A.not_dropped(dfw.id)
    nwin = pd.Series({w_: len(v) for w_, v in A.JOB["matrices"].items()})
    ww = 1. / dfw.id[valid].map(nwin).to_numpy()
    mw = HistGradientBoostingRegressor(**A.gbm_kw(13)).fit(dfw.loc[valid, cols_w], dfw.loss[valid],
                                                          sample_weight=ww / ww.mean())
    kept = te[te.kept].copy()
    kept["drop_score"] = mw.predict(kept[cols_w])
    wd = kept[kept.drop_score < .4].sort_values("drop_score").drop_duplicates(["id", "ya"])
    print(f"withdrawals: {len(wd)} kept pieces (of {len(kept)})", flush=True)
    return wd[KEY].copy(), adds


def cmd_test(a):
    q_te, dp_te = test_scores()
    print(f"test q-hat and P(dup) ready: {len(q_te)} pieces, {len(dp_te)} pairs", flush=True)
    te, sup_te = test_pieces(q_te)
    wd, adds = test_decisions(te, sup_te)
    # 5. rebuild
    sub = lambda p: pd.read_csv(p, dtype={"id": str}).set_index("id").curves  # noqa: E731
    out, info = rebuild(sub(TEST_POOL / "submission.csv.zip"), sub(DATA / "subs" / TEST_SEL / "submission.csv.zip"),
                        sub(DATA / "subs" / TEST_REF / "submission.csv.zip"), te, wd[KEY], adds)
    d = DATA / "subs" / a.out
    d.mkdir(exist_ok=True)
    if a.save_decisions:
        for filename, frame in (("parent_withdrawals", wd), ("parent_additions", adds)):
            with (d / f"{filename}.parquet").open("xb") as stream:
                frame.to_parquet(stream, index=False)
    out[["curves"]].reset_index().to_csv(d / "submission.csv.zip", index=False,
                                         compression={"method": "zip", "archive_name": "submission.csv"})
    for part in ("fixed", "extras"):
        dp = DATA / "subs" / f"{a.out}-{part}"
        dp.mkdir(exist_ok=True)
        out[[part]].rename(columns={part: "curves"}).reset_index().to_csv(
            dp / "submission.csv.zip", index=False, compression={"method": "zip", "archive_name": "submission.csv"})
    print(f"wrote {d}/submission.csv.zip (+ -fixed, -extras): {info}")


def rebuild(raw, sel, ref, pieces, wd_keys, adds):
    """Refined output - withdrawn windows + added raw pieces, per well (see module doc). pieces: frame with kept."""
    by_curve = pieces[~pieces.kept].groupby(["id", "curve"]).ya.agg(set)
    JOB["rejected"] = {w_: f.droplevel("id").to_dict() for w_, f in by_curve.groupby(level="id")}
    JOB["src"] = {w_: (raw[w_], sel[w_], ref[w_]) for w_ in ref.index}
    with Pool(48) as pool:
        maps = list(pool.imap_unordered(test_map, ref.index))
    bad = [w_ for w_, ok, _ in maps if not ok]
    pos = {w_: {pid: k for k, pid in enumerate(ids)} for w_, ok, ids in maps if ok}
    drops, n_drop = {}, 0
    for w_, ya, c in wd_keys[KEY].itertuples(index=False):
        if w_ in pos and c in pos[w_]:
            drops.setdefault(w_, {}).setdefault(pos[w_][c], set()).add(int(ya))
            n_drop += 1
    JOB["drops"] = drops
    JOB["adds"] = {w_: g for w_, g in adds.groupby("id") if w_ in pos}   # wells whose map failed stay unchanged
    JOB["cells"] = {w_: (ref[w_], raw[w_]) for w_ in ref.index}
    with Pool(48) as pool:
        res = list(pool.imap_unordered(build_well, ref.index))
    out = pd.DataFrame(res, columns=["id", "curves", "n_add", "capped", "fixed", "extras"]).set_index("id").reindex(ref.index)
    info = (f"map verified {len(maps) - len(bad)}/{len(maps)} wells; withdrawn pieces applied {n_drop}/{len(wd_keys)} "
            f"in {len(drops)} wells; added curves {int(out.n_add.sum())}, capped {int(out.capped.sum())}")
    return out, info


def cmd_prep(a):
    """eval/POOL/dup_pairs.parquet: ordered pairs with selector.py cv's OOF P(dup), as stage2.py writes it."""
    import stage2
    sets, df, _, pr, tag = S.load_sets([A.POOL_NAME])
    root = sets[0]["root"]
    df["qh"] = pd.read_parquet(f"{root}/selector_oof{tag}.parquet").q.values
    d = stage2.dup_pairs(df, pr, f"{root}/selector_dup_oof{tag}.parquet", f"{root}/dup_pairs.parquet")
    print(f"{root}/dup_pairs.parquet: {len(d)} pairs, P(dup) >= {A.DTHR}: {(d.p >= A.DTHR).mean():.3f}")


def cmd_check(a):
    """Run rebuild() on b12 with the saved OOF decisions; for the default pool it must reproduce eval/stage_withdraw
    (0.82942)."""
    df, _, _, _ = b12_frames()
    sub = lambda t: pd.read_csv(A.EVAL / t / "submission.csv.zip", dtype={"id": str}).set_index("id").curves  # noqa: E731
    wd = pd.read_parquet(Wd.OUT / "oof_withdrawals.parquet")
    adds = pd.read_parquet(A.OUT / "oof_additions.parquet").assign(pred=1.0)
    out, info = rebuild(sub(A.POOL_NAME), sub(A.SEL_NAME), sub(A.REF_NAME), df, wd, adds)
    print(info)
    if a.split_out:   # fixed part and added part as separate eval dirs, for refine.py on the additions only
        for part in ("fixed", "extras"):
            d = A.EVAL / f"{a.split_out}-{part}"
            d.mkdir(exist_ok=True)
            out[[part]].rename(columns={part: "curves"}).reset_index().to_csv(
                d / "submission.csv.zip", index=False, compression={"method": "zip", "archive_name": "submission.csv"})
    sol = pd.read_csv(DATA / "train_curves_b12.csv", dtype={"id": str})
    sol["Usage"] = "Public"
    mine = M.score(sol, out[["curves"]].reset_index(), "id")
    ref = M.score(sol, pd.read_csv(Wd.OUT / "submission.csv.zip", dtype={"id": str}), "id")
    print(f"rebuild on b12 with the OOF decisions: {mine:.5f}  (withdraw.py's saved output {ref:.5f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "sens", "test", "check"])
    ap.add_argument("--out", default="v4p4cnn-ref6-setsel")
    ap.add_argument("--split-out", help="check: also write eval/<this>-fixed and -extras")
    ap.add_argument("--save-decisions", action="store_true", help="test: also save exact pool IDs and addition scores")
    a = ap.parse_args()
    {"prep": cmd_prep, "sens": cmd_sens, "test": cmd_test, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
