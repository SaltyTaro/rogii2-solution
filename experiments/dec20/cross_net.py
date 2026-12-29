"""Calibrate proposed scale changes against the value of a single change per window."""

import argparse
from pathlib import Path
import pickle
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

import wells as w

KEYS = "id event ya y l r slot yl yr".split()
SCORES = ["value", "cal", "sign"]
CORE = """joint strength sidehigh sideweak directed gapmass edgedif tiltfit anglegap excess relief
    linep linemin risk u_turn u_approach u_travel u_amplitude u_movement u_coverage u_partial u_spread
    u_inside u_outer u_probability u_lineink u_lineavg u_strong u_on
    n_dist n_along n_above n_below n_at n_points n_past n_tilt n_trend n_near n_outside
    f_dist f_along f_at f_tilt f_trend f_near n_wide f_wide overshoot
    n_heat f_heat n_heatmass f_heatmass n_reach f_reach n_over f_over
    flanks other flankmean tilted slope updown contrast
    forward back forwardouter backouter predict massfit
    old_p old_J old_rim best_prior prevlink agrees distance already
    rival rival_ink rival_pen competing adjusted relative page
    fresh freshcenter n_fresh f_fresh n_freshmass f_freshmass n_freshoutside f_freshoutside
    freshfit error distance_fresh same_mass relfresh""".split()


def rank_alternatives(d):
    """Evidence that another scale or pen accounts better for the same row."""
    n = len(d)
    rivals = np.zeros((n, 4))
    s = d[["l", "r", "y", "slot", "joint", "n_dist", "predict", "fresh"]].to_numpy()
    for ix in d.groupby(["id", "ya"], sort=False).indices.values():
        if len(ix) < 2:
            continue
        a = s[ix]
        x, y = np.nonzero(np.abs(a[:, None, 2] - a[None, :, 2]) < 7.0)
        same = a[x, 3] == a[y, 3]
        area = np.minimum(a[x, 1], a[y, 1]) - np.maximum(a[x, 0], a[y, 0])
        include = (x != y) & (same | (area > 0.64 * (a[x, 1] - a[x, 0])))
        u, v = ix[x[include]], ix[y[include]]
        same = same[include]
        np.maximum.at(rivals[:, 0], u, s[v, 6])
        np.maximum.at(rivals[:, 1], u, s[v, 4] * same)
        np.maximum.at(rivals[:, 2], u, s[v, 7] * (~same))
        np.add.at(rivals[:, 3], u, 1)
    return rivals


def features(root, test, skip):
    suf = "_t" if test else ""

    def load(name):
        return pd.read_parquet(root / (name + suf + ".parquet"))

    raw = load("detail").merge(load("edge"), on="event", validate="1:1")
    d = raw[
        (raw.linep > 0.42)
        & (raw.pw > 0.42)
        & (raw.pc > 0.42)
        & (raw.risk < 0.52)
        & (raw.joint > 0.22)
    ].reset_index(drop=True)
    if not skip:
        fresh = load("fresh")
        d = d.merge(fresh, on="event", validate="1:1")
        if len(d) != len(fresh):
            raise ValueError("Some features did not align")
    else:
        for k in ("fresh", "freshcenter", "freshLshift", "freshRshift"):
            d[k] = 0.0
    d = d.rename(columns=lambda x: x.replace("path_", "u_"))
    near = d.xL_dist <= d.xR_dist
    fields = {}

    def oriented(k, left, right):
        fields["n_" + k] = np.where(near, left, right)
        fields["f_" + k] = np.where(near, right, left)

    for col in d.columns:
        if col.startswith("xL_"):
            oriented(col[3:], d[col], d["xR_" + col[3:]])
    for key, left, right in [
        ("wide", "u_wleft", "u_wright"),
        ("p", "pl", "pr"),
        ("j", "jl", "jr"),
        ("old", "old_PL", "old_PR"),
    ]:
        oriented(key, d[left], d[right])
    for tag in ("", "over", "reach", "fresh"):
        for suffix in (
            ["", "mass", "outer"]
            if tag != "fresh"
            else ["", "mass", "shift", "center", "outside"]
        ):
            if tag + "L" + suffix in d:
                oriented(
                    (tag or "heat") + suffix,
                    d[tag + "L" + suffix],
                    d[tag + "R" + suffix],
                )
    d = pd.concat([d, pd.DataFrame(fields)], axis=1)
    d["page"] = ((d.jl == 2) | (d.jr == 2)).astype(int)
    d["sidehigh"] = np.maximum(d.L, d.R)
    d["sideweak"] = np.minimum(d.L, d.R)
    d["directed"] = np.maximum(d.forward, d.back)
    d["updown"] = np.abs(d.forward - d.back)
    d["gapmass"] = d.joint - 0.5 * (d.Louter + d.Router)
    d["massfit"] = np.sqrt(d.Lmass * d.Rmass)
    d["edgedif"] = d.sidehigh - d.sideweak
    d["flanks"] = d.n_dist + d.f_dist
    d["other"] = d.f_dist / (d.u_width + 1.0)
    d["flankmean"] = d.n_points + d.f_points
    d["tilted"] = np.abs(d.xL_tilt - d.xR_tilt)
    d["tiltfit"] = (d.xR_tilt - d.xL_tilt) * (d.forward - d.back)
    d["anglegap"] = np.abs(d.yl - d.yr)
    d["slope"] = (d.yr - d.yl) * np.sign(d.forward - d.back)
    d["overshoot"] = np.maximum(d.n_wide, d.f_wide)
    d["excess"] = d.u_turn / (1 + d.u_width)
    d["relief"] = d.u_turn / d.u_length
    d["ratio"] = d.u_width / d.u_length
    d["effort"] = d.u_length / (d.u_span + 1)
    d["contrast"] = d.u_lineink - d.u_strength
    d["dist"] = np.minimum(d.l, d.wide - d.r)
    d["relative"] = d.u_width / d.wide
    d["predict"] = d.joint * np.exp(-0.125 * d.n_dist) * (0.68 + d.fresh)
    d["freshfit"] = d.fresh * d.joint
    d["distance_fresh"] = np.abs(d.freshLshift) + np.abs(d.freshRshift)
    d["error"] = np.abs(d.freshLshift - d.freshRshift)
    d["relfresh"] = d.fresh - d.joint
    d["same_mass"] = d.forwardmass + d.backmass
    d[["rival", "rival_ink", "rival_pen", "competing"]] = rank_alternatives(d)
    d["adjusted"] = d.predict - d.rival
    stats = "n_dist n_at n_wide predict fresh joint linep u_amplitude u_travel u_outer old_p already prevlink".split()
    parts = [d]
    for tag, group in [
        ("scale", ["id", "l", "r"]),
        ("pen", ["id", "l", "r", "slot", "ya"]),
    ]:
        g = d.groupby(group)
        tab = g[stats].transform("mean")
        tab["count"] = g.y.transform("size")
        tab["above"] = g.y.transform("max") - d.y
        tab["below"] = d.y - g.y.transform("min")
        parts.append(tab.add_prefix(tag + "_"))
    return pd.concat(parts, axis=1)


def fit(d, labels, a):
    columns = [x for x in d.columns if x not in KEYS]
    x = (
        d.merge(labels, on=["id", "event"], validate="1:1")
        .query("pair==1")
        .reset_index(drop=True)
    )
    ids = np.array(sorted(x.id.unique()))
    if w.roster(pd.Index(ids)).reserved.any():
        raise ValueError("Fold leakage")
    size = x.groupby("id").id.transform("size")
    delta = x.delta * x.den / np.minimum(1.0, x.u_width / x.u_length)
    print(f"{len(x)} matched examples on {len(ids)} training wells")
    result = []
    start = time.monotonic()
    for rep in range(a.repeats):
        cv = KFold(n_splits=5, shuffle=True, random_state=a.seed + rep)
        for i, (tr, va) in enumerate(cv.split(ids)):
            incl = x.id.isin(ids[tr])
            models = []
            for task in range(3):
                cols = [
                    f
                    for f in columns
                    if (task != 1 or f in CORE)
                    and (task != 2 or not f.startswith(("scale_", "pen_", "old_")))
                ]
                wt = (68 / size.clip(12, 270)) ** [0.36, 0.18, 0.33][task]
                target = (delta > 0).astype(float)
                objective = "binary"
                if task == 0:
                    wt *= (
                        np.sqrt(delta.abs().clip(0.02, 2.5))
                        * (x.u_width / x.u_length).clip(0.02, 0.22) ** 0.18
                    )
                    wt *= delta.abs().clip(0.1, 1.9) ** 0.44
                if task == 1:
                    objective = "regression"
                    target = (delta.clip(-0.57, 1.8) + 0.43) / 1.45
                if task == 2:
                    wt *= delta.abs().clip(0.08, 2.2) ** 0.76
                wt /= wt[incl].mean()
                params = dict(
                    objective=objective,
                    num_leaves=[11, 8, 9][task],
                    max_depth=[5, 4, 5][task],
                    learning_rate=0.055,
                    feature_fraction=[0.54, 0.68, 0.48][task],
                    bagging_fraction=0.89,
                    bagging_freq=3,
                    max_bin=63,
                    verbosity=-1,
                    lambda_l2=[5.0, 6.0, 4.0][task],
                    min_data_in_leaf=[61, 75, 44][task],
                    force_col_wise=True,
                    num_threads=a.threads,
                    seed=a.seed + rep * 67 + 3 * i + task,
                    deterministic=True,
                )
                train = lgb.Dataset(
                    x.loc[incl, cols].astype("float32"),
                    label=target[incl],
                    weight=wt[incl],
                )
                net = lgb.train(params, train, num_boost_round=[97, 102, 121][task])
                models.append((cols, net.model_to_string()))
            result.append((ids[tr], models))
        print(f"{rep + 1} passes in {time.monotonic() - start:.1f}s")
    return result


def predict(d, models, a):
    count = np.zeros(len(d), int)
    output = np.zeros((len(d), 3))
    for train, parts in models:
        use = ~d.id.isin(train)
        if a.mode == "test" and not use.all():
            raise ValueError("Overlapping ids")
        count[use] += 1
        for task, (cols, source) in enumerate(parts):
            m = lgb.Booster(model_str=source)
            output[use, task] += m.predict(
                d.loc[use, cols].astype(np.float32), num_threads=a.threads
            )
    if not np.isin(count, [len(models), len(models) // 5]).all():
        raise ValueError("Wrong fold count")
    r = d.copy()
    r[SCORES] = output / count[:, None]
    r["prob"] = 0.41 * r.value + 0.26 * (r.sign + 0.042) + 0.33 * (r.cal + 0.20)
    r["solid"] = (
        (r.risk < 0.32)
        & (r.linemin > 0.19)
        & (r.linep > 0.60)
        & (r.pw > 0.58)
        & (r.pc > 0.58)
        & (r.n_dist < 9.0)
    )
    return r


def report(d, labels):
    z = d.merge(labels, on=["id", "event"], validate="1:1")
    z["gain"] = z.delta * 1.0e6 / z.nwin / 313.0
    z = z[z.solid]
    for col, levels in dict(
        value=[0.44, 0.5, 0.56, 0.63, 0.7],
        cal=[0.27, 0.31, 0.35, 0.40, 0.5],
        sign=[0.4, 0.46, 0.54, 0.62, 0.7],
        prob=[0.44, 0.48, 0.52, 0.55, 0.59, 0.62, 0.65, 0.7],
        fresh=[0.25, 0.38, 0.48, 0.60, 0.72],
    ).items():
        print(col)
        for t in levels:
            p = z[z[col] > t]
            g = p.groupby("id").gain.sum().sort_values()
            net = p.gain.to_numpy()
            print(
                f" {t:.2f} {len(net)}  {sum(g > 0)}/{sum(g < 0)}  {net.sum():.1f} ({net[net > 0].sum():.1f}{net[net < 0].sum():+.1f})  trim {g.iloc[:-5].sum():.1f}"
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "model", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--mode", choices=["fit", "test", "replay"], required=True)
    p.add_argument("--skip", action="store_true")
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--seed", type=int, default=7423)
    a = p.parse_args()
    d = features(a.root, a.mode == "test", a.skip)
    if a.mode != "test":
        labels = pd.read_parquet(a.root / "crosslab.parquet")
    if a.mode == "fit":
        models = fit(d, labels, a)
        with a.model.open("xb") as f:
            pickle.dump(models, f)
    else:
        with a.model.open("rb") as f:
            models = pickle.load(f)
    r = predict(d, models, a)
    if a.mode != "test":
        report(r, labels)
    r.to_parquet(a.out, index=False)
    print(f"{len(r)} predictions on {r.id.nunique()} wells")


if __name__ == "__main__":
    main()
