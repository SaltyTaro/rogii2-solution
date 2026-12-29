"""Round 11 scorer: what a set of interval decisions does to the b12 score, from the table's label counts.

  python score.py --data data/t14n --control            control, "take everything", label oracles
  python score.py --data data/t14n --take FILE [--thr T] [--name NAME]
      FILE: .parquet with columns iv and take (bool) or p (float, taken where p > T), or a .npy aligned with the table

  import score; T = score.load("data/t14n"); r = score.evaluate(T, take)     (take: bool array, one per table row)

An interval taken = the rows a..b of that (well, curve, window) piece come from the re-traced path. The metric pairs
window pieces with annotated curves; for a PAIRED piece (paired == 1) its F with any set S of its intervals taken is
    F(S) = f(h0 + sum dh, n0 + sum dn, g0 + sum dg, ng),  f(h, n, g, ng) = harmonic mean of h / n and g / ng
(h = the piece's points within 4 px of the annotated curve, n = its points, g = the annotated curve's points within
4 px of the piece, ng = its points; dh / dn / dg = the change of one interval, additive over the intervals of a
piece). Below F = 0.5 the pair is lost (F counts 0; the denominator does not change: one pair becomes one missed
+ one spurious). An UNPAIRED piece with an annotated curve that nobody is paired with (paired == 2; counts against
the curve it fits best, F below 0.5 now) becomes a pair worth F(S) once F(S) >= 0.5 (one missed + one spurious
become one pair: the denominator does not change). A piece the metric does not count (paired == -1: under 50 px
inside the zone) becomes a spurious curve when edited: its rows carry that cost as `gain`, linear in the rows
taken. paired == 0: no effect.
A window's score changes by (sum of its pieces' F changes) / denom, a well's score is the mean of its n_win scored
windows, b12 = the mean over the wells of wells.csv, test-mix = the scan-mode means weighted like the test set.
Not modelled (measured on all 415 wells in the brief): the metric re-pairing pieces after an edit, the 50-px minimum
run of the merged piece, a second piece of the window rising above F 0.5.
"""
import argparse
import os

import numpy as np
import pandas as pd

MIX = {"RGB": .569, "1": .192, "P": .184, "RGBA": .051}
CUT = 0.55     # the deployed gate's cut-off on p_ctl


def f_of(h, n, g, ng):
    p = np.divide(h, n, out=np.zeros(len(h)), where=n > 0)
    r = np.divide(g, ng, out=np.zeros(len(h)), where=ng > 0)
    return np.divide(2 * p * r, p + r, out=np.zeros(len(h)), where=(p + r) > 0)


def load(data):
    """The table plus what evaluate() needs: piece codes and per-piece label constants."""
    t = pd.read_parquet(os.path.join(data, "intervals.parquet"))
    w = pd.read_csv(os.path.join(os.path.dirname(os.path.normpath(data)) or ".", "wells.csv"), dtype={"id": str})
    if os.path.exists(os.path.join(data, "wells.csv")):
        w = pd.read_csv(os.path.join(data, "wells.csv"), dtype={"id": str})
    pc = t.groupby(["id", "curve", "ya"], sort=False).ngroup().values
    first = np.unique(pc, return_index=True)[1]
    T = dict(t=t, wells=w, pc=pc, n_pc=int(pc.max()) + 1, first=first,
             wi=pd.Index(w.id).get_indexer(t.id.values[first]))
    assert (T["wi"] >= 0).all(), "the table has wells that are not in wells.csv"
    for c in ("h0", "n0", "g0", "ng", "f_cnt", "n_win", "denom", "paired"):
        T[c] = t[c].values[first].astype(float)
    return T


def per_well(T, take):
    """Change of every well's score (aligned with wells.csv) when the intervals in `take` are applied."""
    t, pc, n = T["t"], T["pc"], T["n_pc"]
    take = np.asarray(take, bool)
    assert len(take) == len(t), (len(take), len(t))
    paired = t.paired.values
    m = take & ((paired == 1) | (paired == 2))
    dh = np.bincount(pc[m], t.dh.values[m], n)
    dn = np.bincount(pc[m], t.dn.values[m], n)
    dg = np.bincount(pc[m], t.dg.values[m], n)
    f1 = f_of(T["h0"] + dh, T["n0"] + dn, T["g0"] + dg, T["ng"])
    d = np.where(T["paired"] == 1, np.where(f1 >= 0.5, f1, 0.0) - np.nan_to_num(T["f_cnt"]), 0.0)
    d += np.where(T["paired"] == 2, np.where(f1 >= 0.5, f1, 0.0), 0.0)
    s = take & (paired == -1)
    d += np.bincount(pc[s], t.gain.values[s], n)
    ok = np.isfinite(T["n_win"]) & (T["n_win"] > 0)
    v = np.zeros(n)
    v[ok] = d[ok] / (T["n_win"][ok] * np.maximum(T["denom"][ok], 0.5))
    return np.bincount(T["wi"], v, len(T["wells"]))


def summary(T, dw):
    w = T["wells"]
    md = pd.Series(dw).groupby(w["mode"].values).mean()
    tm = float(sum(md.get(k, 0.0) * v for k, v in MIX.items() if k in md.index) /
               sum(v for k, v in MIX.items() if k in md.index))
    top = np.sort(np.abs(dw))[::-1][:5].sum()
    big = np.argsort(-np.abs(dw))[:5]
    rest = np.delete(dw, big)
    out = dict(b12=float(dw.mean()), test_mix=tm, better=int((dw > 1e-6).sum()), worse=int((dw < -1e-6).sum()),
               no_top5=float(rest.sum() / len(dw)), modes={k: float(md.get(k, np.nan)) for k in MIX},
               halves=[float(dw[w.half.values == h].mean()) for h in (0, 1)], top5_share=float(top))
    return out


def evaluate(T, take, base=None):
    """Gain of `take` (over `base` if given: e.g. the control's decisions) -> dict; per-well changes in ["wells"]."""
    dw = per_well(T, take)
    if base is not None:
        dw = dw - per_well(T, base)
    out = summary(T, dw)
    out["wells"] = dw
    out["n_take"] = int(np.asarray(take, bool).sum())
    return out


def line(name, r):
    md = "  ".join(f"{k} {v:+.4f}" for k, v in r["modes"].items())
    return (f"{name}: b12 {r['b12']:+.6f}  test-mix {r['test_mix']:+.6f}  | {md} | wells better {r['better']} worse "
            f"{r['worse']} | without the 5 largest wells {r['no_top5']:+.6f} | halves {r['halves'][0]:+.6f} "
            f"{r['halves'][1]:+.6f} | intervals taken {r['n_take']}")


def greedy_oracle(T):
    """Label oracle with interactions: per paired piece take intervals in order of their own gain while F rises."""
    t, pc = T["t"], T["pc"]
    take = np.zeros(len(t), bool)
    g = t.gain.values
    dh, dn, dg = t.dh.values, t.dn.values, t.dg.values
    pv = t.paired.values
    h0, n0, g0, ng = t.h0.values, t.n0.values, t.g0.values, t.ng.values
    with np.errstate(invalid="ignore", divide="ignore"):     # the raw (no 0.5 floor) F change of each interval alone
        own = f_of(h0 + dh, n0 + dn, g0 + dg, ng) - f_of(h0, n0, g0, ng)
    cand = np.flatnonzero(((pv == 1) | (pv == 2)) & (own > 0))
    cand = cand[np.lexsort((-own[cand], pc[cand]))]
    h, n, gg = T["h0"].copy(), T["n0"].copy(), T["g0"].copy()
    f = np.nan_to_num(T["f_cnt"]).copy()
    for i in cand:
        p = pc[i]
        f1 = f_of(np.array([h[p] + dh[i]]), np.array([n[p] + dn[i]]), np.array([gg[p] + dg[i]]),
                  np.array([T["ng"][p]]))[0]
        if f1 > f[p]:
            take[i] = True
            h[p], n[p], gg[p], f[p] = h[p] + dh[i], n[p] + dn[i], gg[p] + dg[i], f1
    # an unpaired piece that stays under 0.5 gains nothing: leave it alone
    low = (T["paired"] == 2) & (f < 0.5)
    take[low[pc]] = False
    return take


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--control", action="store_true")
    p.add_argument("--take")
    p.add_argument("--thr", type=float, default=0.5)
    p.add_argument("--name", default="candidate")
    a = p.parse_args()
    T = load(a.data)
    t = T["t"]
    ctl = (t.p_ctl > CUT).values
    if a.control:
        print(f"{len(t)} intervals in {T['n_pc']} pieces of {t.id.nunique()} wells ({len(T['wells'])} wells scored); "
              f"labelled {int(t.gain.notna().sum())}, in paired pieces {int((t.paired == 1).sum())}, in unpaired "
              f"pieces with a free annotated curve {int((t.paired == 2).sum())}, other unpaired "
              f"{int((t.paired == 0).sum())}, uncounted pieces {int((t.paired == -1).sum())}")
        print(line("control (p_ctl > 0.55), gain over no edits", evaluate(T, ctl)))
        print(line("every interval", evaluate(T, np.ones(len(t), bool))))
        print(line("label oracle (each interval's own gain > 0)", evaluate(T, (t.gain > 0).fillna(False).values)))
        print(line("label oracle, greedy inside each piece", evaluate(T, greedy_oracle(T))))
        rng = np.random.default_rng(0)
        for k in range(3):     # noise: the control's decisions flipped at random on 2 % of the intervals
            fl = rng.random(len(t)) < 0.02
            print(line(f"noise {k} (2 % of the control's decisions flipped), over the control",
                       evaluate(T, ctl ^ fl, ctl)))
    if a.take:
        if a.take.endswith(".npy"):
            take = np.load(a.take)
            take = take > a.thr if take.dtype != bool else take
        else:
            d = pd.read_parquet(a.take).set_index("iv").reindex(t.iv.values)
            take = d["take"].fillna(False).values.astype(bool) if "take" in d else (d["p"] > a.thr).fillna(False).values
        print(line(f"{a.name}, gain over no edits", evaluate(T, take)))
        print(line(f"{a.name}, gain over the control", evaluate(T, take, ctl)))


if __name__ == "__main__":
    main()
