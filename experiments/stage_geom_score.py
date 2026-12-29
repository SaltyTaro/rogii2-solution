"""Fast exact scorer for SEGMENT CUTS and MOVES on a stage_geom.py extract (search rounds 3-4; no metric call).

  python stage_geom_score.py [--data DIR] [--cut CUTS.parquet] [--move MOVES.parquet] [--control-cut C.parquet]
  from stage_geom_score import Scorer; s = Scorer(DIR); r = s.evaluate(cuts_df, moves_df); s.report(r, "name")

CUT: segments removed from the incumbent's final curves, columns id, ya, c, s (keys of segs.parquet). Removing a
segment deletes its points from its curve (null gaps: the curve stays ONE curve).
MOVE: segments re-assigned, columns id, ya, c, s, to: `to` = the index of another curve of the well (the segment's
points become an extra part of that curve, null-separated) or NEW + k (k = 0..999: new curve k of the well, made of
every segment moved to NEW + k). Windows are scored independently, so a move only changes the windows where the
segment's points lie. A segment both cut and moved is cut.
Per scoring window the metric is recomputed exactly from windows.pkl: each curve's surviving points (runs inside the
zone are split where segments leave; runs shorter than 50 px are dropped, and a curve with fewer than 50 px in the
window is not a prediction there), precision / recall of every (curve, GT curve) pair, F < 0.5 -> 0, Hungarian,
S = 2 sum F / (n_gt + n_pred). Well = mean of its scored windows, b12 = mean over wells, test-mix = mode means
weighted RGB .569, 1-bit .192, P .184, RGBA .051. No edits = the incumbent (the CONTROL unless --control-cut).

windows.pkl: {(id, ya): w}, w = dict with
  ng, nc            GT curves in the window, curves of the well (curve slots)
  gn (ng,)          points of each GT curve in the window
  c, sk, run, n     one entry per SUB-SEGMENT (a segment's points inside one zone run): curve index, segment key
                    seg_key(c, ya, s) of its segs.parquet row, run id (within the curve), number of points; ordered
                    by curve, run, point. Points on a window's last row (y = ya + 1600) belong to two windows, as in
                    the metric: a segment of window ya + 1600 can own a few points of window ya.
  near (n_sub, ng)  points of the sub-segment within 4 px of each GT curve
  sig_ptr, sig_sub, sig_g, sig_cnt   recall bookkeeping per GT point: sig_cnt[k] points of GT curve sig_g[k] lie within
                    4 px of exactly the sub-segments sig_sub[sig_ptr[k]:sig_ptr[k+1]] (of any curve)
  base, metric      this scorer's value without edits and the official metric's value for the window (a check)
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

MIX = pd.Series({"RGB": .569, "1": .192, "P": .184, "RGBA": .051})
MIN_LEN, F_MIN = 50, 0.5
KEY = 1 << 20
NEW = 1_000_000   # moves: to >= NEW = a new curve of the well


def seg_key(c, ya, s):
    """One int64 per segment (c, ya, s); works on arrays."""
    return (np.asarray(c, np.int64) << 40) | ((np.asarray(ya, np.int64) // 1600) << 20) | np.asarray(s, np.int64)


def compact(w):
    """Smaller dtypes for one window's arrays (same values; the scorer casts where it needs to)."""
    for k, t in (("c", np.int32), ("run", np.int32), ("n", np.float32), ("sig_ptr", np.int32), ("sig_sub", np.int32),
                 ("sig_g", np.int16), ("sig_cnt", np.float32), ("gn", np.float32)):
        if k in w:
            w[k] = w[k].astype(t)
    return w


def coverage(w, alive, slot, ns):
    """(ns, ng) GT points covered by each curve slot: a GT point counts for slot X when one of its signature's
    sub-segments is alive and in X."""
    ng = w["ng"]
    if not len(w["sig_cnt"]):
        return np.zeros((ns, ng))
    if "sig_si" not in w:   # signature of every member entry (cached)
        w["sig_si"] = np.repeat(np.arange(len(w["sig_cnt"]), dtype=np.int32), np.diff(w["sig_ptr"]))
    mem = w["sig_sub"]
    a = alive[mem]
    key = np.unique(w["sig_si"][a].astype(np.int64) * ns + slot[mem[a]])
    si, x = key // ns, key % ns
    return np.bincount(x * ng + w["sig_g"][si].astype(np.int64), weights=w["sig_cnt"][si],
                       minlength=ns * ng).reshape(ns, ng)


def window_score(w, cut=None, slot=None):
    """Exact metric value of one window with the sub-segments in the bool mask `cut` removed and every sub-segment
    in curve slot `slot` (int array; None = its own curve; slots >= nc are new curves)."""
    c, run, n = w["c"], w["run"], w["n"]
    ng = w["ng"]
    if len(n) == 0:
        return 0.0
    kept = np.ones(len(n), bool) if cut is None else ~cut
    sl = c.astype(np.int64) if slot is None else slot
    ns = int(max(w["nc"], sl.max() + 1))
    cont = np.zeros(len(n), bool)          # continues the previous sub-segment's (kept) run in the same slot
    cont[1:] = (sl[1:] == sl[:-1]) & (c[1:] == c[:-1]) & (run[1:] == run[:-1]) & kept[:-1]
    sr = np.cumsum(kept & ~cont) - 1
    alive = kept.copy()
    if kept.any():
        ln = np.bincount(sr[kept], weights=n[kept])
        alive[kept] = ln[sr[kept]] >= MIN_LEN
    tot = np.bincount(sl[alive], weights=n[alive], minlength=ns)
    alive &= tot[sl] >= MIN_LEN
    present = tot >= MIN_LEN
    n_p = int(present.sum())
    if n_p == 0:
        return 0.0
    P = np.zeros((ns, ng))
    np.add.at(P, sl[alive], w["near"][alive])
    P /= np.maximum(tot, 1.0)[:, None]
    R = coverage(w, alive, sl, ns) / w["gn"][None, :]
    t = P + R
    F = np.where(t > 0, 2 * P * R / np.where(t > 0, t, 1.0), 0.0)
    F[F < F_MIN] = 0.0
    F = F[present]
    r, k = linear_sum_assignment(-F)
    return float(2 * F[r, k].sum() / (ng + n_p))


class Scorer:
    def __init__(self, data, control=None):
        self.dir = Path(data)
        with (self.dir / "windows.pkl").open("rb") as f:
            self.win = pickle.load(f)
        self.wells = pd.read_csv(self.dir / "wells.csv", dtype={"id": str}).set_index("id")
        self.by_well = {}
        for k in self.win:
            self.by_well.setdefault(k[0], []).append(k)
        self.base = self.evaluate(None)
        if control is None:
            self.control = self.base
        else:   # a cut table (path or frame), or a (cuts, moves) tuple
            if isinstance(control, (str, Path)):
                control = pd.read_parquet(control)
            self.control = self.evaluate(*control) if isinstance(control, tuple) else self.evaluate(control)

    def evaluate(self, cuts=None, moves=None):
        """Per-window scores (DataFrame id, ya, score) with these cuts and moves; attrs: edited windows / subs."""
        scores = {k: v["base"] for k, v in self.win.items()}
        nw = ns = nm = 0
        ck, mk = {}, {}
        if cuts is not None and len(cuts):
            df = pd.DataFrame({"id": cuts["id"].astype(str).to_numpy(),
                               "key": seg_key(cuts["c"].to_numpy(), cuts["ya"].to_numpy(), cuts["s"].to_numpy())})
            ck = {w: np.unique(g.to_numpy()) for w, g in df.groupby("id").key}
        if moves is not None and len(moves):
            df = pd.DataFrame({"id": moves["id"].astype(str).to_numpy(),
                               "key": seg_key(moves["c"].to_numpy(), moves["ya"].to_numpy(), moves["s"].to_numpy()),
                               "to": moves["to"].to_numpy(np.int64)}).drop_duplicates(["id", "key"], keep="last")
            mk = {w: (pd.Index(g.key.to_numpy()), g.to.to_numpy()) for w, g in df.groupby("id")}
        for wid in set(ck) | set(mk):
            for k in self.by_well.get(wid, []):
                w = self.win[k]
                cut = np.isin(w["sk"], ck[wid]) if wid in ck else None
                slot = None
                if wid in mk:
                    pos = mk[wid][0].get_indexer(w["sk"])
                    if (pos >= 0).any():
                        to = mk[wid][1][pos[pos >= 0]]
                        slot = w["c"].astype(np.int64)
                        slot[pos >= 0] = np.where(to >= NEW, w["nc"] + (to - NEW), to)
                        nm += int((pos >= 0).sum())
                if (cut is not None and cut.any()) or slot is not None:
                    scores[k] = window_score(w, cut, slot)
                    nw += 1
                    ns += int(cut.sum()) if cut is not None else 0
        out = pd.DataFrame([(k[0], k[1], v) for k, v in scores.items()], columns=["id", "ya", "score"])
        out.attrs["cut_windows"], out.attrs["cut_subs"], out.attrs["moved_subs"] = nw, ns, nm
        return out

    def summary(self, windows):
        per = windows.groupby("id").score.mean()
        w = self.wells.reindex(per.index)
        by_mode = per.groupby(w["mode"]).mean()
        mix = MIX.reindex(by_mode.index).fillna(0)
        return dict(b12=per.mean(), test_mix=float((by_mode * mix).sum() / mix.sum()), per_well=per,
                    by_mode=by_mode, by_bucket=per.groupby(w["bucket"]).mean(), by_half=per.groupby(w["half"]).mean())

    def report(self, windows, name="candidate"):
        c, k = self.summary(windows), self.summary(self.control)
        d = c["per_well"] - k["per_well"]
        print(f"{name}: b12 {c['b12']:.6f} (control {k['b12']:.6f}, delta {c['b12'] - k['b12']:+.6f}), test-mix "
              f"{c['test_mix']:.6f} (control {k['test_mix']:.6f}, delta {c['test_mix'] - k['test_mix']:+.6f})")
        print("  delta by mode:", (c["by_mode"] - k["by_mode"]).round(5).to_dict())
        print("  delta by bucket:", (c["by_bucket"] - k["by_bucket"]).round(5).to_dict())
        print("  delta by half:", (c["by_half"] - k["by_half"]).round(5).to_dict(),
              f"| wells better {int((d > 1e-9).sum())}, worse {int((d < -1e-9).sum())}")
        top = d.sort_values(ascending=False).index[:5]
        print(f"  without the 5 best-gaining wells: b12 delta {d.drop(top).mean():+.6f}; windows changed "
              f"{windows.attrs.get('cut_windows', 0)}, sub-segments removed {windows.attrs.get('cut_subs', 0)}, "
              f"moved {windows.attrs.get('moved_subs', 0)}")
        return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path(__file__).resolve().parent / "data"))
    ap.add_argument("--cut")
    ap.add_argument("--move")
    ap.add_argument("--control-cut", "--control", dest="control_cut")
    a = ap.parse_args()
    s = Scorer(a.data, a.control_cut)
    if a.cut or a.move:
        s.report(s.evaluate(pd.read_parquet(a.cut) if a.cut else None, pd.read_parquet(a.move) if a.move else None))
    else:
        s.report(s.control, "control")
        b = s.summary(s.base)
        m = pd.DataFrame([(k[0], v["metric"]) for k, v in s.win.items()], columns=["id", "score"]).groupby("id").score
        print(f"incumbent (no cuts): b12 {b['b12']:.6f}, test-mix {b['test_mix']:.6f}; official metric per window, "
              f"same wells: b12 {m.mean().mean():.6f}")


if __name__ == "__main__":
    main()
