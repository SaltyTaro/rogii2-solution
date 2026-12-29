"""Fast faithful scorer for a selection-stage candidate on a stage_extract.py extract (no metric call needed).

  python stage_score.py [--data DIR] [--add ADD.parquet] [--withdraw WD.parquet] [--base]
  from stage_score import Scorer; s = Scorer(DIR); r = s.evaluate(add_df, withdraw_df); s.report(r)

A candidate edits the incumbent (the selector's kept pieces, refined) window by window:
  ADD       raw pool pieces to add                 columns id, ya, curve (pool piece id; must be in that window's raw_ids)
  WITHDRAW  kept pieces to remove from the window  columns id, ya, curve (pool piece id; must be in its fixed_ids)
No files: the CONTROL = DIR/control_add.parquet + control_withdraw.parquet (the deployed set-aware decisions), or
--control-add / --control-withdraw (Scorer(..., control=(add, withdraw))): another deployed control, e.g. a round's find.
--base: no edits (the refined selector output alone).
Per window: rows = fixed rows not withdrawn + raw rows of added pieces; S = 2 * max-weight matching(F) / (n_gt + rows),
the competition metric for that window (F < 0.5 is already 0 in the matrices; runs < 50 px are not rows: adding such a
piece changes nothing, so it is reported and ignored). Well = mean of its scored windows, b12 = mean over wells,
test-mix = mode means weighted RGB .569, 1-bit .192, P .184, RGBA .051.
Checked on the VM against residual.py / withdraw.py (all 415 wells, v4-pool8): base 0.859926 / test-mix 0.846251,
control ("both") 0.865413 / 0.852487.
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

MIX = pd.Series({"RGB": .569, "1": .192, "P": .184, "RGBA": .051})


def matched(f):
    if f.shape[0] == 0 or f.shape[1] == 0:
        return 0.0
    r, c = linear_sum_assignment(f, maximize=True)
    return float(f[r, c].sum())


class Scorer:
    def __init__(self, data, control=None):
        self.dir = Path(data)
        with (self.dir / "windows.pkl").open("rb") as f:
            self.win = pickle.load(f)
        self.wells = pd.read_csv(self.dir / "wells.csv", dtype={"id": str}).set_index("id")
        self.fix_pos = {k: {int(c): j for j, c in enumerate(v["fixed_ids"])} for k, v in self.win.items()}
        self.raw_pos = {k: {int(c): j for j, c in enumerate(v["raw_ids"])} for k, v in self.win.items()}
        ca, cw = control or (self.dir / "control_add.parquet", self.dir / "control_withdraw.parquet")
        self.control = self.evaluate(pd.read_parquet(ca), pd.read_parquet(cw))
        self.base = self.evaluate(None, None)

    def _edits(self, df, pos, what):
        out, bad = {}, 0
        if df is None or not len(df):
            return out, 0
        for w, ya, c in zip(df["id"].astype(str), df["ya"].astype(int), df["curve"].astype(int)):
            j = pos.get((w, ya), {}).get(c)
            if j is None:
                bad += 1
                continue
            out.setdefault((w, ya), set()).add(j)
        return out, bad

    def evaluate(self, add=None, withdraw=None):
        """Per-window scores (DataFrame id, ya, score) of the incumbent with these edits; attrs: skipped edits."""
        adds, bad_a = self._edits(add, self.raw_pos, "add")
        wds, bad_w = self._edits(withdraw, self.fix_pos, "withdraw")
        rows = []
        for k, v in self.win.items():
            f = v["fixed"]
            if k in wds:
                f = np.delete(f, sorted(wds[k]), axis=0)
            if k in adds:
                f = np.vstack((f, v["raw"][sorted(adds[k])]))
            rows.append((k[0], k[1], 2 * matched(f) / (v["ng"] + f.shape[0])))
        df = pd.DataFrame(rows, columns=["id", "ya", "score"])
        df.attrs["skipped_add"], df.attrs["skipped_withdraw"] = bad_a, bad_w
        return df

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
        sa, sw = windows.attrs.get("skipped_add", 0), windows.attrs.get("skipped_withdraw", 0)
        if sa or sw:
            print(f"  skipped edits (not rows of that window): add {sa}, withdraw {sw}")
        return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path(__file__).resolve().parent / "data"))
    ap.add_argument("--add")
    ap.add_argument("--withdraw")
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--control-add")
    ap.add_argument("--control-withdraw")
    a = ap.parse_args()
    s = Scorer(a.data, (a.control_add, a.control_withdraw) if a.control_add else None)
    if a.base:
        s.report(s.base, "base (no edits)")
    elif a.add or a.withdraw:
        s.report(s.evaluate(pd.read_parquet(a.add) if a.add else None,
                            pd.read_parquet(a.withdraw) if a.withdraw else None))
    else:
        s.report(s.control, "control")
        s.report(s.base, "base (no edits)")


if __name__ == "__main__":
    main()
