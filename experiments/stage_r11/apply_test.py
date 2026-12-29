"""Apply a round-11 decision file to TEST curves. VM.
  python experiments/stage_r11/apply_test.py TABLE_DIR TAKE.parquet BASE_SUB EXTRACT_SUB OUT_SUB
      TABLE_DIR: pack.py --test output (intervals.parquet); TAKE: iv, take; BASE_SUB: subs/<BASE_SUB> = the file the
      intervals were extracted from; EXTRACT_SUB: subs/<EXTRACT_SUB> = every curve re-traced -> subs/<OUT_SUB>.
Prints the share of intervals taken by scan mode next to the deployed gate's (p_ctl > 0.55).
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import retrace_edit as RE  # noqa: E402

D = RE.D


def main():
    tab, take_f, base, ext, out = sys.argv[1:6]
    t = pd.read_parquet(f"{tab}/intervals.parquet", columns=["iv", "id", "curve", "ya", "a", "b", "mode_id", "p_ctl"])
    take = pd.read_parquet(take_f).set_index("iv").reindex(t.iv.values)["take"].fillna(False).values.astype(bool)
    g = pd.DataFrame({"mode": t.mode_id.values, "new": take, "ctl": (t.p_ctl > 0.55).values}).groupby("mode")
    print(f"{len(t)} intervals: taken {take.mean():.3f} (deployed gate {(t.p_ctl > 0.55).mean():.3f}); by scan mode "
          "(0 RGB, 1 RGBA, 2 P, 3 1-bit): " + ", ".join(f"{int(k)}: {r['new']:.3f} ({r['ctl']:.3f})"
                                                        for k, r in g[["new", "ctl"]].mean().iterrows()), flush=True)
    to = pd.read_csv(f"{D}/subs/{base}/submission.csv.zip", dtype={"id": str})
    tr = pd.read_csv(f"{D}/subs/{ext}/submission.csv.zip", dtype={"id": str})
    RE.save(RE.apply(to, tr, t, pd.Series(take, t.index), jobs=48), f"{D}/subs/{out}/submission.csv.zip")
    print(f"wrote subs/{out}")


if __name__ == "__main__":
    main()
