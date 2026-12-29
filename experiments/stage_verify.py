"""Verify a hand-off on an all-wells extract: overall, search wells and the lock-box separately (run on the VM).

  python experiments/stage_verify.py EXTRACT_DIR LOCKBOX.txt --add A.parquet --withdraw W.parquet [--name NAME]

EXTRACT_DIR = experiments/stage_extract.py --all-wells output (all 415 b12 wells); LOCKBOX = the wells the search
never saw (stage_extract.py writes it). Edits as stage_score.py (id, ya, curve). Prints, for all / search / lock-box
wells: b12 and test-mix of the control and the candidate, the deltas, by mode and by half, wells better / worse.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage_score import MIX, Scorer  # noqa: E402


def mix(per, wells):
    m = per.groupby(wells["mode"].reindex(per.index)).mean()
    w = MIX.reindex(m.index).fillna(0)
    return float((m * w).sum() / w.sum()), m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("lockbox")
    ap.add_argument("--add")
    ap.add_argument("--withdraw")
    ap.add_argument("--name", default="candidate")
    a = ap.parse_args()
    s = Scorer(a.data)
    cand = s.evaluate(pd.read_parquet(a.add) if a.add else None, pd.read_parquet(a.withdraw) if a.withdraw else None)
    lock = set(Path(a.lockbox).read_text().split())
    pc, pk = cand.groupby("id").score.mean(), s.control.groupby("id").score.mean()
    print(f"{a.name}: skipped edits add {cand.attrs['skipped_add']}, withdraw {cand.attrs['skipped_withdraw']}")
    for label, ids in (("all", pc.index), ("search", [w for w in pc.index if w not in lock]),
                       ("lock-box", [w for w in pc.index if w in lock])):
        c, k = pc.reindex(ids), pk.reindex(ids)
        cm, cmode = mix(c, s.wells)
        km, kmode = mix(k, s.wells)
        d = c - k
        half = d.groupby(s.wells["half"].reindex(d.index)).mean()
        print(f"  {label:8s} wells {len(ids):3d}: b12 {c.mean():.6f} vs control {k.mean():.6f} ({c.mean() - k.mean():+.6f}),"
              f" test-mix {cm:.6f} vs {km:.6f} ({cm - km:+.6f}); better {int((d > 1e-9).sum())}, worse "
              f"{int((d < -1e-9).sum())}")
        print(f"           by mode {(cmode - kmode).round(5).to_dict()}, by half {half.round(5).to_dict()}")


if __name__ == "__main__":
    main()
