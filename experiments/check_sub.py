"""Validate a test submission with the metric's own parser (limits, nulls, 2M px parts). VM."""
import os, sys
import pandas as pd
sys.path.insert(0, os.environ.get("ROGII_DATA", "/data/rogii"))
import metric as M
s = pd.read_csv(sys.argv[1], dtype={"id": str})
samp = pd.read_csv(f"{os.environ.get('ROGII_DATA', '/data/rogii')}/sample_submission.csv", dtype={"id": str})
assert list(s.id) == list(samp.id) or set(s.id) == set(samp.id), "ids differ from sample_submission"
bad, npts = 0, []
for w, c in zip(s.id, s.curves):
    try:
        cur = M._parse_curves(c, M.ParticipantVisibleError, f"well {w}")
        npts.append(sum(len(a) for cc in cur for a in cc))
    except M.ParticipantVisibleError as e:
        bad += 1
        print("BAD", e)
print(f"{len(s)} wells, rejected {bad}, points/well max {max(npts)}")
