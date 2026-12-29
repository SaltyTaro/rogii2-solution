"""Bridge the short gaps of our curves (2026-12-16). The annotation has no holes under 41 rows (286 of 35-40 rows on b12, 3,914 of
40-45): a curve is one polyline across every shorter interruption. Ours stops at them (dashes, crossings, window pieces). Joined
here by a straight line when at most 40 rows apart and not too far sideways (|dx| <= max(6, dy)). The two parts become ONE part: a
bridge of its own would be under the metric's 50 px and not count. No labels, no fit: b12 +0.00033 / +0.00026 (crop final), +0.00028 /
+0.00021 (full-scan), search wells, lock-box and the trimmed mean alike; 34 or 46 rows and other dx rules: the same.

  python experiments/bridge41.py IN.csv.zip --out OUT.csv.zip        (first stage on an uncut file: before wrap.py and holecut.py)
"""
import argparse
import json
from multiprocessing import Pool

import pandas as pd

from multiplicity import write_sub

GAP = 40


def joined(c):
    """One curve (JSON list with nulls) -> the same with its short gaps closed, parts in row order."""
    P, cur = [], []
    for p in c + [None]:
        if p is None:
            if cur:
                P.append(cur if cur[0][1] <= cur[-1][1] else cur[::-1])
            cur = []
        else:
            cur.append(p)
    P.sort(key=lambda q: q[0][1])
    out, n = [], 0
    for p in P:
        if out:
            e, f = out[-1][-1], p[0]
            dy, dx = f[1] - e[1], abs(f[0] - e[0])
            if 0 < dy <= GAP and dx <= max(6, dy):
                out[-1] = out[-1] + p
                n += 1
                continue
        out.append(p)
    return [v for i, p in enumerate(out) for v in (([None] if i else []) + p)], n


def job(cell):
    js, n = json.loads(cell), 0
    for k, c in enumerate(js):
        js[k], m = joined(c)
        n += m
    return json.dumps(js, separators=(",", ":")), n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=48)
    a = ap.parse_args()
    s = pd.read_csv(a.inp, dtype={"id": str})
    with Pool(a.jobs) as p:
        r = p.map(job, s.curves.tolist(), chunksize=1)
    s["curves"] = [q[0] for q in r]
    write_sub(s, a.out)
    print(f"{a.inp} -> {a.out}: {sum(q[1] for q in r)} gaps of at most {GAP} rows closed in {sum(q[1] > 0 for q in r)} of {len(s)} wells")
