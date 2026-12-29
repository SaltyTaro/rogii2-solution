"""Last touch of a finished file: all curves 0.15 px down. The annotation's rows are integers, our run centres sit a little higher:
b12 +0.00009 / +0.00009 (270 wells better, 140 worse; 0.05-0.25 px all positive). After boundary_fix.py.
  python experiments/shift_y.py IN.csv.zip --out OUT.csv.zip [--dy 0.15]"""
import argparse
import json
from multiprocessing import Pool

import pandas as pd

from multiplicity import write_sub


def job(q):
    cell, dy = q
    return json.dumps([[None if p is None else [p[0], round(p[1] + dy, 2)] for p in c] for c in json.loads(cell)], separators=(",", ":"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dy", type=float, default=.15)
    a = ap.parse_args()
    s = pd.read_csv(a.inp, dtype={"id": str})
    with Pool(40) as p:
        s["curves"] = p.map(job, [(c, a.dy) for c in s.curves], chunksize=1)
    write_sub(s, a.out)
    print(f"{a.inp} -> {a.out}: shifted by {a.dy}")
