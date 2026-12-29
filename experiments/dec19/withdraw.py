"""How much does each curve contribute under one-to-one assignment?

Removing one candidate can release an alternative match. The change can
be much smaller than the score of the pair first assigned to the candidate.
"""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import archive
import multiplicity as mu
import wells as w

JOB = {}


def one(key):
    a = JOB["args"]
    gt, zone = archive.load(a.truth, key, True)
    pred = archive.load(a.source, key)
    g = w.metric._Parts(gt)
    p = w.metric._Parts(pred)
    rows = []
    count = 0
    for ya, z in mu.zone_windows(zone):
        G = [v for _, v in mu.wcurves(g, z)]
        if not G:
            continue
        count += 1
        seg = mu.wcurves(p, z)
        if not seg:
            continue
        P = [q for _, q in seg]
        f = mu.fscore(*mu.shares(P, G))
        f[f < w.metric.PAIR_F_MIN] = 0
        n, m = f.shape
        base = w.metric._assign(f, m, n)[0]
        for j, (slot, _) in enumerate(seg):
            after = w.metric._assign(np.delete(f, j, axis=0), m, n - 1)[0]
            loss = base * 0.5 - (after - base) * (0.5 * (m + n - 1))
            rows.append((key, ya, slot, base, after - base, loss, n, m))
    return [(*row, count) for row in rows]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("truth", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--audit", type=Path, default=w.DATA / "audit/d19_start")
    p.add_argument("--derive", action="store_true")
    p.add_argument("--jobs", type=int, default=16)
    a = p.parse_args()
    JOB.update(args=a)
    start = time.monotonic()
    keys = archive.development(a.source)
    keys.sort(key=lambda k: -(a.source / (k + ".npz")).stat().st_size)
    with w.fork().Pool(a.jobs) as pool:
        res = pool.map(one, keys, chunksize=1)
    df = pd.DataFrame(
        [r for x in res for r in x],
        columns="id ya slot original remove benefit n_p n_g nwin".split(),
    )
    df["s"] = df.original
    df["D"] = 0.5 * (df.n_p + df.n_g)
    if not a.derive:
        labels = pd.read_parquet(a.audit / "win.parquet").query("id in @keys")
        cols = ["n_p", "n_g", "nwin", "s", "D"]
        ref = labels.set_index(["id", "ya"])[cols].reindex(
            df.set_index(["id", "ya"]).index
        )
        assert len(df) == labels.n_p.sum()
        np.testing.assert_allclose(ref.to_numpy(), df[cols].to_numpy(), atol=1.0e-9)
    df.to_parquet(a.result, index=False)
    print(f"{len(df)} pieces in {time.monotonic() - start:.1f}s")
    print(df[["remove", "benefit"]].describe())
