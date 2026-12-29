"""Identity features for a pool's pieces from the U-Net's per-run embedding tables (run on the VM).

  python experiments/embfeat.py SRC NEW --split b12 --emb DIR     eval/SRC -> eval/NEW (DIR holds emb_b12_*.zip)
  python experiments/embfeat.py SRC NEW --split test --emb DIR    subs/SRC -> subs/NEW (DIR holds emb_test_*.zip)

Samples the embedding under every 2nd resampled point of each (curve, window) piece: the table run (kernel v7+: runs
of P >= 0.5 on even rows, x0..x1 inclusive) that holds the point within 2 px on its nearest even row, else on the
next even row. Per piece (pieces_<split>.parquet, the q-hat model's input):
  e_cov   share of the sampled points under a table run (the embedding model's ink),
  e_std   RMS distance of the samples from the piece's mean embedding: a piece that hops between curves is impure,
  e_jump  largest distance between the mean embeddings of consecutive quarters of the piece (where it hops).
Per overlapping pair (pairs_<split>.parquet, the duplicate model's input): emb_d = distance between the two pieces'
mean embeddings (two pieces of one curve share an identity; bundle neighbours do not), emb_dz = emb_d / their spread.
NEW gets symlinks to SRC's other inputs (submission, qlab, n_a) and its own pieces and pairs files; selector.py cv /
apply on NEW use the new columns (pair_frame keeps a pairs file's extra columns as pair features). No selector caches
are linked, so cv refits.
--suffix S names the columns e_cov<S> ... emb_dz<S> and keeps SRC's unsuffixed ones: a second model's tables on top of
the first (SRC = the first call's NEW), e.g. --suffix 2.
Why: identity is the bottleneck (our maps + true identity: b12 0.904), and the selector sees identity only through
the decoder's source index and the overlaps.
"""
import argparse
import glob
import io
import os
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import rescore as R  # noqa: E402

KEY = ["id", "curve", "ya"]
TOL = 2          # px: a point this close to a table run's ends counts as on it
STEP = 2         # sample every STEP-th resampled point
KX = 1 << 21     # table key = row * KX + x0
JOB = {}


def read_table(wid):
    """(y, x0, x1, vals float32 in embedding units, keys) sorted by (y, x0), or None."""
    for zp in JOB["zips"]:
        z = JOB["open"].get(zp) or zipfile.ZipFile(zp)
        JOB["open"][zp] = z
        if f"{wid}.npz" in z.NameToInfo:
            d = np.load(io.BytesIO(z.read(f"{wid}.npz")))
            y, x0, x1, v = (d["y"].astype(np.int64), d["x0"].astype(np.int64), d["x1"].astype(np.int64),
                            d["vals"])
            o = np.lexsort((x0, y))
            vals = (v[o].astype(np.float32) - 128.0) / JOB["q"] if v.dtype == np.uint8 else v[o].astype(np.float32)
            return y[o], x0[o], x1[o], vals, y[o] * KX + x0[o]
    return None


def lookup(tab, x, y):
    """Table index of each map point (int arrays x, y) or -1. Rows tried: y odd -> y - 1, y + 1; y even -> y, y + 2,
    y - 2. On a row: the run starting at or before x if x <= its x1 + TOL, else the next run if x >= its x0 - TOL."""
    ty, tx0, tx1, _, keys = tab
    n = len(keys)
    out = np.full(len(x), -1, np.int64)
    if n == 0:
        return out
    r0 = y - (y & 1)
    for t, r in enumerate((r0, r0 + 2, r0 - 2)):
        todo = out < 0
        if t == 2:
            todo &= (y & 1) == 0
        if not todo.any():
            break
        xs, rs = x[todo], r[todo]
        k = np.searchsorted(keys, rs * KX + xs, side="right") - 1
        kc = np.clip(k, 0, n - 1)
        a = (k >= 0) & (ty[kc] == rs) & (tx1[kc] + TOL >= xs)
        k2 = np.clip(k + 1, 0, n - 1)
        b = ~a & (k + 1 < n) & (ty[k2] == rs) & (tx0[k2] - TOL <= xs)
        out[todo] = np.where(a, kc, np.where(b, k2, -1))
    return out


def well(task):
    wid, cell, x0, y0 = task
    tab = read_table(wid)
    if tab is None:
        return [], 0
    rows = []
    for i, parts in enumerate(R.parse(cell)):
        pts, _ = R.dense(parts)
        if len(pts) == 0:
            continue
        wy = np.floor(pts[:, 1] / R.W).astype(np.int64)
        s, ws = pts[::STEP], wy[::STEP]
        k = lookup(tab, np.maximum(np.rint(s[:, 0] - x0), 0).astype(np.int64),
                   np.maximum(np.rint(s[:, 1] - y0), 0).astype(np.int64))
        wins, cnt = np.unique(wy, return_counts=True)
        for w_, c_ in zip(wins, cnt):
            if c_ < 10:      # rescore.py's piece rule
                continue
            kk = k[ws == w_]
            hit = kk[kk >= 0]
            r = dict(id=wid, curve=i, ya=int(w_) * R.W, e_cov=float(len(hit) / max(len(kk), 1)))
            if len(hit) >= 3:
                E = tab[3][hit]
                m = E.mean(0)
                r["e_std"] = float(np.sqrt(((E - m) ** 2).sum(1).mean()))
                if len(hit) >= 8:
                    c = np.array([q.mean(0) for q in np.array_split(E, 4)])
                    r["e_jump"] = float(np.sqrt(((c[1:] - c[:-1]) ** 2).sum(1)).max())
                r.update({f"em{j}": float(m[j]) for j in range(len(m))})
            rows.append(r)
    return rows, 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("new")
    ap.add_argument("--split", required=True, choices=["b12", "b11", "test"])
    ap.add_argument("--emb", required=True, help="directory with emb_<split>_*.zip (a kernel / AWS run's outputs)")
    ap.add_argument("--emb-q", type=float, default=24.0, help="the kernel's emb_q (vals = embedding * emb_q + 128)")
    ap.add_argument("--suffix", default="", help="column suffix (a second model's features next to the first's)")
    a = ap.parse_args()
    sx = a.suffix
    kind = "subs" if a.split == "test" else "eval"
    src, new = f"{R.DATA}/{kind}/{a.src}", f"{R.DATA}/{kind}/{a.new}"
    JOB.update(zips=sorted(glob.glob(f"{a.emb}/emb_{a.split}_*.zip")), open={}, q=a.emb_q)
    assert JOB["zips"], f"no emb_{a.split}_*.zip in {a.emb}"
    sub = pd.read_csv(f"{src}/submission.csv.zip", dtype={"id": str})
    if a.split == "test":
        off = {w: (0, 0) for w in sub.id}
    else:
        crops = pd.read_csv(f"{R.TRAIN}/crops.csv", dtype={"id": str}).set_index("id")
        off = {w: (int(crops.loc[w, "x0"]), int(crops.loc[w, "y0"])) for w in sub.id}
    tasks = [(w, c, *off[w]) for w, c in zip(sub.id, sub.curves)]
    rows, found = [], 0
    with Pool(62) as pool:
        for rs, f_ in pool.imap_unordered(well, tasks, chunksize=1):
            rows += rs
            found += f_
    f = pd.DataFrame(rows).rename(columns={c: c + sx for c in ("e_cov", "e_std", "e_jump")})
    ecols = [c for c in f if c.startswith("em")]
    print(f"tables for {found} of {len(tasks)} wells; {len(f)} pieces, embedding dim {len(ecols)}", flush=True)

    pieces = pd.read_parquet(f"{src}/pieces_{a.split}.parquet")
    n = len(pieces)
    new_cols = [c + sx for c in ("e_cov", "e_std", "e_jump")]
    pieces = pieces.drop(columns=[c for c in new_cols if c in pieces])
    pieces = pieces.merge(f[KEY + new_cols], on=KEY, how="left")
    assert len(pieces) == n, "duplicate piece keys"
    pr = pd.read_parquet(f"{src}/pairs_{a.split}.parquet")
    pr = pr.drop(columns=[c + sx for c in ("emb_d", "emb_dz") if c + sx in pr])
    m = f.set_index(KEY)
    mi = m.reindex(pd.MultiIndex.from_arrays([pr.id, pr.i, pr.ya]))
    mj = m.reindex(pd.MultiIndex.from_arrays([pr.id, pr.j, pr.ya]))
    d = np.sqrt(((mi[ecols].to_numpy() - mj[ecols].to_numpy()) ** 2).sum(1))   # NaN where either has no samples
    spread = np.sqrt(mi[f"e_std{sx}"].to_numpy() ** 2 + mj[f"e_std{sx}"].to_numpy() ** 2)
    pr[f"emb_d{sx}"] = d
    pr[f"emb_dz{sx}"] = d / np.maximum(spread, 0.05)

    os.makedirs(new, exist_ok=True)
    for fn in ("submission.csv.zip", f"qlab_{a.split}.parquet", "n_a.csv"):
        if os.path.exists(f"{src}/{fn}") and not os.path.lexists(f"{new}/{fn}"):
            os.symlink(os.path.realpath(f"{src}/{fn}"), f"{new}/{fn}")
    stale = [f for pat in ("selector_oof*.parquet", "selector_dup_oof*.parquet", "dup_pairs.parquet",
                           "selector_test_q.parquet") for f in glob.glob(f"{new}/{pat}")]
    for f in stale:   # caches derived from the old pieces / pairs (selector.py would reuse them: same length)
        os.remove(f)
    if stale:
        print(f"removed stale caches: {[os.path.basename(f) for f in stale]}")
    pieces.to_parquet(f"{new}/pieces_{a.split}.parquet")
    pr.to_parquet(f"{new}/pairs_{a.split}.parquet")
    print(f"{new}: pieces {n}, missing e_cov {pieces[new_cols[0]].isna().mean():.3f} "
          f"e_std {pieces[new_cols[1]].isna().mean():.3f}; "
          f"pairs {len(pr)}, missing emb_d {np.isnan(d).mean():.3f}", flush=True)
    print("e_cov / e_std / e_jump quantiles (10 / 50 / 90 %):\n"
          + pieces[new_cols].quantile([.1, .5, .9]).round(3).to_string(), flush=True)
    if "label" in pieces:   # b12 / b11: paired (1) vs unpaired (0) labelled pieces
        lab = pieces[pieces.label >= 0]
        print("by label (0 = unpaired, 1 = paired):\n" + lab.groupby("label")[new_cols].median().round(3).to_string())
    print("emb_d quantiles by overlap s (pairs):\n"
          + pr.assign(s_bin=pd.cut(pr.s, [0, .25, .5, .75, 1.0001])).groupby("s_bin", observed=True)
          [f"emb_d{sx}"].quantile([.1, .5, .9]).unstack().round(3).to_string())


if __name__ == "__main__":
    main()
