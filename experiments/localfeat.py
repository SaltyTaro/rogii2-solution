"""Crop-independent versions of the selector's window-count and curve-extent features.

rescore.py's pieces_in_window, len_rank and len_share count every candidate piece of a 1,600-row window, and
curve_len / curve_windows / n_parts describe a whole pooled curve. b12 is predicted on zone crops (the crop's right
edge: median 1,173 px of a 1,700 px scan) and test on full scans, which carry tracks and log sections the crops
lack: 10-25 % more pieces per window, longer curves. The q-hat model leans on these features (b12 -0.003 without
the three counts). Here the same quantities are taken over a piece's NEIGHBOURHOOD only, from the piece table alone:
  piw_R, lrank_R, lshare_R   pieces of the window whose mean x lies within R px of the piece's: their number, how
                             many of them are longer, the piece's share of their points
  cw5, clen5                 the curve's pieces in this window and the two windows above and below: count, points
                             (--ext 2 5 10: also cw11 / clen11 and cw21 / clen21, five and ten windows each way)
  sup50, sup80, supsum, supsrc50, supid50, suplong50   (--sup 1) support from the overlap pairs table: other
                             pieces of the window that cover >= 50 % / 80 % of this piece's points, the sum of the
                             covered shares, the distinct sources among the >= 50 % ones, those of them with the same
                             identity (embedding distance <= 1), those with at least as many points
    python experiments/localfeat.py SRC DST [--split b12|test] [--r 120 300] [--ext 2] [--sup 1]
Writes eval|subs/DST/pieces_<split>.parquet (SRC's columns + the new ones) and links SRC's other inputs. Fit with
SEL_NOFEAT=pieces_in_window,len_rank,len_share[,curve_len,curve_windows,n_parts] to drop the global versions. VM.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

DATA = os.environ.get("ROGII_DATA", "/data/rogii")
WIN = 1600


def widths(split, ids):
    if split != "test":
        c = pd.read_csv(f"{DATA}/kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")
        return c.W.reindex(ids).values.astype(float)
    f = f"{DATA}/test_sizes.csv"
    if not os.path.exists(f):
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        rows = []
        for p in glob.glob(f"{DATA}/test_images_0*/*.tif"):
            with Image.open(p) as im:
                rows.append((os.path.basename(p)[:-4], im.size[0], im.size[1]))
        pd.DataFrame(rows, columns=["id", "W", "H"]).to_csv(f, index=False)
    return pd.read_csv(f, dtype={"id": str}).set_index("id").W.reindex(ids).values.astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--split", default="b12")
    ap.add_argument("--r", type=float, nargs="*", default=[120, 300])
    ap.add_argument("--ext", type=int, nargs="*", default=[2])
    ap.add_argument("--sup", type=int, default=0)
    a = ap.parse_args()
    kind = "subs" if a.split == "test" else "eval"
    s, d = f"{DATA}/{kind}/{a.src}", f"{DATA}/{kind}/{a.dst}"
    df = pd.read_parquet(f"{s}/pieces_{a.split}.parquet").reset_index(drop=True)
    assert "piw_120" not in df, "the table already has local features"
    w = widths(a.split, df.id.values)
    assert np.isfinite(w).all(), "a well without a width"
    x = df.x_rel.values * w
    n = df.n.values.astype(float)
    order = np.lexsort((df.ya.values, df.id.values))
    ids, yas = df.id.values[order], df.ya.values[order]
    cut = np.flatnonzero(np.r_[True, (ids[1:] != ids[:-1]) | (yas[1:] != yas[:-1]), True])
    out = {f"{k}_{int(r)}": np.zeros(len(df)) for r in a.r for k in ("piw", "lrank", "lshare")}
    for lo, hi in zip(cut[:-1], cut[1:]):
        rows = order[lo:hi]
        xi, ni = x[rows], n[rows]
        dx = np.abs(xi[:, None] - xi[None, :])
        longer = ni[None, :] > ni[:, None]
        for r in a.r:
            m = dx <= r
            out[f"piw_{int(r)}"][rows] = m.sum(1)
            out[f"lrank_{int(r)}"][rows] = (m & longer).sum(1)
            out[f"lshare_{int(r)}"][rows] = ni / (m * ni[None, :]).sum(1)
    for k, v in out.items():
        df[k] = v
    # the curve's extent near this window: its pieces in ya - 2 .. ya + 2 windows
    key = pd.MultiIndex.from_arrays([df.id.values, df.curve.values, df.ya.values])
    npts = pd.Series(n, index=key)
    assert npts.index.is_unique
    ext = []
    for e in a.ext:
        cw, cl = np.zeros(len(df)), np.zeros(len(df))
        for k in range(-e, e + 1):
            v = npts.reindex(pd.MultiIndex.from_arrays([df.id.values, df.curve.values, df.ya.values + k * WIN])).values
            cw += np.isfinite(v)
            cl += np.nan_to_num(v)
        df[f"cw{2 * e + 1}"], df[f"clen{2 * e + 1}"] = cw, cl
        ext += [f"cw{2 * e + 1}", f"clen{2 * e + 1}"]
    if a.sup:
        pr = pd.read_parquet(f"{s}/pairs_{a.split}.parquet", columns=["id", "ya", "i", "j", "s", "emb_d"])
        srcs = pd.Series(df.src.values, index=key)
        kj = pd.MultiIndex.from_arrays([pr.id.values, pr.j.values, pr.ya.values])
        ki = pd.MultiIndex.from_arrays([pr.id.values, pr.i.values, pr.ya.values])
        pr["srcj"] = srcs.reindex(kj).values
        pr["longer"] = npts.reindex(kj).values >= npts.reindex(ki).values
        h = pr.s.values >= 0.5
        pr["sup50"], pr["sup80"] = h, pr.s.values >= 0.8
        pr["supid50"] = h & (pr.emb_d.values <= 1.0)
        pr["suplong50"] = h & pr.longer.values
        g = pr.groupby(["id", "i", "ya"], sort=False)
        t = g[["sup50", "sup80", "supid50", "suplong50"]].sum().astype(float)
        t["supsum"] = g.s.sum()
        t["supsrc50"] = pr[h & pr.srcj.notna()].drop_duplicates(["id", "i", "ya", "srcj"]).groupby(["id", "i", "ya"]).size()
        t = t.reindex(key).fillna(0.0)
        for c in t.columns:
            df[c] = t[c].values
        ext += list(t.columns)
    os.makedirs(d, exist_ok=True)
    df.to_parquet(f"{d}/pieces_{a.split}.parquet.tmp")   # DST may be SRC (in place)
    os.replace(f"{d}/pieces_{a.split}.parquet.tmp", f"{d}/pieces_{a.split}.parquet")
    # b12: the duplicate model's cached OOF predictions are linked too (a screen reuses them; delete the two links
    # for a full refit). test: never the caches of another fit (selector_test_q.parquet, dup_pairs.parquet)
    keep = ("pairs_", "qlab_", "n_a", "submission") + (() if a.split == "test" else ("dup_pairs", "selector_dup_oof"))
    for f in os.listdir(s):
        if f.startswith(keep) and not os.path.exists(f"{d}/{f}"):
            os.symlink(os.path.realpath(f"{s}/{f}"), f"{d}/{f}")
    q = df[list(out) + ext + ["pieces_in_window", "len_rank", "len_share", "curve_windows"]].describe().T
    print(q[["mean", "50%", "max"]].round(3).to_string())
    print(f"wrote {d}/pieces_{a.split}.parquet: {len(df)} pieces, {len(df.columns)} columns")


if __name__ == "__main__":
    main()
