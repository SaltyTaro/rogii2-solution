"""round 11 data: the re-tracer's interval tables (retrace_edit.py extract --rows N) with the deployed gate's
OOF probability, cut to the search wells (b12 minus the lock-box), plus the per-row arrays. VM.

  python experiments/stage_r11/pack.py OUT NAME:EXTRACT:GATED [NAME:EXTRACT:GATED ...]
      NAME: short name of the stack (14n); EXTRACT: eval/<EXTRACT> = an extraction with --rows (edits.parquet +
      rows_*.npy); GATED: eval/<GATED>/edits_oof.parquet = the deployed gate's run on the same intervals (its `oof`
      column becomes p_ctl; the keys must agree row by row).
Writes OUT/search/wells.csv, OUT/search/t<NAME>/{intervals.parquet, rows_off.npy, rows_r.npy, rows_x.npy,
rows_u8.npy, rows_e.npy} and the same for all 415 wells under OUT/full/ (stays on the VM: verification).

  python experiments/stage_r11/pack.py --test OUT NAME:EXTRACT:GATED
      the TEST table of a stack for a hand-off's port: subs/<EXTRACT> (extract --tag test --rows N) and
      subs/<GATED>/edits_pred.parquet (the deployed gate's test run: `pred` becomes p_ctl) -> OUT/test/t<NAME>/ in
      the same format without the label columns (the row arrays are linked, not copied), OUT/test/wells.csv.
"""
import os
import sys
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import retrace_edit as RE  # noqa: E402

D = RE.D
KEYS = ["id", "curve", "ya", "a", "b"]
LABELS = ["gain", "paired", "f_o", "f_cnt", "h0", "n0", "g0", "ng", "dh", "dn", "dg", "n_win", "denom"]


def test_tables(out, specs):
    import glob
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    files = {os.path.splitext(os.path.basename(f))[0]: f for f in glob.glob(f"{D}/test_images_0*/*.tif")}
    mode = {}
    for wid, f in files.items():
        with Image.open(f) as im:
            mode[wid] = im.mode
    mode = pd.Series(mode)
    os.makedirs(f"{out}/test", exist_ok=True)
    w = pd.DataFrame({"id": sorted(mode.index)})
    w["mode"] = mode.reindex(w.id).values
    w["half"] = [zlib.crc32(i.encode()) % 2 for i in w.id]
    w.to_csv(f"{out}/test/wells.csv", index=False)
    for name, ext, gated in specs:
        src, d = f"{D}/subs/{ext}", f"{out}/test/t{name}"
        os.makedirs(d, exist_ok=True)
        e = RE.feats(pd.read_parquet(f"{src}/edits.parquet"), mode)
        g = pd.read_parquet(f"{D}/subs/{gated}/edits_pred.parquet", columns=KEYS + ["pred"])
        assert len(g) == len(e) and all((g[c].values == e[c].values).all() for c in KEYS), (name, len(g), len(e))
        e["p_ctl"] = g.pred.values
        feats = [c for c in RE.FEATS if c in e]
        e = e[KEYS + ["x_ref"] + feats + ["p_ctl"]].copy()
        for c in e.columns:
            if e[c].dtype == np.float64:
                e[c] = e[c].astype(np.float32)
        e.insert(0, "iv", np.arange(len(e)))
        e.to_parquet(f"{d}/intervals.parquet")
        for k in ("off", "r", "x", "u8", "e"):
            if os.path.lexists(f"{d}/rows_{k}.npy"):
                os.remove(f"{d}/rows_{k}.npy")
            os.symlink(f"{src}/rows_{k}.npy", f"{d}/rows_{k}.npy")
        print(f"test/t{name}: {len(e)} intervals of {e.id.nunique()} wells, {len(feats)} features, p_ctl > 0.55: "
              f"{float((e.p_ctl > 0.55).mean()):.3f}", flush=True)


def main():
    if sys.argv[1] == "--test":
        return test_tables(sys.argv[2], [s.split(":") for s in sys.argv[3:]])
    out, specs = sys.argv[1], [s.split(":") for s in sys.argv[2:]]
    lock = set(open(f"{D}/rounds/lockbox-v4-pool8.txt").read().split())
    cr = pd.read_csv(f"{D}/kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")
    ids = pd.read_csv(f"{D}/train_curves_b12.csv", dtype={"id": str}, usecols=["id"]).id
    w = pd.DataFrame({"id": ids, "mode": cr["mode"].reindex(ids).values})
    w["half"] = [zlib.crc32(i.encode()) % 2 for i in w.id]
    w["lock"] = w.id.isin(lock).astype(int)
    for sub, keep in (("full", w), ("search", w[w.lock == 0])):
        os.makedirs(f"{out}/{sub}", exist_ok=True)
        keep.drop(columns="lock").to_csv(f"{out}/{sub}/wells.csv", index=False)
    print(f"{len(w)} wells, {int((w.lock == 0).sum())} search, {int(w.lock.sum())} lock-box", flush=True)
    for name, ext, gated in specs:
        src = f"{D}/eval/{ext}"
        e = RE.feats(pd.read_parquet(f"{src}/edits.parquet"), cr["mode"])
        g = pd.read_parquet(f"{D}/eval/{gated}/edits_oof.parquet", columns=KEYS + ["oof"])
        assert len(g) == len(e) and all((g[c].values == e[c].values).all() for c in KEYS), (name, len(g), len(e))
        e["p_ctl"] = g.oof.values
        feats = [c for c in RE.FEATS if c in e]
        cols = KEYS + ["x_ref"] + feats + [c for c in LABELS if c in e] + ["p_ctl"]
        e = e[cols].copy()
        for c in e.columns:
            if e[c].dtype == np.float64 and c not in ("gain", "f_o", "f_cnt", "denom"):
                e[c] = e[c].astype(np.float32)
        off = np.load(f"{src}/rows_off.npy")
        arr = {k: np.load(f"{src}/rows_{k}.npy", mmap_mode="r") for k in ("r", "x", "u8", "e")}
        assert len(off) == len(e) + 1 and off[-1] == len(arr["r"]), (len(off), len(e), off[-1], len(arr["r"]))
        for sub, m in (("full", np.ones(len(e), bool)), ("search", ~e.id.isin(lock).values)):
            d = f"{out}/{sub}/t{name}"
            os.makedirs(d, exist_ok=True)
            t = e[m].reset_index(drop=True)
            t.insert(0, "iv", np.arange(len(t)))
            t.to_parquet(f"{d}/intervals.parquet")
            n = np.diff(off)[m]
            rm = np.repeat(m, np.diff(off))
            np.save(f"{d}/rows_off.npy", np.concatenate([[0], np.cumsum(n)]).astype(np.int64))
            for k, v in arr.items():
                np.save(f"{d}/rows_{k}.npy", np.asarray(v)[rm])
            sz = sum(os.path.getsize(f"{d}/{f}") for f in os.listdir(d)) / 2 ** 20
            print(f"{sub}/t{name}: {len(t)} intervals, {int(n.sum())} rows, {len(feats)} features, "
                  f"labelled {int(t.gain.notna().sum())}; {sz:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
