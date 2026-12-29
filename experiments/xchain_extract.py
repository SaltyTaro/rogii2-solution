"""Extract for round 8: CURVE-level edits across finished chains, on top of a base submission. Run on the VM.

  python experiments/xchain_extract.py OUT --base NAME --chains NAME0 ... NAME5 [--split b12|test]
         [--wells FILE] [--exclude FILE] [--jobs 32]

Sources: 0..K-1 = the chains (eval/<name> for b12, subs/<name> for test), K = the BASE (the incumbent the edits start
from). A PIECE = one curve of one source inside one 1,600-row window band [ya, ya + 1600] (the metric's rows, both
ends included): the decision unit. Edits: ADD a chain's piece as a new curve (a curve cut between windows costs
nothing), DROP a base piece (cut with null gaps). Windows: b12 = the metric's scoring windows; test = every block
where any source has a point.
  pieces.parquet  one row per piece: id, ya, src, c (curve index in that source's list), w_idx (row of the window in
                  windows.pkl, b12), present (b12: the metric counts it in the window, >= 50 px inside the zone;
                  test: >= 50 resampled points in the band), and label-free features:
                  n (resampled points in the band), x_first, y_first, x_last, y_last, x_mean, y_mean, x_std, rows,
                  horiz (share of horizontal motion), e0..e7, e_hit, e_spread (v14 embedding tables along the piece),
                  p_mean, p_min, p_low (v4 map), q_mean, q_min, q_low (v14 map), r, g, b, ink (scan colour),
                  sup_0..sup_K (share of the piece's points within 4 px of source k's OTHER curves in the band),
                  n_sup (chains with sup >= 0.5), dup_c / dup_share (the base curve covering most of the piece)
  profiles.npz    per piece (rows aligned with pieces.parquet), 51 bins of 32 rows over the band [ya, ya + 1600]:
                  p4 / p14 = mean v4 / v14 map value of the piece's points in the bin, ink = mean darkest RGB channel
                  (uint8; 255 = no point in the bin), n = points in the bin (capped at 255)
  windows.pkl     (b12) {(id, ya): dict(ng, rows (pieces.parquet row numbers of the window's pieces), F (rows x ng:
                  the metric's pair score of each piece alone against each annotated curve), present)} -> any set of
                  pieces scores exactly as the metric: _assign(F[chosen & present], ng, #chosen & present)
  wells.csv       id, mode (+ n_gt_bucket on b12: reporting only)
  sources.csv     src, name
Checks (b12): the base pieces' scores reproduce the base's official per-window scores.
"""
import argparse
import ctypes
import glob
import io
import os
import pickle
import sys
import zipfile
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

DATA = os.environ.get("ROGII_DATA", "/data/rogii")
sys.path.insert(0, DATA)
import metric as M  # noqa: E402

# sources may be uncapped candidate pools: the 300-curve / point limits apply to submissions, not to reading
M.MAX_CURVES, M.MAX_POINTS = 10 ** 7, 10 ** 12

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import embfeat as EF  # noqa: E402
from xchain_oracle import prep, clip, flat  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
W = M.WINDOW
TAU = M.TAU + 1e-9
TRAIN = f"{DATA}/kaggle_ds/train-zone"
D4 = f"{DATA}/kaggle_outputs/rogii-unet/20261120T115526Z"              # v4 maps
D14 = f"{DATA}/kaggle_outputs/aws/rogii-embed7c-1126-1602"             # v14 maps + embedding tables
JOB = {}


def raw_windows(g, p, zone):
    """The kernel's per-window (n_g, n_p, F) for ref g and pred p (flattened) inside zone, F not yet assigned."""
    zone = np.ascontiguousarray(zone, dtype=np.float64)
    n = ctypes.c_int64(0)
    ptr = M._NATIVE.wm_windows(
        g[0].ctypes.data_as(ctypes.c_void_p), len(g[1]), g[1].ctypes.data_as(ctypes.c_void_p),
        g[2].ctypes.data_as(ctypes.c_void_p), g[3],
        p[0].ctypes.data_as(ctypes.c_void_p), len(p[1]), p[1].ctypes.data_as(ctypes.c_void_p),
        p[2].ctypes.data_as(ctypes.c_void_p), p[3],
        zone.ctypes.data_as(ctypes.c_void_p), len(zone), float(W), ctypes.byref(n))
    if not ptr and n.value:
        raise RuntimeError("native kernel failed")
    buf = M._take(ptr, n) if ptr else np.zeros(0)
    out, at = [], 0
    while at < len(buf):
        n_g, n_p = int(buf[at]), int(buf[at + 1])
        at += 3
        F = buf[at:at + n_p * n_g].reshape(n_p, n_g) if n_p else np.zeros((0, n_g))
        at += n_p * n_g
        out.append((n_g, n_p, F))
    return out


def png(zips, wid):
    for zp in zips:
        z = JOB["open"].get(zp) or zipfile.ZipFile(zp)
        JOB["open"][zp] = z
        if f"{wid}.png" in z.NameToInfo:
            return cv2.imdecode(np.frombuffer(z.read(f"{wid}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
    return None


def sample(arr, xi, yi, fill):
    out = np.full((len(xi),) + arr.shape[2:], fill, np.float32)
    ok = (xi >= 0) & (xi < arr.shape[1]) & (yi >= 0) & (yi < arr.shape[0])
    out[ok] = arr[yi[ok], xi[ok]]
    return out


NB, BIN = 51, 32   # per-row evidence profiles: 32-row bins over the band [ya, ya + 1600]


def feats(pts, x0, y0, tab, p4, p14, img, ya=0):
    n = len(pts)
    f = dict(n=n, x_first=pts[0, 0], y_first=pts[0, 1], x_last=pts[-1, 0], y_last=pts[-1, 1],
             x_mean=pts[:, 0].mean(), y_mean=pts[:, 1].mean(), x_std=pts[:, 0].std(),
             rows=pts[:, 1].max() - pts[:, 1].min())
    d = np.abs(np.diff(pts, axis=0))
    f["horiz"] = float((d[:, 0] / (d.sum(1) + 1e-9)).mean()) if len(d) else 0.0
    xi = np.rint(pts[:, 0] - x0).astype(np.int64)
    yi = np.rint(pts[:, 1] - y0).astype(np.int64)
    E = np.full((n, 8), np.nan, np.float32)
    if tab is not None:
        k = EF.lookup(tab, np.maximum(xi, 0), np.maximum(yi, 0))
        E[k >= 0] = tab[3][k[k >= 0], :8]
    hit = ~np.isnan(E[:, 0])
    f["e_hit"] = hit.mean()
    if hit.any():
        em = E[hit].mean(0)
        for j in range(8):
            f[f"e{j}"] = em[j]
        f["e_spread"] = float(np.sqrt(E[hit].var(0).sum()))
    else:
        for j in range(8):
            f[f"e{j}"] = np.nan
        f["e_spread"] = np.nan
    for name, arr in (("p", p4), ("q", p14)):
        v = sample(arr, xi, yi, 0) if arr is not None else np.zeros(n, np.float32)
        f[f"{name}_mean"], f[f"{name}_min"], f[f"{name}_low"] = v.mean(), v.min(), (v < 128).mean()
    rgb = sample(img, xi, yi, 255) if img is not None else np.full((n, 3), 255, np.float32)
    f["r"], f["g"], f["b"] = rgb.mean(0)
    f["ink"] = rgb.min(1).mean()
    # per-bin profiles (uint8; bins without points = 255 for the maps / ink, count 0)
    b = np.clip(((pts[:, 1] - ya) // BIN).astype(np.int64), 0, NB - 1)
    cnt = np.bincount(b, minlength=NB)
    prof = np.full((4, NB), 255, np.uint8)
    prof[3] = np.minimum(cnt, 255)
    ok = cnt > 0
    for j, v in enumerate((sample(p4, xi, yi, 0) if p4 is not None else np.zeros(n, np.float32),
                           sample(p14, xi, yi, 0) if p14 is not None else np.zeros(n, np.float32),
                           rgb.min(1))):
        prof[j, ok] = np.clip(np.rint(np.bincount(b, weights=v, minlength=NB)[ok] / cnt[ok]), 0, 254)
    f["_prof"] = prof
    return f


def well(task):
    wid, x0, y0, img_path = task
    K = len(JOB["subs"])
    cells = [s.get(wid, "[]") for s in JOB["subs"]] + [JOB["base"].get(wid, "[]")]
    srcs = [[prep(c) for c in M._parse_curves(cell if isinstance(cell, str) else "[]", ValueError, "c")]
            for cell in cells]
    # resampled points of every curve (1 px, as the metric), for features and support
    smp = [[M._sample_curve([p for p, _, _ in cv])[0] if cv else np.zeros((0, 2)) for cv in src] for src in srcs]
    if JOB["split"] == "b12":
        sol = JOB["sol"]
        gt = flat(M._parse_curves(sol.at[wid, "curves"], ValueError, "gt"))
        zone = M._parse_zone(sol.at[wid, "zone"])
        blocks = []
        for ya in np.arange(np.floor(zone[:, 1].min() / W) * W, zone[:, 3].max(), W):
            zc = zone.copy()
            zc[:, 1], zc[:, 3] = np.maximum(zc[:, 1], ya), np.minimum(zc[:, 3], ya + W)
            zc = zc[zc[:, 3] > zc[:, 1]]
            if len(zc) and raw_windows(gt, flat([]), zc):
                blocks.append((int(ya), zc))
    else:
        ys = np.concatenate([s[:, 1] for src in smp for s in src if len(s)] or [np.zeros(0)])
        blocks = [(int(ya), None) for ya in np.unique(np.floor(ys / W) * W)]
    tab = EF.read_table(wid)
    p4, p14 = png(JOB["p4"], wid), png(JOB["p14"], wid)
    img = np.asarray(Image.open(img_path).convert("RGB")) if img_path and os.path.exists(img_path) else None
    rows, wins = [], {}
    for ya, zc in blocks:
        lo, hi = ya, ya + W
        band = []   # per source: (points in band +- 16 rows, curve label of each point)
        for k in range(K + 1):
            pts, lab = [], []
            for c, s in enumerate(smp[k]):
                m = (s[:, 1] >= lo - 16) & (s[:, 1] <= hi + 16)
                if m.any():
                    pts.append(s[m])
                    lab.append(np.full(m.sum(), c))
            band.append((cKDTree(np.concatenate(pts)), np.concatenate(lab)) if pts else None)
        wrow, F, pres = [], [], []
        for k in range(K + 1):
            for c, s in enumerate(smp[k]):
                m = (s[:, 1] >= lo) & (s[:, 1] <= hi)
                if m.sum() < 2:
                    continue
                piece = clip(srcs[k][c], lo, hi)
                if not piece:
                    continue
                P = s[m]
                f = feats(P, x0, y0, tab, p4, p14, img, ya)
                f.update(id=wid, ya=ya, src=k, c=c, dup_c=-1, dup_share=0.0)
                for j in range(K + 1):
                    if band[j] is None:
                        f[f"sup_{j}"] = 0.0
                        continue
                    tree, lab = band[j]
                    dd, ii = tree.query(P, k=6, distance_upper_bound=TAU)
                    ok = np.isfinite(dd)
                    if j == k:   # the same source: only its OTHER curves count
                        ok &= lab[np.minimum(ii, len(lab) - 1)] != c
                    f[f"sup_{j}"] = float(ok.any(1).mean())
                    if j == K:   # the base curve covering most of the piece
                        hits = lab[np.minimum(ii, len(lab) - 1)][ok]
                        own = np.repeat(np.arange(len(P)), ok.sum(1))
                        if len(hits):
                            u = np.unique(own * 100000 + hits)
                            cc, cnt = np.unique(u % 100000, return_counts=True)
                            best = int(np.argmax(cnt))
                            f["dup_c"], f["dup_share"] = int(cc[best]), float(cnt[best] / len(P))
                f["n_sup"] = sum(f[f"sup_{j}"] >= 0.5 for j in range(K) if j != k)
                if zc is not None:
                    res = raw_windows(gt, flat([piece]), zc)
                    ng = res[0][0] if res else 0
                    if res and res[0][1]:
                        F.append(res[0][2][0])
                        pres.append(True)
                    else:
                        F.append(np.zeros(ng))
                        pres.append(False)
                    f["present"] = pres[-1]
                else:
                    f["present"] = len(P) >= 50
                wrow.append(len(rows))
                rows.append(f)
        if zc is not None:
            ng = int(raw_windows(gt, flat([]), zc)[0][0])
            wins[(wid, ya)] = dict(ng=ng, rows=np.asarray(wrow, np.int64),
                                   F=np.asarray(F, np.float32).reshape(len(wrow), ng), present=np.asarray(pres, bool))
    return wid, rows, wins


def init(job):
    JOB.update(job)
    JOB["open"] = {}
    EF.JOB.update(zips=job["emb"], open={}, q=24.0)


def assign(F, ng, sel):
    """The metric's window score of the chosen pieces (bool mask over the window's rows, present ones count)."""
    Fs = F[sel]
    if not len(Fs):
        return 0.0
    return M._assign(Fs.astype(np.float64), ng, len(Fs))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--base", required=True)
    ap.add_argument("--chains", nargs="+", required=True)
    ap.add_argument("--split", default="b12", choices=["b12", "test"])
    ap.add_argument("--wells")
    ap.add_argument("--exclude")
    ap.add_argument("--jobs", type=int, default=32)
    a = ap.parse_args()
    kind = "eval" if a.split == "b12" else "subs"
    rd = lambda n: pd.read_csv(f"{DATA}/{kind}/{n}/submission.csv.zip", dtype={"id": str}).set_index("id")["curves"]
    subs, base = [rd(n) for n in a.chains], rd(a.base)
    job = dict(subs=subs, base=base, split=a.split, p4=sorted(glob.glob(f"{D4}/probs_{a.split}_*.zip")),
               p14=sorted(glob.glob(f"{D14}/probs_{a.split}_*.zip")), emb=sorted(glob.glob(f"{D14}/emb_{a.split}_*.zip")))
    assert job["p4"] and job["p14"] and job["emb"]
    if a.split == "b12":
        sol = pd.read_csv(f"{DATA}/train_curves_b12.csv", dtype={"id": str}).set_index("id")
        crops = pd.read_csv(f"{TRAIN}/crops.csv", dtype={"id": str}).set_index("id")
        job["sol"] = sol
        tasks = [(w, int(crops.loc[w, "x0"]), int(crops.loc[w, "y0"]), f"{TRAIN}/train_images_b12/{w}.tif")
                 for w in sol.index]
    else:
        paths = {os.path.basename(p)[:-4]: p for p in glob.glob(f"{DATA}/test_images_0*/*.tif")}
        tasks = [(w, 0, 0, paths.get(w)) for w in base.index]
    if a.wells:
        keep = set(open(a.wells).read().split())
        tasks = [t for t in tasks if t[0] in keep]
    if a.exclude:
        drop = set(open(a.exclude).read().split())
        tasks = [t for t in tasks if t[0] not in drop]
    sizes = {t[0]: len(base.get(t[0], "") or "") for t in tasks}
    tasks.sort(key=lambda t: -sizes[t[0]])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, wins = [], {}
    profs = []
    with get_context("fork").Pool(a.jobs, initializer=init, initargs=(job,)) as pool:
        for k, (wid, r, wn) in enumerate(pool.imap_unordered(well, tasks, chunksize=1)):
            off = len(rows)
            for f in r:
                profs.append(f.pop("_prof"))
            rows += r
            for key, v in wn.items():
                v["rows"] = v["rows"] + off
                wins[key] = v
            if (k + 1) % 100 == 0:
                print(f"  {k + 1}/{len(tasks)} wells", flush=True)
    df = pd.DataFrame(rows)
    for col in df.columns:
        if df[col].dtype == np.float64:
            df[col] = df[col].astype(np.float32)
    K = len(a.chains)
    if wins:
        w_idx = np.full(len(df), -1, np.int64)
        for i, v in enumerate(wins.values()):
            w_idx[v["rows"]] = i
            v["w_idx"] = i
        df["w_idx"] = w_idx
    df.to_parquet(out / "pieces.parquet", index=False)
    P = np.stack(profs) if profs else np.zeros((0, 4, NB), np.uint8)
    np.savez(out / "profiles.npz", p4=P[:, 0], p14=P[:, 1], ink=P[:, 2], n=P[:, 3])
    pd.DataFrame({"src": range(K + 1), "name": list(a.chains) + [f"BASE {a.base}"]}).to_csv(out / "sources.csv", index=False)
    mode = pd.read_csv(f"{TRAIN}/crops.csv", dtype={"id": str}).set_index("id")["mode"]
    wl = pd.DataFrame({"id": df.id.unique()})
    if a.split == "b12":
        wl["mode"] = mode.reindex(wl.id).values
        wb = f"{DATA}/rounds/win7_all415/wells.csv"   # n_gt_bucket from the round-7 extract (reporting only)
        if os.path.exists(wb):
            wl["n_gt_bucket"] = pd.read_csv(wb, dtype={"id": str}).set_index("id")["n_gt_bucket"].reindex(wl.id).values
    else:
        m = {os.path.basename(p)[:-4]: Image.open(p).mode for p in glob.glob(f"{DATA}/test_images_0*/*.tif")}
        wl["mode"] = wl.id.map(m)
    wl.to_csv(out / "wells.csv", index=False)
    print(f"{a.split}: {len(df)} pieces in {len(wins) or df.groupby(['id', 'ya']).ngroups} windows, "
          f"{df.id.nunique()} wells; pieces per window by source: "
          + "  ".join(f"{k}: {(df.src == k).sum() / max(1, df.groupby(['id', 'ya']).ngroups):.2f}" for k in range(K + 1)))
    if wins:
        with (out / "windows.pkl").open("wb") as f:
            pickle.dump(wins, f, protocol=pickle.HIGHEST_PROTOCOL)
        src = df.src.to_numpy()
        bs = pd.Series({key: assign(v["F"], v["ng"], (src[v["rows"]] == K) & v["present"]) for key, v in wins.items()})
        per = bs.groupby([k[0] for k in bs.index]).mean()
        pw = f"{DATA}/eval/{a.base}/per_well.csv"
        if os.path.exists(pw):
            off = pd.read_csv(pw, dtype={"id": str}).set_index("id")["score"].reindex(per.index)
            d = (per - off).abs()
            print(f"base pieces vs the base's official per-well scores: max |diff| {d.max():.2e}, mean {d.mean():.2e}, "
                  f"wells > 1e-4: {(d > 1e-4).sum()}")
        print(f"base: b12 {per.mean():.6f} over {len(per)} wells")


if __name__ == "__main__":
    main()
