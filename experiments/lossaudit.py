"""Unbiased audit of what a finished b12 file still loses (VM).

  python experiments/lossaudit.py table NAME --out TAG      per scored window: counts, score, weight, exact loss split
                                                            (geometry / missed / spurious), position in the scan;
                                                            per annotated and per predicted piece: partner, F, extent
  python experiments/lossaudit.py sample NAME --out TAG --n 40 --seed 0     windows drawn in proportion to the loss they
                                                            carry (systematic sampling), one picture each: scan |
                                                            annotation | ours; a pair has one colour in both panels,
                                                            missed = red, spurious = magenta, zone = black boxes
Everything goes to $ROGII_DATA/audit/TAG/.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from multiplicity import DATA, JOB, W, M, assign, fscore, mixed, modes_of, parse, read_sub, shares, wcurves, \
    zone_windows  # noqa: E402

PAL = [(0, 130, 200), (60, 180, 75), (245, 130, 48), (145, 30, 180), (0, 160, 160), (128, 128, 0), (170, 110, 40),
       (0, 0, 128), (0, 128, 128), (0, 100, 0), (90, 90, 90), (70, 130, 180), (120, 60, 0), (60, 60, 160)]


def one(i):
    wid, gt, pred, zone = JOB["rows"][i]
    zone = np.asarray(json.loads(zone), float).reshape(-1, 4)
    G_all, P_all = M._Parts(parse(gt)), M._Parts(parse(pred))
    zw = list(zone_windows(zone))
    top, bot = zone[:, 1].min(), zone[:, 3].max()
    # section edges: rows where every rectangle above has ended and others start below (inner edges only)
    ys = np.unique(zone[:, [1, 3]])
    wins, gs, ps = [], [], []
    for ya, zc in zw:
        Gw = wcurves(G_all, zc)
        if not Gw:
            continue
        Pw = wcurves(P_all, zc)
        G, P = [c for _, c in Gw], [c for _, c in Pw]
        n_g, n_p = len(G), len(P)
        pa, pb = shares(P, G)
        F = fscore(pa, pb)
        raw = F.copy()
        F[F < M.PAIR_F_MIN] = 0.0
        s, pairs, missed, spur, rr, cc = assign(F, n_g, n_p)
        D = pairs + .5 * missed + .5 * spur
        inner = ys[(ys > ya + 1) & (ys < ya + W - 1) & (ys > top + 1) & (ys < bot - 1)]
        wins.append(dict(id=wid, ya=ya, n_g=n_g, n_p=n_p, pairs=pairs, missed=missed, spur=spur, s=s, D=D,
                         lg=float((1 - F[rr, cc]).sum() / D) if pairs else 0.0, lm=.5 * missed / D, ls=.5 * spur / D,
                         zy0=float(zc[:, 1].min() - ya), zy1=float(zc[:, 3].max() - ya), nrect=len(zc),
                         inner=len(inner), nz=len(zone), top=float(top), bot=float(bot)))
        pg = np.full(n_g, -1)
        pg[cc] = rr
        pp = np.full(n_p, -1)
        pp[rr] = cc
        for k, (gi, c) in enumerate(Gw):
            x, y = c.pts[:, 0], c.pts[:, 1]
            gs.append(dict(id=wid, ya=ya, gi=gi, k=k, n=len(x), partner=int(pg[k]), slot=Pw[pg[k]][0] if pg[k] >= 0 else -1,
                           F=float(F[pg[k], k]) if pg[k] >= 0 else 0.0, best=float(raw[:, k].max()) if n_p else 0.0,
                           rec=float(pb[:, k].max()) if n_p else 0.0, x0=float(x.min()), x1=float(x.max()),
                           y0=float(y.min() - ya), y1=float(y.max() - ya), D=D))
        for k, (pi, c) in enumerate(Pw):
            x, y = c.pts[:, 0], c.pts[:, 1]
            ps.append(dict(id=wid, ya=ya, pi=pi, k=k, n=len(x), partner=int(pp[k]), gi=Gw[pp[k]][0] if pp[k] >= 0 else -1,
                           F=float(F[k, pp[k]]) if pp[k] >= 0 else 0.0, best=float(raw[k].max()), prec=float(pa[k].max()),
                           x0=float(x.min()), x1=float(x.max()), y0=float(y.min() - ya), y1=float(y.max() - ya), D=D))
    n = len(wins)
    for j, r in enumerate(wins):
        r.update(nwin=n, first=int(j == 0), last=int(j == n - 1), w=1.0 / n)
    return wins, gs, ps


def rows_of(name):
    sol = pd.read_csv(f"{DATA}/train_curves_b12.csv", dtype={"id": str})
    sub = read_sub(name, "b12").set_index("id").curves
    return [(w, g, sub.get(w, "[]"), z) for w, g, z in zip(sol.id, sol.curves, sol.zone)]


def cmd_table(a):
    JOB["rows"] = rows_of(a.name)
    with Pool(a.jobs) as pool:
        res = pool.map(one, range(len(JOB["rows"])), chunksize=1)
    d = f"{DATA}/audit/{a.out}"
    os.makedirs(d, exist_ok=True)
    w, g, p = (pd.DataFrame([x for r in res for x in r[k]]) for k in range(3))
    mode = pd.Series(modes_of(w.id.unique()), index=w.id.unique())
    w["mode"] = w.id.map(mode)
    w["w"] /= w.id.nunique()
    n_mode = mode.value_counts()
    mix = pd.Series({"RGB": .569, "1": .192, "P": .184, "RGBA": .051})
    w["wm"] = w.w * w["mode"].map(lambda m: mix[m] / mix.sum() * len(mode) / n_mode[m])
    for t, f in ((w, "win"), (g, "gt"), (p, "pred")):
        t.to_parquet(f"{d}/{f}.parquet")
    per = w.groupby("id").s.mean()
    print(f"== {a.name}: {per.mean():.6f} / {mixed(per, mode.reindex(per.index)):.6f}; {len(per)} wells, {len(w)} windows")
    w["L"] = 1 - w.s

    def split(key, label):
        t = w.groupby(key).apply(lambda q: pd.Series(dict(
            windows=len(q), weight=q.w.sum(), score=(q.w * q.s).sum() / q.w.sum(), loss=(q.w * q.L).sum(),
            geo=(q.w * q.lg).sum(), miss=(q.w * q.lm).sum(), spur=(q.w * q.ls).sum(), loss_mix=(q.wm * q.L).sum())),
            include_groups=False)
        print(f"-- by {label}\n{t.round(4).to_string()}")

    w["pos"] = np.select([w.nwin == 1, (w["first"] == 1), (w["last"] == 1), w.inner > 0], ["only", "first", "last", "inner edge"], "interior")
    w["rows"] = pd.cut(w.zy1 - w.zy0, [0, 200, 400, 800, 1200, 1599, 1700], right=False).astype(str)
    w["ng"] = pd.cut(w.n_g, [0, 1, 2, 4, 8, 16, 400]).astype(str)
    w["nw"] = pd.cut(w.nwin, [0, 2, 5, 10, 20, 50, 400]).astype(str)
    w["sb"] = pd.cut(w.s, [-.01, .001, .5, .7, .8, .9, .95, 1.0]).astype(str)
    for key, label in (("pos", "position"), ("rows", "zone rows in the window"), ("ng", "annotated curves in the window"),
                       ("nw", "scored windows of the well"), ("mode", "scan mode"), ("sb", "window score")):
        split(key, label)


# ---------------------------------------------------------------------------------------------------------- pictures
def draw(job):
    import cv2
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    wid, ya, info, fn, gt, pred, zone, gs, ps, size = job
    im = Image.open(f"{DATA}/train_images_b12/{wid}.tif")
    Wd, H = im.size
    zone = np.asarray(json.loads(zone), float).reshape(-1, 4)
    zr = zone[(zone[:, 3] > ya) & (zone[:, 1] < ya + W)]
    xa, xb = int(max(0, zr[:, 0].min() - 60)), int(min(Wd, zr[:, 2].max() + 60))
    pad = 120
    y0, y1 = max(0, ya - pad), min(H, ya + W + pad)
    s = min(size / (xb - xa), 1150 / (y1 - y0))
    base = np.asarray(im.crop((xa, y0, xb, y1)).convert("RGB"))
    small = cv2.resize(base, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    dim = (255 - (255 - small.astype(np.float32)) * .30).astype(np.uint8)

    def poly(img, parts, col, th):
        for q in parts:
            if q[:, 1].max() < y0 - 50 or q[:, 1].min() > y1 + 50:
                continue
            pts = np.rint((q - [xa, y0]) * s).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], False, col, th, cv2.LINE_AA)

    A, B = dim.copy(), dim.copy()
    for img in (A, B):
        for z in zone:
            cv2.rectangle(img, (int((z[0] - xa) * s), int((z[1] - y0) * s)), (int((z[2] - xa) * s), int((z[3] - y0) * s)),
                          (0, 0, 0), 1)
    G, P = parse(gt), parse(pred)
    for r in gs.itertuples():
        if r.partner >= 0:
            poly(A, G[r.gi], PAL[r.k % len(PAL)], 1)
    for r in gs.itertuples():
        if r.partner < 0:
            poly(A, G[r.gi], (230, 0, 0), 2)
    col = {r.gi: PAL[r.k % len(PAL)] for r in gs.itertuples()}
    for r in ps.itertuples():
        if r.partner >= 0:
            poly(B, P[r.pi], col[r.gi], 1)
    for r in ps.itertuples():
        if r.partner < 0:
            poly(B, P[r.pi], (255, 0, 220), 2)
    for img in (small, A, B):
        for y in (ya, ya + W):
            yy = int((y - y0) * s)
            cv2.line(img, (0, yy), (img.shape[1], yy), (0, 180, 255), 1)
    sep = np.zeros((small.shape[0], 5, 3), np.uint8)
    out = np.concatenate([small, sep, A, sep, B], 1)
    bar = np.full((22, out.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, info, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1, cv2.LINE_AA)
    out = np.concatenate([bar, out], 0)
    cv2.imwrite(fn, cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return fn


def cmd_sample(a):
    d = f"{DATA}/audit/{a.out}"
    w, g, p = (pd.read_parquet(f"{d}/{f}.parquet") for f in ("win", "gt", "pred"))
    w["L"] = w.w * (1 - w.s)
    if a.where:
        w = w.query(a.where)
    w = w.sort_values(["mode", "n_g", "id", "ya"]).reset_index(drop=True)
    c = w.L.cumsum().values
    rng = np.random.default_rng(a.seed)
    pick = np.unique(np.searchsorted(c, (np.arange(a.n) + rng.random()) * c[-1] / a.n))
    q = w.iloc[pick].reset_index(drop=True)
    q.to_csv(f"{d}/sample{a.seed}.csv", index_label="n")
    rows = {r[0]: r for r in rows_of(a.name)}
    jobs = []
    for i, r in q.iterrows():
        wid, gt, pred, zone = rows[r.id]
        pos = "only" if r.nwin == 1 else "first" if r["first"] else "last" if r["last"] else f"{int(r.ya // W)}"
        info = (f"#{i} {r.id} y{r.ya} {r['mode']} win {pos}/{r.nwin} g{r.n_g} p{r.n_p} pairs {r.pairs} miss {r.missed} "
                f"spur {r.spur}  S {r.s:.3f} (geo {r.lg:.2f} miss {r.lm:.2f} spur {r.ls:.2f}) share {r.L / c[-1] * 100:.2f}%")
        jobs.append((r.id, r.ya, info, f"{d}/s{a.seed}_{i:02d}.jpg", gt, pred, zone,
                     g[(g.id == r.id) & (g.ya == r.ya)], p[(p.id == r.id) & (p.ya == r.ya)], a.size))
        print(info)
    with Pool(min(a.jobs, 24)) as pool:
        pool.map(draw, jobs, chunksize=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "sample"])
    ap.add_argument("name")
    ap.add_argument("--out", default="")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=520)
    ap.add_argument("--where", default="")
    ap.add_argument("--jobs", type=int, default=60)
    a = ap.parse_args()
    a.out = a.out or a.name
    globals()[f"cmd_{a.cmd}"](a)
