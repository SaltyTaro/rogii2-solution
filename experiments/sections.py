"""Section boundaries: a scan often holds several log sections one below the other (main pass, repeat section, a
second run; the depth scale starts again). Annotators trace every section's curves as curves of their own, with
their own zone rectangles, so at a section boundary every annotated curve ends and new ones start. A predicted
curve that runs through the boundary is ONE curve against two annotated ones in that 1,600-row window: it pairs with
the longer half and the other half is missed (b12: the 154 windows with such a boundary score 0.66, the rest 0.91).

  python experiments/sections.py gaps [BATCH]            annotation: row bands nobody annotated, split or bridged
  python experiments/sections.py oracle NAME             b12 eval NAME cut at the annotated boundaries (label oracle)
  python experiments/sections.py extract NAME --out TAG [--tag test]    bands of a file (rows no curve has) + features
  python experiments/sections.py fit NAME TAG            OOF classifier boundary / page gap, cuts applied, official score
  python experiments/sections.py apply NAME TAG SUB TAGT --out NEW --thr T

A cut moves the part of a curve below the band (inside the band's window) into a curve of its own; nothing else
changes, and every other window scores exactly as before.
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
import multiplicity as MU  # noqa: E402
from multiplicity import DATA, MAIN, M, W, parse, mixed, modes_of, read_sub, score_b12, write_sub  # noqa: E402

JOB = {}
RULE = os.environ.get("SEC_RULE", "1") != "0"


def rows_of(parts):
    return [(int(np.floor(p[:, 1].min())), int(np.ceil(p[:, 1].max()))) for p in parts]


def bands_of(curves, min_len=8):
    """Row bands inside the curves' depth range that no curve has a point in (from the parts' row ranges)."""
    ext = [rows_of(c) for c in curves]
    y0 = min(a for r in ext for a, b in r)
    y1 = max(b for r in ext for a, b in r)
    cov = np.zeros(y1 - y0 + 2, np.int32)
    for r in ext:
        for a, b in r:
            cov[a - y0:b - y0 + 1] += 1
    e = np.flatnonzero(np.diff((cov[:-1] == 0).astype(np.int8), prepend=0, append=0))
    return [(int(a + y0), int(b + y0 - 1)) for a, b in zip(e[::2], e[1::2]) if b - a >= min_len], ext


def gt_bands(cell):
    """Bands of the annotation with what the curves do there: cross (same curve above and below), end, start."""
    cs = parse(cell)
    if not cs:
        return []
    bands, ext = bands_of(cs)
    top = np.array([min(a for a, b in r) for r in ext])
    bot = np.array([max(b for a, b in r) for r in ext])
    out = []
    for a, b in bands:
        cross = int(((top < a) & (bot > b)).sum())
        end = int(((bot >= a - 60) & (bot <= a)).sum())
        start = int(((top <= b + 60) & (top >= b)).sum())
        kind = ("null" if cross and not end and not start else "split" if not cross and end and start
                else "ends" if not cross else "mixed")
        out.append(dict(a=a, b=b, len=b - a + 1, cross=cross, end=end, start=start, kind=kind, ncurves=len(cs)))
    return out


def cut_rows(p, lo, hi):
    """Runs of the vertices of p with lo <= y <= hi (no interpolation: traces are dense)."""
    ins = (p[:, 1] >= lo) & (p[:, 1] <= hi)
    if ins.all():
        return [p]
    if not ins.any():
        return []
    e = np.flatnonzero(np.diff(np.concatenate([[0], ins.astype(np.int8), [0]])))
    return [p[s:t] for s, t in zip(e[::2], e[1::2]) if t - s >= 2]


def zone_bounds(zone, tol=30, far=1500):
    """Section boundaries of an annotated well from its zone rectangles: rows where rectangles end and others start
    right below, as (a, b, x0, x1): the last row of the upper section, the first of the lower, the tracks' x range."""
    z = np.asarray(json.loads(zone) if isinstance(zone, str) else zone, float).reshape(-1, 4)
    out = []
    used = np.zeros(len(z), bool)
    for i in np.argsort(z[:, 3]):
        if used[i]:
            continue
        up = np.flatnonzero(np.abs(z[:, 3] - z[i, 3]) <= tol)              # rectangles ending with this one
        used[up] = True
        a = z[up, 3].min()
        dn = np.flatnonzero((z[:, 1] >= a - 5) & (z[:, 1] <= z[up, 3].max() + far))
        if not len(dn):
            continue
        b0 = z[dn, 1].min()
        dn = dn[z[dn, 1] <= b0 + tol]                                       # the rectangles that start first below
        x0, x1 = min(z[up, 0].min(), z[dn, 0].min()), max(z[up, 2].max(), z[dn, 2].max())
        out.append((float(np.floor(a)), float(np.ceil(z[dn, 1].max())), float(x0), float(x1)))
    return out


def split_cell(cell, bands, cap=M.MAX_CURVES):
    """Cut every curve that has points above and below a band (a, b[, x0, x1]) inside the band's window: the part
    below goes to a new curve (with x0, x1: only curves that lie in that x range at the band). Returns (cell, curves
    cut). Bands that touch their window's border need nothing."""
    import slotpack
    curves = parse(cell)
    by_win, n = {}, 0
    for band in sorted(bands):
        a, b = band[0], band[1]
        ya = int(a // W) * W
        if b >= ya + W - 1 or a <= ya or ya in by_win:
            continue
        twins = []
        for k, parts in enumerate(curves):
            up = any(((p[:, 1] >= ya) & (p[:, 1] <= a)).any() for p in parts)
            dn = any(((p[:, 1] >= b) & (p[:, 1] < ya + W)).any() for p in parts)
            if not (up and dn):
                continue
            if len(band) > 2:
                xs = np.concatenate([p[(p[:, 1] >= a - 200) & (p[:, 1] <= b + 200), 0] for p in parts])
                if not len(xs) or np.median(xs) < band[2] - 20 or np.median(xs) > band[3] + 20:
                    continue
            keep, low = [], []
            for p in parts:
                keep += cut_rows(p, -1e9, a) + cut_rows(p, ya + W, 1e9)
                low += cut_rows(p, b, ya + W - 1)
            if low:
                curves[k] = keep
                twins.append(low)
        if twins:
            by_win[ya] = twins
            n += len(twins)
    if not n:
        return cell, 0
    extra = [[] for _ in range(max(len(v) for v in by_win.values()))]
    for ya in sorted(by_win):
        for k, low in enumerate(by_win[ya]):
            extra[k].extend(low)
    out = [c for c in curves if c] + extra
    if len(out) > cap:
        out, _, m = slotpack.pack(out, None, 0)
        if m > cap:
            return cell, 0
    return slotpack.to_cell(out), n


def _split_job(item):
    wid, cell, bands = item
    if not bands:
        return wid, cell, 0
    c, n = split_cell(cell, bands)
    return wid, c, n


def with_splits(sub, bands, jobs=48):
    """sub: DataFrame id, curves; bands: dict id -> list of (a, b)."""
    with Pool(jobs) as pool:
        res = pool.map(_split_job, [(w, c, bands.get(w)) for w, c in zip(sub.id, sub.curves)], chunksize=4)
    return pd.DataFrame({"id": [r[0] for r in res], "curves": [r[1] for r in res]}), sum(r[2] for r in res)


# ------------------------------------------------------------------------------------------ detector -> cuts
EVERY = int(os.environ.get("SEC_EVERY", 1))     # use every N-th detector row (what a coarser scan would give)


def segments(rows, p, thr, pad=24, join=40):
    """Runs of detector rows with p >= thr (joined when <= join rows apart) -> (lo, hi) row intervals, padded."""
    rows, p = rows[::EVERY], p[::EVERY]
    k = np.flatnonzero(p >= thr)
    if not len(k):
        return []
    r = rows[k]
    cut = np.flatnonzero(np.diff(r) > join)
    s = np.concatenate([[0], cut + 1])
    e = np.concatenate([cut, [len(r) - 1]])
    return [(int(r[i] - pad), int(r[j] + pad), float(p[k[i]:k[j] + 1].max())) for i, j in zip(s, e)]


def own_gap(parts, lo, hi, min_gap=4):
    """The widest run of rows without a point of this curve that meets [lo, hi]: (last row above, first row below),
    or None when the curve is dense there."""
    ys = np.concatenate([p[(p[:, 1] >= lo - 150) & (p[:, 1] <= hi + 150), 1] for p in parts])
    if len(ys) < 2:
        return None
    ys = np.unique(np.rint(ys))
    d = np.diff(ys)
    ok = (d >= min_gap) & (ys[1:] >= lo) & (ys[:-1] <= hi)
    if not ok.any():
        return None
    k = int(np.argmax(np.where(ok, d, 0)))
    return float(ys[k]), float(ys[k + 1])


def cut_cell(cell, segs, dark=None, cap=M.MAX_CURVES):
    """Cut the curves that run through a detected section boundary (lo, hi[, p]): every curve inside its own gap
    there, a curve without a gap at the row most curves break at (else the darkest row = the ruled line, else the
    middle). The part below, inside the window, becomes a curve of its own. Returns (cell, curves cut)."""
    import slotpack
    curves = parse(cell)
    by_win, n = {}, 0
    for seg in sorted(segs):
        lo, hi = seg[0], seg[1]
        cross = []
        for k, parts in enumerate(curves):
            if (any(((p[:, 1] >= lo - 150) & (p[:, 1] < lo)).any() for p in parts)
                    and any(((p[:, 1] > hi) & (p[:, 1] <= hi + 150)).any() for p in parts)):
                cross.append(k)
        if not cross:
            continue
        gaps = {k: part_gap(curves[k], lo, hi) for k in cross}
        mids = [0.5 * (g[0] + g[1]) for g in gaps.values() if g]
        if mids:
            r0 = float(np.median(mids))
        elif dark is not None and hi > lo:
            a0, b0 = max(int(lo), 0), min(int(hi) + 1, len(dark))
            r0 = float(a0 + int(np.argmax(dark[a0:b0]))) if b0 > a0 else 0.5 * (lo + hi)
        else:
            r0 = 0.5 * (lo + hi)
        for k in cross:
            a, b = gaps[k] if gaps[k] else (np.floor(r0), np.floor(r0) + 1)
            ya = int(a // W) * W
            if b >= ya + W - 1 or a <= ya:
                continue                      # the cut falls on a window border: the windows separate the pieces
            keep, low = [], []
            for p in curves[k]:
                keep += cut_rows(p, -1e9, a) + cut_rows(p, ya + W, 1e9)
                low += cut_rows(p, b, ya + W - 1)
            if low and keep:
                curves[k] = keep
                by_win.setdefault(ya, []).append(low)
                n += 1
    if not n:
        return cell, 0
    extra = [[] for _ in range(max(len(v) for v in by_win.values()))]
    for ya in sorted(by_win):
        for k, low in enumerate(by_win[ya]):
            extra[k].extend(low)
    out = [c for c in curves if c] + extra
    if len(out) > cap:
        out, _, m = slotpack.pack(out, None, 0)
        if m > cap:
            return cell, 0
    return slotpack.to_cell(out), n


def _cut_job(item):
    wid, cell, scan_dir, thr = item
    f = f"{scan_dir}/{wid}.npz"
    if not isinstance(cell, str) or not os.path.exists(f):
        return wid, cell, 0, 0
    z = np.load(f)
    segs = segments(z["rows"], z["p"].astype(np.float32), thr)
    if not segs:
        return wid, cell, 0, 0
    c, n = cut_cell(cell, segs, z["dark"])
    return wid, c, n, len(segs)


def with_cuts(sub, scan_dir, thr, jobs=48):
    with Pool(jobs) as pool:
        res = pool.map(_cut_job, [(w, c, scan_dir, thr) for w, c in zip(sub.id, sub.curves)], chunksize=4)
    return (pd.DataFrame({"id": [r[0] for r in res], "curves": [r[1] for r in res]}), sum(r[2] for r in res),
            sum(r[3] for r in res), sum(r[2] > 0 for r in res))


def cmd_cuts(a):
    sub = read_sub(a.name, "b12")
    base = score_b12(sub)
    mode = pd.Series(modes_of(base.index), index=base.index)
    print(f"base {a.name}: {base.mean():.6f} / {mixed(base, mode.values):.6f}")
    lock = set(open(a.wells).read().split()) if os.path.exists(a.wells) else None
    best = None
    for thr in a.thr:
        s, n, nseg, nw = with_cuts(sub, f"{MAIN}/secdet/scan_b12{a.tag}", thr, a.jobs)
        per = score_b12(s)
        d = report(f"thr {thr:.2f}: {nseg} detections, {n} curves cut in {nw} wells", per, base, mode)
        if lock:
            report("    lock-box", per[per.index.isin(lock)], base[base.index.isin(lock)], mode)
        if thr == a.thr[0]:
            print("   top wells:", d.sort_values(ascending=False).head(8).round(3).to_dict())
            print("   worst wells:", d.sort_values().head(8).round(3).to_dict())
        if best is None or per.mean() > best[0]:
            best = (per.mean(), thr, s)
    if a.out:
        write_sub(best[2], f"{DATA}/eval/{a.out}/submission.csv.zip")
        print(f"wrote eval/{a.out} (thr {best[1]})")


def cmd_apply(a):
    sub = read_sub(a.name, "test")
    s, n, nseg, nw = with_cuts(sub, f"{MAIN}/secdet/scan_test{a.tag}", a.thr[0], a.jobs)
    write_sub(s, f"{MAIN}/subs/{a.out}/submission.csv.zip")
    ch = int((s.curves.values != sub.curves.values).sum())
    nc0 = sub.curves.map(lambda c: len(json.loads(c))).sum()
    nc1 = s.curves.map(lambda c: len(json.loads(c))).sum()
    print(f"== {a.name} -> subs/{a.out} at thr {a.thr[0]}: {nseg} detections, {n} curves cut in {nw} wells; cells "
          f"changed {ch}; curves {nc0} -> {nc1}; max curves per well {s.curves.map(lambda c: len(json.loads(c))).max()}")


# ------------------------------------------------------------------- candidates + features (second stage)
def cover(curves, H):
    """Curves present per row, from the parts' row ranges (a part has no gap)."""
    d = np.zeros(H + 2, np.int32)
    for parts in curves:
        r = sorted(rows_of(parts))
        cur_a, cur_b = r[0]
        merged = []
        for a, b in r[1:]:
            if a <= cur_b + 1:
                cur_b = max(cur_b, b)
            else:
                merged.append((cur_a, cur_b))
                cur_a, cur_b = a, b
        merged.append((cur_a, cur_b))
        for a, b in merged:
            a, b = max(a, 0), min(b, H)
            if b >= a:
                d[a] += 1
                d[b + 1] -= 1
    return np.cumsum(d)[:H + 1]


def part_gap(parts, lo, hi, min_gap=3, reach=150):
    """The widest run of rows that no part of this curve covers and that meets [lo, hi]: (last covered row above,
    first covered row below); None when the curve is covered throughout or does not reach both sides."""
    a0, b0 = int(lo - reach), int(hi + reach)
    c = np.zeros(b0 - a0 + 1, bool)
    for a, b in rows_of(parts):
        a, b = max(a, a0), min(b, b0)
        if b >= a:
            c[a - a0:b - a0 + 1] = True
    if not c[:int(lo) - a0].any() or not c[int(hi) - a0 + 1:].any():
        return None
    e = np.flatnonzero(np.diff(np.concatenate([[1], c.astype(np.int8), [1]])))
    best = None
    for s_, t_ in zip(e[::2], e[1::2]):          # uncovered runs [s_, t_) in local rows
        ga, gb = s_ + a0 - 1, t_ + a0
        if t_ - s_ >= min_gap and gb >= lo and ga <= hi and ga >= a0 and gb <= b0:
            if best is None or gb - ga > best[1] - best[0]:
                best = (float(ga), float(gb))
    return best


def x_at(sp, r0, r1):
    """Median x of a sampled curve in rows [r0, r1] (nan if none)."""
    i, j = np.searchsorted(sp.ys, r0, "left"), np.searchsorted(sp.ys, r1, "right")
    return float(np.median(sp.pts[sp.order[i:j], 0])) if j > i else np.nan


def well_cands(item):
    """Candidate boundaries of one well with features (and labels from the zone when given)."""
    from scipy.ndimage import maximum_filter1d
    wid, cell, scan_dir, zone, thr_lo = item
    f = f"{scan_dir}/{wid}.npz"
    if not isinstance(cell, str) or not os.path.exists(f):
        return []
    curves = parse(cell)
    if not curves:
        return []
    z = np.load(f)
    rows, p, dark, H = z["rows"], z["p"].astype(np.float32), z["dark"], int(z["H"])
    cov = cover(curves, H)
    ref = maximum_filter1d(cov, 601, mode="nearest")
    low = (cov <= 0.2 * ref) & (ref >= 2)
    e = np.flatnonzero(np.diff(np.concatenate([[0], low.astype(np.int8), [0]])))
    cands = [(int(a) - 2, int(b) + 1, "band") for a, b in zip(e[::2], e[1::2]) if 6 <= b - a <= 700]
    cands += [(lo, hi, "cnn") for lo, hi, _ in segments(rows, p, thr_lo, pad=20)]
    cands.sort()
    merged = []
    for lo, hi, src in cands:
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi), merged[-1][2] | {src})
        else:
            merged.append((lo, hi, {src}))
    P = M._Parts(curves)
    out = []
    nb = len([m for m in merged if "band" in m[2]])
    band_len = np.array([hi - lo for lo, hi, src in merged if "band" in src] or [0])
    zb = zone_bounds(zone) if isinstance(zone, str) else None
    zr = np.asarray(json.loads(zone), float).reshape(-1, 4) if isinstance(zone, str) else None
    for ci, (lo, hi, src) in enumerate(merged):
        lo, hi = max(lo, 1), min(hi, H - 2)
        if hi <= lo:
            continue
        cross = [k for k in range(len(curves)) if P.ymin[k] < lo and P.ymax[k] > hi
                 and np.searchsorted(P.curves[k].ys, lo, "left") > np.searchsorted(P.curves[k].ys, lo - 150, "left")
                 and np.searchsorted(P.curves[k].ys, hi + 150, "right") > np.searchsorted(P.curves[k].ys, hi, "right")]
        gaps = {k: part_gap(curves[k], lo, hi) for k in cross}
        mids = [0.5 * (g[0] + g[1]) for g in gaps.values() if g]
        a0, b0 = max(int(lo), 0), min(int(hi) + 1, len(dark))
        dk = dark[a0:b0].astype(float)
        if mids:
            r0 = float(np.median(mids))
        elif len(dk):
            r0 = float(a0 + int(np.argmax(dk)))
        else:
            r0 = 0.5 * (lo + hi)
        dxs, rel, glen = [], [], []
        for k in cross:
            g = gaps[k] if gaps[k] else (np.floor(r0) - 1, np.floor(r0) + 2)
            sp = P.curves[k]
            xa, xb = x_at(sp, g[0] - 6, g[0]), x_at(sp, g[1], g[1] + 6)
            if np.isnan(xa) or np.isnan(xb):
                continue
            i, j = np.searchsorted(sp.ys, g[0] - 120, "left"), np.searchsorted(sp.ys, g[1] + 120, "right")
            xs = sp.pts[sp.order[i:j], 0]
            sc = float(np.percentile(xs, 75) - np.percentile(xs, 25)) if len(xs) > 10 else 0.0
            dxs.append(abs(xb - xa))
            rel.append(abs(xb - xa) / (sc + 3.0))
            glen.append(g[1] - g[0])
        ends = int(((P.ymax >= lo - 60) & (P.ymax <= hi)).sum())
        starts = int(((P.ymin >= lo) & (P.ymin <= hi + 60)).sum())
        k0, k1 = np.searchsorted(rows, lo), np.searchsorted(rows, hi, "right")
        pp = p[k0:k1] if k1 > k0 else p[max(k0 - 1, 0):k0 + 1]
        loc = dark[max(a0 - 300, 0):b0 + 300].astype(float)
        dxs, rel, glen = np.array(dxs), np.array(rel), np.array(glen)
        ng = sum(1 for g in gaps.values() if g)
        ft = dict(id=wid, ci=ci, lo=lo, hi=hi, r0=r0, len=hi - lo, is_band=int("band" in src), is_cnn=int("cnn" in src),
                  pmax=float(pp.max()) if len(pp) else 0.0, pmean=float(pp.mean()) if len(pp) else 0.0,
                  ncross=len(cross), ngap=ng, fgap=ng / max(len(cross), 1), nend=ends, nstart=starts,
                  covmin=float(cov[a0:b0].min()) if b0 > a0 else 0.0, covref=float(ref[a0:b0].max()) if b0 > a0 else 0.0,
                  dx_med=float(np.median(dxs)) if len(dxs) else -1.0, dx_mean=float(dxs.mean()) if len(dxs) else -1.0,
                  dx_f8=float((dxs > 8).mean()) if len(dxs) else -1.0, dx_f20=float((dxs > 20).mean()) if len(dxs) else -1.0,
                  rel_med=float(np.median(rel)) if len(rel) else -1.0, rel_f1=float((rel > 1).mean()) if len(rel) else -1.0,
                  gap_med=float(np.median(glen)) if len(glen) else -1.0,
                  dk_max=float(dk.max()) if len(dk) else 0.0, dk_min=float(dk.min()) if len(dk) else 0.0,
                  dk_loc90=float(np.percentile(loc, 90)) if len(loc) else 0.0,
                  dk_white=float((dk < 3).mean()) if len(dk) else 0.0,
                  pos=r0 / max(H, 1), below=(H - r0) / max(H, 1), below_rows=H - r0, H=H, wbands=nb,
                  blen_med=float(np.median(band_len)), blen_rel=(hi - lo) / (float(np.median(band_len)) + 1.0),
                  ncurves=len(curves), inwin=int(int(lo // W) == int(hi // W)))
        if zb is not None:
            y = int(any(a - 30 <= r0 <= b + 30 for a, b, _, _ in zb))
            inz = int(zr[:, 1].min() + 100 <= r0 <= zr[:, 3].max() - 100)
            ft.update(y=y, inz=inz)
        out.append(ft)
    # how often the detector fires in this well, and where this candidate ranks: a boundary comes once or twice
    pm = np.array([f["pmax"] for f in out])
    jump = np.array([f["pmax"] * max(f["rel_f1"], 0.0) for f in out])
    for k, ft in enumerate(out):
        o = np.delete(pm, k)
        ft.update(w_n2=int((pm >= .2).sum()), w_n5=int((pm >= .5).sum()), w_n9=int((pm >= .9).sum()),
                  w_rank=int((pm > pm[k]).sum()), w_next=float(o.max()) if len(o) else 0.0,
                  w_jrank=int((jump > jump[k]).sum()), w_fire=float((p >= .5).mean()), w_fire2=float((p >= .2).mean()))
    return out


def cmd_extract(a):
    test = a.kind == "test"
    sub = read_sub(a.name, "test" if test else "b12")
    scan = f"{MAIN}/secdet/scan_{'test' if test else 'b12'}{a.tag}"
    zone = {}
    if not test:
        sol = pd.read_csv(f"{DATA}/train_curves_b12.csv", dtype={"id": str}, usecols=["id", "zone"])
        zone = dict(zip(sol.id, sol.zone))
    items = [(w, c, scan, zone.get(w), a.lo) for w, c in zip(sub.id, sub.curves)]
    order = np.argsort([-len(i[1]) if isinstance(i[1], str) else 0 for i in items])
    with Pool(a.jobs) as pool:
        res = pool.map(well_cands, [items[k] for k in order], chunksize=1)
    df = pd.DataFrame([x for r in res for x in r])
    d = f"{MAIN}/secdet/cands_{a.out}"
    os.makedirs(d, exist_ok=True)
    df.to_parquet(f"{d}/cands.parquet")
    print(f"== {a.name}: {len(df)} candidates in {df.id.nunique()} wells -> {d}/cands.parquet; with crossing curves "
          f"{(df.ncross > 0).sum()}")
    if not test:
        z = df[(df.inz == 1) & (df.ncross > 0)]
        print(f"in zone with crossing curves: {len(z)}, boundaries {int(z.y.sum())}; by source:",
              z.groupby(["is_band", "is_cnn"]).y.agg(["size", "sum"]).to_dict("index"))
        zb = pd.read_parquet(f"{DATA}/eval/{a.name}/zone_bounds.parquet") if os.path.exists(
            f"{DATA}/eval/{a.name}/zone_bounds.parquet") else None
        if zb is not None:
            hit = 0
            for r in zb.itertuples():
                c = df[(df.id == r.id) & (df.r0 >= r.a - 24) & (df.r0 <= r.b + 24)]
                hit += len(c) > 0
            print(f"zone boundaries with a candidate: {hit} of {len(zb)}")


def window_score(G, curves, zc):
    P = [c for _, c in MU.wcurves(M._Parts(curves), zc)] if curves else []
    if not P:
        return 0.0
    pa, pb = MU.shares(P, G)
    F = MU.fscore(pa, pb)
    F[F < M.PAIR_F_MIN] = 0.0
    return MU.assign(F, len(G), len(P))[0]


def well_gains(item):
    """What each candidate cut changes: the score of its window(s) with the cut minus without, / the well's windows."""
    import slotpack
    wid, cell, gt, zone, scan_dir, cands = item
    curves = parse(cell)
    G_all = M._Parts(parse(gt))
    z = np.asarray(json.loads(zone), float).reshape(-1, 4)
    wz = {}
    nwin = 0
    for ya, zc in MU.zone_windows(z):
        G = [c for _, c in MU.wcurves(G_all, zc)]
        if G:
            nwin += 1
            wz[ya] = (zc, G)
    dark = np.load(f"{scan_dir}/{wid}.npz")["dark"]
    out, base = [], {}

    def clip(cs, ya):
        r = [[q for p in c for q in MU.clip_part(p, ya, ya + W)] for c in cs]
        return [c for c in r if c]

    for ci, lo, hi in cands:
        yas = [y for y in sorted({int(lo // W) * W, int(hi // W) * W}) if y in wz]
        g = 0.0
        if yas:
            near = [[q for p in c for q in MU.clip_part(p, yas[0] - W, yas[-1] + 2 * W)] for c in curves]
            near = [c for c in near if c]
            new, n = cut_cell(slotpack.to_cell(near), [(lo, hi, 1.0)], dark, cap=10 ** 6)
            if n:
                new = parse(new)
                for ya in yas:
                    zc, G = wz[ya]
                    if ya not in base:
                        base[ya] = window_score(G, clip(curves, ya), zc)
                    g += window_score(G, clip(new, ya), zc) - base[ya]
        out.append(dict(id=wid, ci=ci, gain=g / max(nwin, 1), nwin=nwin))
    return out


def cmd_gain(a):
    f = f"{MAIN}/secdet/cands_{a.out}/cands.parquet"
    df = pd.read_parquet(f).drop(columns=["gain", "nwin"], errors="ignore")
    sol = pd.read_csv(f"{DATA}/train_curves_b12.csv", dtype={"id": str}).set_index("id")
    sub = read_sub(a.name, "b12").set_index("id").curves
    scan = f"{MAIN}/secdet/scan_b12{a.tag}"
    z = df[(df.inz == 1) & (df.ncross > 0)]
    items = [(w, sub[w], sol.curves[w], sol.zone[w], scan, list(zip(v.ci, v.lo.astype(float), v.hi.astype(float))))
             for w, v in z.groupby("id")]
    items.sort(key=lambda t: -len(t[1]) * len(t[5]))
    with Pool(a.jobs) as pool:
        res = pool.map(well_gains, items, chunksize=1)
    g = pd.DataFrame([x for r in res for x in r])
    df = df.merge(g, on=["id", "ci"], how="left")
    df.to_parquet(f)
    n = len(sub)
    k = df[df.gain.notna()]
    print(f"== {a.name}: {len(k)} candidates; gain > 0: {(k.gain > 1e-9).sum()}, < 0: {(k.gain < -1e-9).sum()}, none: "
          f"{(k.gain.abs() <= 1e-9).sum()}; sum of gains {k.gain[k.gain > 0].sum() / n:+.6f}, of losses "
          f"{k.gain[k.gain < 0].sum() / n:+.6f}; labelled boundaries: gain > 0 {(k[k.y == 1].gain > 1e-9).mean():.2f}, others "
          f"{(k[k.y == 0].gain > 1e-9).mean():.3f}")


def cmd_gfit(a):
    """Cost-sensitive gate: y = the cut helps, weight = |gain|. Rows of several files of the same wells may train
    together (--rows); folds are by well, the decision and the score are for a.name's candidates (--out)."""
    rows = []
    for t in dict.fromkeys([a.out] + (a.rows or [])):
        x = pd.read_parquet(f"{MAIN}/secdet/cands_{t}/cands.parquet")
        rows.append(x[x.gain.notna()].assign(src=t))
    R = pd.concat(rows, ignore_index=True)
    sub = read_sub(a.name, "b12")
    base = score_b12(sub)
    mode = pd.Series(modes_of(base.index), index=base.index)
    lock = set(open(a.wells).read().split())
    scan = f"{MAIN}/secdet/scan_b12{a.tag}"
    print(f"base {a.name}: {base.mean():.6f} / {mixed(base, mode.values):.6f}; rows {R.groupby('src').size().to_dict()}")
    pr = np.zeros(len(R))
    for part in range(3):                        # three partitions of the wells into folds
        fold = MU.folds_of(R.id.values, 5, part)
        for k in range(5):
            pr[fold == k] += gate(R[fold != k], R[fold == k], a.seeds) / 3
    R["p2"] = pr
    z = R[R.src == a.out].reset_index(drop=True)
    n = len(base)
    print("label oracle (sum of positive gains):", round(z.gain[z.gain > 0].sum() / n, 6))
    for thr in a.thr:
        k = z[z.p2 >= thr]
        s, nc = with_cuts2(sub, cut_rows_of(z, thr), scan, a.jobs)
        per = score_b12(s)
        report(f"gain gate thr {thr:.2f}: {len(k)} cuts (+{(k.gain > 1e-9).sum()} / -{(k.gain < -1e-9).sum()}; predicted "
               f"{k.gain.sum() / n:+.6f}), {nc} curves", per, base, mode)
        report("    lock-box", per[per.index.isin(lock)], base[base.index.isin(lock)], mode)
    z.to_parquet(f"{MAIN}/secdet/cands_{a.out}/goof.parquet")


def cmd_gapply(a):
    """The gain gate fitted on every b12 row (--rows tags) and applied to a test file: sections.py gapply SUB --tagt
    TEST_CANDS --new NAME --rows ... --thr T."""
    R = pd.concat([pd.read_parquet(f"{MAIN}/secdet/cands_{t}/cands.parquet") for t in a.rows], ignore_index=True)
    R = R[R.gain.notna() & (R.gain.abs() > 1e-9)]
    te = pd.read_parquet(f"{MAIN}/secdet/cands_{a.tagt}/cands.parquet")
    te = te[te.ncross > 0].reset_index(drop=True)
    te["p2"] = gate(R, te, a.seeds)
    sub = read_sub(a.name, "test")
    scan = f"{MAIN}/secdet/scan_test{a.tag}"
    s, n = with_cuts2(sub, cut_rows_of(te, a.thr[0]), scan, a.jobs)
    write_sub(s, f"{MAIN}/subs/{a.new}/submission.csv.zip")
    te.to_parquet(f"{MAIN}/subs/{a.new}/cands_pred.parquet")
    k = te[te.p2 >= a.thr[0]]
    k = k[k.pmax >= 0.5]
    k = k[k.groupby("id").p2.rank(ascending=False, method="first") <= 2]
    m = pd.read_csv(f"{MAIN}/test_modes.csv", dtype=str).set_index("id")["mode"]
    nc0, nc1 = (x.curves.map(lambda c: len(json.loads(c))) for x in (sub, s))
    print(f"== {a.name} -> subs/{a.new} at thr {a.thr[0]}: {len(te)} candidates, {len(k)} cuts in {k.id.nunique()} of "
          f"{len(sub)} wells, {n} curves cut; cells changed {int((s.curves.values != sub.curves.values).sum())}; "
          f"curves {int(nc0.sum())} -> {int(nc1.sum())}, max per well {int(nc1.max())}")
    print("cut wells by mode:", (k.drop_duplicates("id").id.map(m).value_counts() / m.value_counts()).round(3).to_dict())
    print("cuts per cut well:", k.groupby("id").size().value_counts().sort_index().to_dict())
    for t in a.rows:
        g = f"{MAIN}/secdet/cands_{t}/goof.parquet"
        if os.path.exists(g):
            g = pd.read_parquet(g)
            g = g[g.p2 >= a.thr[0]]
            print(f"b12 {t} (in zone, out of fold): {len(g)} cuts in {g.id.nunique()} of 415 wells")


FEATS = ["len", "is_band", "is_cnn", "pmax", "pmean", "ncross", "ngap", "fgap", "nend", "nstart", "covmin", "covref",
         "dx_med", "dx_mean", "dx_f8", "dx_f20", "rel_med", "rel_f1", "gap_med", "dk_max", "dk_min", "dk_loc90",
         "dk_white", "pos", "below", "below_rows", "H", "wbands", "blen_med", "blen_rel", "ncurves", "w_n2", "w_n5",
         "w_n9", "w_rank", "w_next", "w_jrank", "w_fire", "w_fire2"]


def gbm2(seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10,
                                          l2_regularization=1.0, random_state=seed)


def gate(tr, te, seeds):
    """P(the cut helps) for te, fitted on tr (rows with a measured gain, weight |gain|): the mean of two boosted models
    and extra trees over several seeds (every single model peaks at another cut-off, the mean is flat from .4 to .6)."""
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    tr = tr[tr.gain.abs() > 1e-9]
    y, w = (tr.gain > 0).astype(int), np.minimum(tr.gain.abs(), 0.02)
    w = (w / w.mean()).values
    p = np.zeros(len(te))
    for s in range(seeds):
        for m in (gbm2(s),
                  HistGradientBoostingClassifier(max_iter=150, learning_rate=.04, max_leaf_nodes=7, min_samples_leaf=30,
                                                 l2_regularization=5., max_features=.5, random_state=s),
                  ExtraTreesClassifier(400, min_samples_leaf=4, max_features=.4, n_jobs=8, random_state=s)):
            p += m.fit(tr[FEATS], y, sample_weight=w).predict_proba(te[FEATS])[:, 1] / (3 * seeds)
    return p


def cut_rows_of(cands, thr):
    """Selected candidates -> dict id -> list of (lo, hi, p): p2 >= thr, the detector >= 0.5, at most 2 per well."""
    k = cands[cands.p2 >= thr]
    if RULE:
        k = k[k.pmax >= 0.5]
        k = k[k.groupby("id").p2.rank(ascending=False, method="first") <= 2]
    return {w: list(zip(v.lo.astype(float), v.hi.astype(float), v.p2.astype(float))) for w, v in k.groupby("id")}


def _cut2_job(item):
    wid, cell, segs, scan_dir = item
    if not segs or not isinstance(cell, str):
        return wid, cell, 0
    f = f"{scan_dir}/{wid}.npz"
    dark = np.load(f)["dark"] if os.path.exists(f) else None
    c, n = cut_cell(cell, segs, dark)
    return wid, c, n


def with_cuts2(sub, segs, scan_dir, jobs=48):
    with Pool(jobs) as pool:
        res = pool.map(_cut2_job, [(w, c, segs.get(w), scan_dir) for w, c in zip(sub.id, sub.curves)], chunksize=4)
    return pd.DataFrame({"id": [r[0] for r in res], "curves": [r[1] for r in res]}), sum(r[2] for r in res)


def cmd_fit(a):
    df = pd.read_parquet(f"{MAIN}/secdet/cands_{a.out}/cands.parquet")
    sub = read_sub(a.name, "b12")
    base = score_b12(sub)
    mode = pd.Series(modes_of(base.index), index=base.index)
    lock = set(open(a.wells).read().split()) if os.path.exists(a.wells) else None
    print(f"base {a.name}: {base.mean():.6f} / {mixed(base, mode.values):.6f}")
    z = df[(df.inz == 1) & (df.ncross > 0)].reset_index(drop=True)
    fold = MU.folds_of(z.id.values, 5, a.seed)
    z["p2"] = 0.0
    for k in range(5):
        m = gbm2(a.seed).fit(z.loc[fold != k, FEATS], z.loc[fold != k, "y"])
        z.loc[fold == k, "p2"] = m.predict_proba(z.loc[fold == k, FEATS])[:, 1]
    from sklearn.metrics import average_precision_score, roc_auc_score
    print(f"candidates {len(z)}, boundaries {int(z.y.sum())}: OOF AUC {roc_auc_score(z.y, z.p2):.4f} AP "
          f"{average_precision_score(z.y, z.p2):.4f};  CNN alone AUC {roc_auc_score(z.y, z.pmax):.4f} AP "
          f"{average_precision_score(z.y, z.pmax):.4f}")
    scan = f"{MAIN}/secdet/scan_b12{a.tag}"
    orc = z.assign(p2=z.y.astype(float))
    s, n = with_cuts2(sub, cut_rows_of(orc, 0.5), scan, a.jobs)
    report(f"label oracle over the candidates ({n} curves cut)", score_b12(s), base, mode)
    for name, col in (("CNN alone", "pmax"), ("second stage", "p2")):
        for thr in a.thr:
            zz = z.assign(p2=z[col])
            s, n = with_cuts2(sub, cut_rows_of(zz, thr), scan, a.jobs)
            per = score_b12(s)
            k = zz[zz.p2 >= thr]
            report(f"{name} thr {thr:.2f}: {len(k)} cuts ({int(k.y.sum())} true), {n} curves cut", per, base, mode)
            if lock:
                report("    lock-box", per[per.index.isin(lock)], base[base.index.isin(lock)], mode)
    z.to_parquet(f"{MAIN}/secdet/cands_{a.out}/oof.parquet")


def cmd_apply2(a):
    tr = pd.read_parquet(f"{MAIN}/secdet/cands_{a.out}/cands.parquet")
    tr = tr[(tr.inz == 1) & (tr.ncross > 0)]
    te = pd.read_parquet(f"{MAIN}/secdet/cands_{a.tagt}/cands.parquet")
    te = te[te.ncross > 0].reset_index(drop=True)
    m = gbm2(a.seed).fit(tr[FEATS], tr.y)
    te["p2"] = m.predict_proba(te[FEATS])[:, 1]
    sub = read_sub(a.name, "test")
    s, n = with_cuts2(sub, cut_rows_of(te, a.thr[0]), f"{MAIN}/secdet/scan_test{a.tag}", a.jobs)
    write_sub(s, f"{MAIN}/subs/{a.new}/submission.csv.zip")
    te.to_parquet(f"{MAIN}/subs/{a.new}/cands_pred.parquet")
    k = te[te.p2 >= a.thr[0]]
    nc0 = sub.curves.map(lambda c: len(json.loads(c)))
    nc1 = s.curves.map(lambda c: len(json.loads(c)))
    print(f"== {a.name} -> subs/{a.new} at thr {a.thr[0]}: {len(te)} candidates, {len(k)} cuts in {k.id.nunique()} "
          f"wells, {n} curves cut; cells changed {int((s.curves.values != sub.curves.values).sum())}; curves "
          f"{int(nc0.sum())} -> {int(nc1.sum())}; max per well {int(nc1.max())}")


def _gt_job(item):
    wid, cell = item
    return [dict(id=wid, **g) for g in gt_bands(cell)]


def gt_table(batch="b12", jobs=56):
    sol = pd.read_csv(f"{MAIN}/train_curves_{batch}.csv", dtype={"id": str})
    with Pool(jobs) as pool:
        res = pool.map(_gt_job, list(zip(sol.id, sol.curves)), chunksize=4)
    return pd.DataFrame([x for r in res for x in r]), sol


def cmd_gaps(a):
    g, sol = gt_table(a.name if a.name.startswith("b") else "b12", a.jobs)
    print(f"== {a.name}: {len(sol)} wells, bands {len(g)} in {g.id.nunique()} wells")
    g["lb"] = pd.cut(g.len, [0, 20, 40, 70, 100, 150, 250, 500, 1e9])
    print(pd.crosstab(g.lb, g.kind).to_string())
    s = g[g.kind == "split"]
    print("wells with a split band:", s.id.nunique(), " bands per such well:", s.groupby("id").size().value_counts()
          .sort_index().to_dict())
    per = g.groupby("id").kind.value_counts().unstack(fill_value=0)
    for c in ("null", "split"):
        if c not in per:
            per[c] = 0
    print("wells by (page gaps, boundaries):", pd.crosstab(per.null.clip(upper=3), per.split.clip(upper=2)).to_string())


def report(tag, per, base, mode):
    d = per - base.reindex(per.index)
    m = mode.reindex(per.index).values
    print(f"{tag}: b12 {per.mean():.6f} / {mixed(per, m):.6f}   vs base {d.mean():+.6f} / "
          f"{mixed(per, m) - mixed(base.reindex(per.index), m):+.6f}   better {(d > 1e-9).sum()} worse "
          f"{(d < -1e-9).sum()}", flush=True)
    return d


def cmd_oracle(a):
    g, sol = gt_table("b12", a.jobs)
    sub = read_sub(a.name, "b12")
    base = score_b12(sub)
    mode = pd.Series(modes_of(base.index), index=base.index)
    print(f"base {a.name}: {base.mean():.6f} / {mixed(base, mode.values):.6f}")
    zb = {w: zone_bounds(z) for w, z in zip(sol.id, sol.zone)}
    zb = {w: v for w, v in zb.items() if v}
    nb = sum(len(v) for v in zb.values())
    inwin = sum(int(a // W) == int(b // W) and a > (a // W) * W for v in zb.values() for a, b, _, _ in v)
    print(f"zone rectangles: {nb} section boundaries in {len(zb)} wells ({inwin} inside a window); gap rows quantiles "
          f"{np.quantile([b - a for v in zb.values() for a, b, _, _ in v], [.1, .25, .5, .75, .9]).round(0).tolist()}")
    s, n = with_splits(sub, zb, a.jobs)
    d = report(f"cut at the zone's section boundaries ({nb} bounds, {n} curves cut)", score_b12(s), base, mode)
    print("   top wells:", d.sort_values(ascending=False).head(10).round(3).to_dict())
    print("   worst wells:", d.sort_values().head(8).round(3).to_dict())
    if a.out:
        write_sub(s, f"{DATA}/eval/{a.out}-z/submission.csv.zip")
    pd.DataFrame([dict(id=w, a=a_, b=b_, x0=x0, x1=x1) for w, v in zb.items() for a_, b_, x0, x1 in v]).to_parquet(
        f"{DATA}/eval/{a.name}/zone_bounds.parquet")
    for kinds in (("split",), ("null",)):
        x = g[g.kind.isin(kinds)]
        bands = {k: list(zip(v.a, v.b)) for k, v in x.groupby("id")}
        s, n = with_splits(sub, bands, a.jobs)
        d = report(f"cut at annotated bands of kind {kinds} ({len(x)} bands, {n} curves cut)", score_b12(s), base, mode)
        if kinds == ("split",):
            print("   top wells:", d.sort_values(ascending=False).head(10).round(3).to_dict())
            print("   worst wells:", d.sort_values().head(5).round(3).to_dict())
            if a.out:
                write_sub(s, f"{DATA}/eval/{a.out}/submission.csv.zip")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gaps", "oracle", "cuts", "apply", "extract", "fit", "apply2", "gain", "gfit", "gapply"])
    ap.add_argument("--rows", nargs="*")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("name", nargs="?", default="b12")
    ap.add_argument("--out")
    ap.add_argument("--jobs", type=int, default=56)
    ap.add_argument("--thr", type=float, nargs="+", default=[0.5, 0.3, 0.7, 0.9])
    ap.add_argument("--tag", default="")
    ap.add_argument("--wells", default=f"{MAIN}/rounds/lockbox-v4-pool8.txt")
    ap.add_argument("--kind", default="b12")
    ap.add_argument("--lo", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tagt")
    ap.add_argument("--new")
    a = ap.parse_args()
    {"gaps": cmd_gaps, "oracle": cmd_oracle, "cuts": cmd_cuts, "apply": cmd_apply, "extract": cmd_extract,
     "fit": cmd_fit, "apply2": cmd_apply2, "gain": cmd_gain, "gfit": cmd_gfit, "gapply": cmd_gapply}[a.cmd](a)


if __name__ == "__main__":
    main()
