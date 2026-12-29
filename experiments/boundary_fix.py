"""Border-row slivers: a horizontal stroke on a window's border row that the metric counts as a curve of its own. VM.

The metric cuts the depth axis into bands [k W, (k + 1) W] with BOTH ends included (metric.py: zc[:, 3] = ya + chunk
and `<= y1`), so the samples on a row y = k W lie in two bands. Our stages give that row to window k (floor(y / W)).
When a slot has a horizontal stroke of >= MIN_LEN samples on such a row and nothing else that counts in one of the
two bands, the stroke alone is a counted, spurious curve there. The re-tracer's edits make them (a wide mask run on
the first row of a piece gives its two ends); its gate prices an interval in the interval's own window only.
Found by round 12 (work12, screen B9); this is an independent implementation.

Rule (no labels, no zone): per slot and band, the samples the metric keeps without the zone clip = gap-free runs of
>= MIN_LEN samples inside the band. A stroke is repaired when its run is kept and
  A  every kept sample of the slot in that band lies on the band's two border rows, or
  B  (--promo 1) the stroke is on the band's LAST row (the next window's first) and without the samples of that row
     the slot keeps nothing in the band (a tail of < MIN_LEN samples promoted by the stroke).
Repair: the stroke's vertices move 0.5 px out of that band (--mode shift), or the stroke is cut out (--mode drop:
a null in its place; the vertex next to the rest of the curve stays). A stroke that is alone in BOTH bands is cut out.

  python experiments/boundary_fix.py IN.csv.zip [--out OUT.csv.zip] [--mode shift|drop] [--promo 1] [--jobs 48]
                                     [--log strokes.csv]
Without --out: counts only.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

DATA = os.environ.get("ROGII_DATA", "/data/rogii")
sys.path.insert(0, DATA)
import metric as M  # noqa: E402

W = M.WINDOW
NMIN = int(np.ceil(M.MIN_LEN / M.STEP))
CFG = dict(mode="shift", promo=0)


def parts_of(c):
    """The parts of one JSON curve as the metric reads them: [(index in c of every vertex, (n, 2) array)], n >= 2."""
    out, cur = [], []
    for i, p in enumerate(list(c) + [None]):
        if p is None:
            if len(cur) >= 2:
                out.append((np.array(cur), np.array([c[j] for j in cur], float)))
            cur = []
        else:
            cur.append(i)
    return out


def sample(q):
    """The metric's samples of one part (metric._sample), their arc positions and the vertices' arc positions."""
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(q[:, 0]), np.diff(q[:, 1])))])
    S = np.append(np.arange(0.0, s[-1], M.STEP), s[-1])
    return np.column_stack([np.interp(S, s, q[:, 0]), np.interp(S, s, q[:, 1])]), S, s


def runs_of(idx):
    return [(int(r[0]), int(r[-1])) for r in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)] if len(idx) else []


def band_runs(D, lo, hi, open_hi=False):
    """Gap-free runs of the slot's samples inside the band: [(part, first, last)]."""
    out = []
    for pi, (pts, _, _) in enumerate(D):
        y = pts[:, 1]
        if y[0] > hi and y[-1] > hi and y.min() > hi or y[0] < lo and y[-1] < lo and y.max() < lo:
            continue
        m = (y >= lo) & ((y < hi) if open_hi else (y <= hi))
        out += [(pi, a, b) for a, b in runs_of(np.flatnonzero(m))]
    return out


def judge(D, pi, a, b, lo, hi, yb, promo):
    """Does the stroke (samples a..b of part pi on the border row yb of the band [lo, hi]) make the slot count there?
    0 no; 1 the slot's kept samples in the band are border strokes only; 2 kept only through the next window's row."""
    y = D[pi][0][:, 1]
    for blk in (y[max(a - NMIN, 0): a], y[b + 1: b + 1 + NMIN]):       # the usual case: the curve goes on into the band
        if len(blk) == NMIN and ((blk > lo) & (blk < hi)).all():
            return 0
    runs = band_runs(D, lo, hi)
    mine = [r for r in runs if r[0] == pi and r[1] <= a and r[2] >= b]
    if not mine or mine[0][2] - mine[0][1] + 1 < NMIN:
        return 0
    kept = [r for r in runs if r[2] - r[1] + 1 >= NMIN]
    if not any(((D[p][0][i0: i1 + 1, 1] > lo) & (D[p][0][i0: i1 + 1, 1] < hi)).any() for p, i0, i1 in kept):
        return 1
    if promo and yb == hi and not any(r[2] - r[1] + 1 >= NMIN for r in band_runs(D, lo, hi, open_hi=True)):
        return 2
    return 0


def find(parts, promo):
    """Strokes to repair in one slot: dicts with part, vertex positions (in the part), yb, up / dn verdicts."""
    cand = []
    for pi, (_, q) in enumerate(parts):
        yv = q[:, 1]
        on = np.mod(yv, W) == 0
        if (on[1:] & on[:-1] & (yv[1:] == yv[:-1])).any():
            cand.append(pi)
    if not cand:
        return []
    D = [sample(q) for _, q in parts]
    out = []
    for pi in cand:
        pts, S, s = D[pi]
        y, q = pts[:, 1], parts[pi][1]
        idx = np.flatnonzero(np.mod(y, W) == 0)
        if len(idx) < 2:
            continue
        cut = np.flatnonzero((np.diff(idx) > 1) | (np.diff(y[idx]) != 0)) + 1
        for r in np.split(idx, cut):
            if len(r) < 2:
                continue
            a, b, yb = int(r[0]), int(r[-1]), float(y[r[0]])
            up = judge(D, pi, a, b, yb - W, yb, yb, promo)
            dn = judge(D, pi, a, b, yb, yb + W, yb, promo)
            if not (up or dn):
                continue
            v = np.flatnonzero((q[:, 1] == yb) & (s > S[a] - 1 - 1e-9) & (s < S[b] + 1 + 1e-9))
            if len(v) < 2:
                continue
            out.append(dict(part=pi, v=v, yb=yb, up=up, dn=dn, n=b - a + 1, x0=float(pts[a: b + 1, 0].min()),
                            x1=float(pts[a: b + 1, 0].max())))
    return out


def clean(c):
    """A JSON curve without single-point parts and without leading / trailing / doubled nulls ([] if nothing is left)."""
    out, cur = [], []
    for p in list(c) + [None]:
        if p is None:
            if len(cur) >= 2:
                if out:
                    out.append(None)
                out += cur
            cur = []
        else:
            cur.append(p)
    return out


def fix_curve(c, mode, promo, log):
    """c (a JSON curve) repaired; log gets one dict per stroke."""
    for _ in range(4):
        parts = parts_of(c)
        todo = find(parts, promo)
        if not todo:
            return c
        c = list(c)
        gone = set()
        for t in todo:
            ix, q = parts[t["part"]]
            v = t["v"]
            both = bool(t["up"] and t["dn"])
            sgn = 1.0 if t["up"] else -1.0                       # out of the band above = down, and the reverse
            log.append(dict(yb=t["yb"], n=t["n"], x0=t["x0"], x1=t["x1"], up=t["up"], dn=t["dn"],
                            act="cut" if both or mode == "drop" else "shift"))
            if both:
                gone.update(int(ix[j]) for j in v)
            elif mode == "shift":
                for j in v:
                    c[int(ix[j])] = [c[int(ix[j])][0], t["yb"] + 0.5 * sgn]
            else:
                # the vertex that carries on into the band the stroke belongs to stays; the others go
                nb_lo, nb_hi = v[0] - 1, v[-1] + 1
                side = lambda j: 0 <= j < len(q) and (q[j, 1] - t["yb"]) * sgn > 0  # noqa: E731
                keep = v[-1] if side(nb_hi) else (v[0] if side(nb_lo) else None)
                gone.update(int(ix[j]) for j in v if j != keep)
        if gone:
            c = clean([None if i in gone else p for i, p in enumerate(c)])
            if not c:
                return c
    return c


def work(task):
    wid, cell = task
    if not isinstance(cell, str) or cell.strip() in ("", "[]"):
        return wid, cell, []
    data = json.loads(cell)
    log, new, changed = [], [], False
    for ci, c in enumerate(data):
        lg = []
        c2 = fix_curve(c, CFG["mode"], CFG["promo"], lg)
        if lg:
            changed = True
            for r in lg:
                r.update(id=wid, curve=ci)
            log += lg
        if c2:
            new.append(c2)
    return wid, (json.dumps(new, separators=(",", ":")) if changed else cell), log


def init(cfg):
    CFG.update(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("--out")
    ap.add_argument("--mode", default="shift", choices=("shift", "drop"))
    ap.add_argument("--promo", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=48)
    ap.add_argument("--log")
    a = ap.parse_args()
    sub = pd.read_csv(a.inp, dtype={"id": str})
    with Pool(a.jobs, initializer=init, initargs=(dict(mode=a.mode, promo=a.promo),)) as pool:
        res = pool.map(work, list(zip(sub.id, sub.curves)), chunksize=2)
    log = pd.DataFrame([r for _, _, lg in res for r in lg])
    n_ch = sum(1 for (_, c, _), c0 in zip(res, sub.curves) if c is not c0 and c != c0)
    if len(log):
        kind = np.where((log.up > 0) & (log.dn > 0), "alone in both",
                        np.where(log.up == 1, "A above", np.where(log.dn == 1, "A below",
                                                                  np.where(log.up == 2, "B above", "other"))))
        print(f"{a.inp}: {len(log)} strokes in {log.id.nunique()} wells ({n_ch} cells rewritten); "
              + "  ".join(f"{k} {v}" for k, v in pd.Series(kind).value_counts().items())
              + f"; samples on the row: median {log.n.median():.0f}, max {log.n.max()}", flush=True)
        if a.log:
            log.assign(kind=kind).to_csv(a.log, index=False)
    else:
        print(f"{a.inp}: no stroke", flush=True)
    if a.out:
        out = pd.DataFrame([(w, c) for w, c, _ in res], columns=["id", "curves"])
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        out.to_csv(a.out, index=False, compression=dict(method="zip", archive_name="submission.csv"))
        print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
