"""Wrapped curves (2026-12-15): a curve that runs off the scale at one border of its track goes on at the opposite border
(often in another colour or line style). Annotators draw both as ONE curve, joined by flat lines across the track - without
ink under them, so no pixel model sees them (v19l: P 0.06, like the background). We trace the main part and stop at the
border. 232 of 415 b12 wells have such lines missing; ceiling +0.0040 / +0.0044, 88 % of it the lines alone.

Candidates: every place where a piece of a finished file meets a border of its scale range (the borders = the edges of the
zone rectangles -+ 25 px: the annotators' on b12 for development, the zone network's for use). Label: the measured change
of the pair's F when the line across the track is added there. Gate + writer as in zonecut.py.

  python experiments/wrap.py cands NAME [--root DIR] [--set test] --borders zone|NET --out TAG          (hand-made evidence)
  python experiments/wrap.py net NAME [--root DIR] [--set test] --pred PTAG --run DIR --out TAG         places from the wrap
                                                     network (wrapnet_data.py pred -> wrapnet.py infer -> DIR/pred_PTAG_*)
  python experiments/wrap.py fit TAG [TAG ...] [--thr .5] [--score K] [--save NAME]
  python experiments/wrap.py test TAG ... --tcands TTAG --out NEW [--thr .5]
"""
import argparse
import glob
import json
import os
import sys
import zipfile
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multiplicity as MU  # noqa: E402
import secwin as N  # noqa: E402
import zonecut as ZC  # noqa: E402
from multiplicity import M, MAIN, W, parse  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
WD = f"{MAIN}/zonenet/wrap"
FULL = f"{MAIN}/kaggle_outputs/aws/rogii-infer-e9btlast-full-1206-0804"          # v19l on the whole b12 scans
TEST = f"{MAIN}/kaggle_outputs/aws/rogii-infer-e9btlast-1129-0734"               # v19l on test
PAD = 25.0            # a zone rectangle = the track's scale limits + 25 px
T0 = 9.0              # px: the path touches a border


# ---------------------------------------------------------------------------------------------------------- borders
def true_ranges(zone):
    """[(l, r, y0, y1, P(left), P(right))] of the annotators' rectangles."""
    z = np.asarray(json.loads(zone), float).reshape(-1, 4)
    return [(a + PAD, c - PAD, b, d, 1.0, 1.0) for a, b, c, d in z]


def net_ranges(Z):
    """The same from the zone network: every pair of a left and a right edge of one section that is at least 100 px apart."""
    out = []
    for i in range(len(Z.sec) - 1):
        _, a, b, _, (L, R) = Z.section((Z.sec[i] + Z.sec[i + 1]) / 2)
        L = [(x + PAD, p) for x, p, _ in L] + ([(None, .0)] if not L else [])
        R = [(x - PAD, p) for x, p, _ in R]
        for l, pl in L:
            for r, pr in R:
                if l is not None and r - l >= 100:
                    out.append((l, r, a, b, pl, pr))
    return out


def fitting(RG, P):
    """The one or two scale ranges a path (n, 2) belongs to: among the ranges that hold 95 % of it, the narrowest, and a wider
    one only if its borders are clearly more certain (a curve scaled over two tracks). Same rows: several sections may apply."""
    out = []
    for a, b in sorted({(q[2], q[3]) for q in RG}):
        m = (P[:, 1] >= a) & (P[:, 1] <= b)
        if m.sum() < 50:
            continue
        x = P[m, 0]
        c = [q for q in RG if q[2] == a and q[3] == b and min(q[4], q[5]) >= .15 and ((x >= q[0] - 14) & (x <= q[1] + 14)).mean() >= .95]
        c.sort(key=lambda q: q[1] - q[0])
        if c:
            out.append(c[0])
            w = [q for q in c[1:] if q[4] * q[5] > 1.3 * c[0][4] * c[0][5] and (q[1] - q[0]) > 1.15 * (c[0][1] - c[0][0])]
            if w:
                out.append(max(w, key=lambda q: q[4] * q[5]))
    return out


# ----------------------------------------------------------------------------------------------------------- events
def path_of(parts):
    """Samples of the parts in row order, with the part index."""
    parts = sorted([p for p in parts if len(p) > 1], key=lambda q: (q[0, 1] + q[-1, 1]) / 2)
    P, k = [], []
    for i, p in enumerate(parts):
        if p[0, 1] > p[-1, 1]:
            p = p[::-1]
        s = N.sampled([p])
        if len(s):
            P.append(s)
            k.append(np.full(len(s), i))
    return (np.concatenate(P), np.concatenate(k)) if P else (np.zeros((0, 2)), np.zeros(0, int))


def events(P, k, l, r):
    """Places where the path meets a border. Returns dicts: side (0 left, 1 right), y (row of the line to add), y1, y2 (rows
    of the stay at the border), kind: exit / entry / touch, hug (share of the stay we trace along the border)."""
    x, y = P[:, 0], P[:, 1]
    s = np.where(x <= l + T0, 1, np.where(x >= r - T0, 2, 0))
    e = np.r_[0, np.flatnonzero(np.diff(s)) + 1, len(s)]
    R = [(int(s[a]), a, b) for a, b in zip(e[:-1], e[1:])]
    w = r - l

    def crossing(i):
        """Is run i (inside the track) a stroke from one border to the other that we already have?"""
        if i < 0 or i >= len(R) or R[i][0] != 0:
            return False
        _, a, b = R[i]
        o = [R[j][0] for j in (i - 1, i + 1) if 0 <= j < len(R)]
        return len(o) == 2 and o[0] and o[1] and o[0] != o[1] and np.ptp(y[a:b]) <= .25 * w and b - a <= 1.6 * w

    out = []
    for i, (c, a, b) in enumerate(R):
        if not c:
            continue
        y1, y2 = float(y[a:b].min()), float(y[a:b].max())
        rows = len(np.unique(np.rint(y[a:b])))
        base = dict(side=c - 1, y1=y1, y2=y2, hug=rows / max(y2 - y1 + 1, 1), nhug=b - a, ngap=int(len(np.unique(k[a:b])) - 1))
        before, after = i > 0, i < len(R) - 1
        if y2 - y1 <= 4:
            if not crossing(i - 1) and not crossing(i + 1):
                out.append(dict(kind="touch", y=(y1 + y2) / 2, i=a, j=b, bef=int(before), aft=int(after), **base))
            continue
        if not crossing(i - 1):
            out.append(dict(kind="exit", y=float(y[a]), i=a, j=b, bef=int(before), aft=int(after), **base))
        if not crossing(i + 1):
            out.append(dict(kind="entry", y=float(y[b - 1]), i=a, j=b, bef=int(before), aft=int(after), **base))
    return out


# ---------------------------------------------------------------------------------------------------------- evidence
class Scan:
    """Grey / colour ink and the pixel map of one scan (full-scan coordinates)."""
    def __init__(self, path, zips, wid):
        im = Image.open(path)
        self.rgb = np.asarray(im.convert("RGB"))
        self.H, self.W = self.rgb.shape[:2]
        self.m = None
        for z in zips:
            with zipfile.ZipFile(z) as f:
                if f"{wid}.png" in f.NameToInfo:
                    self.m = cv2.imdecode(np.frombuffer(f.read(f"{wid}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
                    break

    def patch(self, y0, y1, x0, x1):
        y0, y1, x0, x1 = int(max(y0, 0)), int(min(y1, self.H)), int(max(x0, 0)), int(min(x1, self.W))
        return (self.rgb[y0:y1, x0:x1].astype(np.float32) if y1 > y0 and x1 > x0 else None), y0, x0

    def pm(self, y0, y1, x0, x1):
        if self.m is None:
            return None
        y0, y1, x0, x1 = int(max(y0, 0)), int(min(y1, self.m.shape[0])), int(max(x0, 0)), int(min(x1, self.m.shape[1]))
        return self.m[y0:y1, x0:x1].astype(np.float32) / 255 if y1 > y0 and x1 > x0 else None


def ink_of(p):
    """Ink above the grid: darkness or colour of a pixel minus what its column (vertical grid lines) and its row (horizontal
    ones) usually show. p: (rows, cols, 3) float."""
    g = 255 - p.min(2)
    g = g - np.median(g, 0, keepdims=True)
    g = g - np.median(g, 1, keepdims=True)
    return np.clip(g, 0, 255) / 255


def evidence(S, l, r, side, y, y1, y2):
    """What the scan shows at the opposite border around the row y and during the stay y1..y2."""
    w = r - l
    op = r if side == 0 else l                                           # the opposite border
    sg = -1 if side == 0 else 1                                          # direction into the track from there
    reach = min(.5 * w, 160)
    x0, x1 = (op - reach, op - 2) if side == 0 else (op + 3, op + reach + 1)
    ya, yb = y1 - 70, y2 + 70
    if yb - ya > 900:
        ya, yb = max(ya, y - 450), min(yb, y + 450)
    f = {}
    p, oy, ox = S.patch(ya, yb, x0, x1)
    if p is None or p.shape[0] < 30 or p.shape[1] < 20:
        return dict(ink_in=-1., ink_out=-1., ink_e=-1., ink_e_far=-1., pm_in=-1., pm_out=-1., pm_e=-1., pm_line=-1., pm_ref=-1., ink_rows=-1., ink_line=-1.,
                    ink_b=-1., pm_b=-1.)
    q = ink_of(p)
    if sg < 0:
        q = q[:, ::-1]                                                   # column 0 = at the border
    rows = np.arange(p.shape[0]) + oy
    in_, out = (rows >= y1 - 1) & (rows <= y2 + 1), ((rows < y1 - 8) & (rows > y1 - 60)) | ((rows > y2 + 8) & (rows < y2 + 60))
    rmax = q.max(1)
    near = q[:, :14].max(1)
    at = np.abs(rows - y) <= 4
    f["ink_in"] = float(rmax[in_].mean()) if in_.any() else 0.
    f["ink_rows"] = float((rmax[in_] > .25).mean()) if in_.any() else 0.
    f["ink_out"] = float(rmax[out].mean()) if out.any() else 0.
    f["ink_e"] = float(near[at].max()) if at.any() else 0.
    f["ink_b"] = float(near[in_].mean()) if in_.any() else 0.
    f["ink_e_far"] = float(near[out].mean()) if out.any() else 0.
    m = S.pm(ya, yb, x0, x1)
    if m is None or m.shape[:2] != p.shape[:2]:
        f.update(pm_in=-1., pm_out=-1., pm_e=-1., pm_b=-1.)
    else:
        if sg < 0:
            m = m[:, ::-1]
        mm, mn = m.max(1), m[:, :14].max(1)
        f["pm_in"], f["pm_out"] = float(mm[in_].mean()) if in_.any() else 0., float(mm[out].mean()) if out.any() else 0.
        f["pm_e"], f["pm_b"] = float(mn[at].max()) if at.any() else 0., float(mn[in_].mean()) if in_.any() else 0.
    v = S.pm(y - 4, y + 5, l + 8, r - 8)
    c = S.pm(y - 34, y - 14, l + 8, r - 8)
    f["pm_line"] = float(v.mean(1).max()) if v is not None and v.size else -1.
    f["pm_ref"] = float(np.median(c.mean(1))) if c is not None and c.size else -1.
    p2, _, _ = S.patch(y - 30, y + 31, l + 8, r - 8)
    if p2 is not None and p2.shape[0] > 20 and p2.shape[1] > 40:
        g = 255 - p2.min(2)
        g = g - np.median(g, 0, keepdims=True)
        rm = np.clip(g, 0, 255).mean(1) / 255
        mid = p2.shape[0] // 2
        f["ink_line"] = float(rm[max(mid - 4, 0):mid + 5].max() - np.median(rm))
    else:
        f["ink_line"] = -1.
    return f


def approach(P, i, j, kind):
    """How the path comes to (exit) or leaves (entry) the border: px across per row over the last 12 and 40 samples."""
    out = {}
    for n in (12, 40):
        a = P[max(i - n, 0):i + 1] if kind != "entry" else P[j - 1:j + n]
        out[f"st{n}"] = float(np.ptp(a[:, 0]) / max(np.ptp(a[:, 1]), 1.0)) if len(a) > 2 else -1.0
        out[f"dx{n}"] = float(np.ptp(a[:, 0])) if len(a) > 2 else -1.0
    return out


def line(l, r, y):
    return np.array([[l + 1.5, y], [r - 1.5, y]])


# ----------------------------------------------------------------------------------------------------------- labels
class Pairs:
    """Per window: partner of each of our curves and the counts that give its F; gain of adding samples to a curve."""
    def __init__(self, T, ya, loc):
        zc, G = T.w[ya]
        self.zc, self.G = zc, G
        self.P = T.prep(ya, loc)
        self.T, self.ya, self.loc = T, ya, loc
        keys = list(self.P)
        X = [self.P[k] for k in keys]
        pa, pb = MU.shares(X, G) if X else (np.zeros((0, len(G))), np.zeros((0, len(G))))
        F = MU.fscore(pa, pb)
        H = F.copy()
        H[H < M.PAIR_F_MIN] = 0
        s, pairs, miss, spur, rr, cc = MU.assign(H, len(G), len(X))
        self.D = pairs + .5 * (miss + spur)
        self.mate = {keys[a]: (int(b), 1) for a, b in zip(rr, cc)}
        for i, k in enumerate(keys):                                         # an unpaired piece that lies on an annotated curve
            if k not in self.mate and len(G):
                g = int(np.argmax(pa[i] * np.minimum(1, pb[i] * 4)))
                if pa[i, g] >= .6 and F[i, g] >= .25:
                    self.mate[k] = (g, 0)

    def gain(self, k, add):
        """Change of the curve's F (in units of the window's score) when the polyline add joins curve k."""
        if k not in self.P:                                                  # not counted so far: the line may make it a curve
            q = list(self.T.prep(self.ya, [self.loc[k] + [add]]).values())
            if not q:
                return np.nan, 0.0, -1
            v = list(self.P.values())
            return self.T.score(self.ya, v + q) - self.T.score(self.ya, v), 0.0, -1
        if k not in self.mate:
            return np.nan, 0.0, 0
        g, paired = self.mate[k]
        a, b = self.P[k].pts, self.G[g].pts
        n = N.sampled([add])
        z = self.zc
        n = n[((n[:, None, 0] >= z[None, :, 0]) & (n[:, None, 0] <= z[None, :, 2]) & (n[:, None, 1] >= z[None, :, 1]) & (n[:, None, 1] <= z[None, :, 3])).any(1)]
        if len(n) < M.MIN_LEN:
            return 0.0, 0.0, paired
        ta = self.P[k].tree
        tp, tr = (self.G[g].tree.query(a)[0] <= M.TAU).sum(), ta.query(b)[0] <= M.TAU
        ok = self.G[g].tree.query(n)[0] <= M.TAU
        tr2 = tr | (cKDTree(n).query(b)[0] <= M.TAU)
        f = lambda p, r: 2 * p * r / max(p + r, 1e-9)  # noqa: E731
        f0, f1 = f(tp / len(a), tr.mean()), f((tp + ok.sum()) / (len(a) + len(n)), tr2.mean())
        return (f1 - f0) / self.D, float(ok.mean()), paired


    def gains(self, k, adds):
        """The same for all lines proposed for curve k, which are not independent (F saturates with every right line): mean of a
        line's gain on the curve as it is and on the curve with every right line. A curve below F 0.5 earns its WHOLE F once the
        right lines lift it over 0.5, and nothing otherwise. Returns (gains, share of each line on the partner, paired)."""
        if k not in self.mate:
            r = [self.gain(k, a) for a in adds]
            return np.array([q[0] for q in r]), np.array([q[1] for q in r]), r[0][2] if r else 0
        g, paired = self.mate[k]
        a, b, z = self.P[k].pts, self.G[g].pts, self.zc
        tr = self.P[k].tree.query(b)[0] <= M.TAU
        tp, n0 = int((self.G[g].tree.query(a)[0] <= M.TAU).sum()), len(a)
        L = []
        for q in adds:
            n = N.sampled([q])
            n = n[((n[:, None, 0] >= z[None, :, 0]) & (n[:, None, 0] <= z[None, :, 2]) & (n[:, None, 1] >= z[None, :, 1]) & (n[:, None, 1] <= z[None, :, 3])).any(1)]
            if len(n) < M.MIN_LEN:
                L.append((0, 0, np.zeros(len(b), bool), 0.))
                continue
            ok = self.G[g].tree.query(n)[0] <= M.TAU
            L.append((len(n), int(ok.sum()), cKDTree(n).query(b)[0] <= M.TAU, float(ok.mean())))

        def f(idx):
            p, m = tp + sum(L[i][1] for i in idx), n0 + sum(L[i][0] for i in idx)
            c = tr.copy()
            for i in idx:
                c |= L[i][2]
            p, r = p / m, c.mean()
            return 2 * p * r / max(p + r, 1e-9)
        f0 = f([])
        good = [i for i, q in enumerate(L) if q[3] >= .7 and f([i]) > f0]
        fs = f(good)
        out = np.zeros(len(L))
        for i, q in enumerate(L):
            if q[0]:
                out[i] = (f([i]) - f0 + (fs - f([j for j in good if j != i]) if i in good else f(good + [i]) - fs)) / 2
        if not paired:
            out *= fs / max(fs - f0, .05) if fs >= M.PAIR_F_MIN else 0.
        return out / self.D, np.array([q[3] for q in L]), paired


# ------------------------------------------------------------------------------------------------------- candidates
JOB = {}


def cands_job(item):
    wid, cell, gt, zone, net, tag, path = item
    curves = parse(cell) if isinstance(cell, str) else []
    if not curves:
        return []
    Z = ZC.Zone(wid, net, tag) if net != "zone" else None
    RG = true_ranges(zone) if net == "zone" else net_ranges(Z)
    if not RG:
        return []
    T = N.Truth(gt, zone) if isinstance(gt, str) else None
    S = Scan(path, JOB["zips"], wid)
    ys = [(min(p[:, 1].min() for p in c), max(p[:, 1].max() for p in c)) for c in curves]
    out = []
    yas = sorted(T.w) if T else range(0, int(max(y for _, y in ys)) + 1, W)
    for ya in yas:
        idx = [k for k, (u, v) in enumerate(ys) if v >= ya and u <= ya + W]
        loc = [N.clip(curves[k], ya, ya + W) for k in idx]
        idx, loc = [k for k, c in zip(idx, loc) if c], [c for c in loc if c]
        if not loc:
            continue
        pr = Pairs(T, ya, loc) if T else None
        for kk, c in enumerate(loc):
            P, part = path_of(c)
            if len(P) < 50:
                continue
            got = []
            for l, r, a, b, pl, pr_ in RG:
                m = (P[:, 1] >= a) & (P[:, 1] <= b)
                if m.sum() < 50:
                    continue
                Q, q = P[m], part[m]
                ins = ((Q[:, 0] >= l - 14) & (Q[:, 0] <= r + 14)).mean()
                if ins < .95:
                    continue
                for e in events(Q, q, l, r):
                    if not (ya + 3 < e["y"] < ya + W - 3):
                        continue
                    i, j = e.pop("i"), e.pop("j")
                    d = dict(id=wid, ya=ya, slot=idx[kk], l=l, r=r, w=r - l, pl=pl, pr=pr_, n=len(Q), xm=float(np.median(Q[:, 0])), **e, **approach(Q, i, j, e["kind"]))
                    d["dist"] = float(np.abs(Q[i:j, 0] - (l if e["side"] == 0 else r)).min())
                    d["over"] = float(((Q[i:j, 0] - r) if e["side"] else (l - Q[i:j, 0])).max())
                    d["wb"] = float(min(e["y1"] - ya, ya + W - e["y2"]))
                    d.update(evidence(S, l, r, e["side"], e["y"], e["y1"], e["y2"]))
                    if Z is not None:                                          # the coarse curve map of the zone network
                        op, sg = (r, -1) if e["side"] == 0 else (l, 1)
                        xs = op + sg * np.arange(4, min(.5 * (r - l), 160), 4.)
                        yy = np.arange(e["y1"], max(e["y2"], e["y1"] + 1), 8.)
                        g = np.stack(np.meshgrid(xs, yy), -1).reshape(-1, 2)
                        cy, cx = np.clip((g[:, 1] / 16).astype(int), 0, Z.c.shape[0] - 1), np.clip((g[:, 0] / 4).astype(int), 0, Z.c.shape[1] - 1)
                        d["zc_in"] = float(Z.c[cy, cx].reshape(len(yy), len(xs)).max(1).mean() / 255)
                        g = np.column_stack([np.arange(l + 8, r - 8, 4.), np.full(len(np.arange(l + 8, r - 8, 4.)), e["y"])])
                        d["zc_line"] = Z.curve(g)
                    if T:
                        d["gain"], d["ok"], d["paired"] = pr.gain(kk, line(l, r, e["y"]))
                        d["gain"], d["nwin"] = d["gain"] / len(T.w), len(T.w)
                    got.append(d)
            for d in got:
                d["nev"] = len(got)
                out.append(d)
    return out


def cmd_cands(a):
    test = a.set == "test"
    tag = "test" if test else "b12"
    sub = ZC.read(a.name, a.root, test)
    sol = None if test else pd.read_csv(f"{MAIN}/train_curves_b12.csv", dtype={"id": str}).set_index("id")
    JOB["zips"] = sorted(glob.glob(f"{TEST}/probs_test_*.zip") if test else glob.glob(f"{FULL}/probs_*.zip"))
    where = {}
    for d in (("test_images_01", "test_images_02") if test else ("train_images_b12",)):
        where.update({f[:-4]: f"{MAIN}/{d}/{f}" for f in os.listdir(f"{MAIN}/{d}") if f.endswith(".tif")})
    items = [(w, c, None if test else sol.curves[w], None if test else sol.zone[w], a.borders, tag, where[w]) for w, c in zip(sub.id, sub.curves)]
    items.sort(key=lambda q: -len(q[1]) if isinstance(q[1], str) else 0)
    with Pool(a.jobs) as p:
        D = pd.DataFrame([x for r in p.map(cands_job, items, chunksize=1) for x in r])
    modes = pd.read_csv(f"{MAIN}/test_modes.csv", dtype={"id": str}).set_index("id").iloc[:, 0] if test else None
    D["mode"] = D.id.map(modes) if test else MU.modes_of(D.id.values)
    D["file"], D["root"] = a.name, a.root
    os.makedirs(WD, exist_ok=True)
    D.to_parquet(f"{WD}/{a.out}.parquet")
    print(f"== {a.name}: {len(D)} places at a border in {D.id.nunique()} wells, {D.groupby(['id', 'ya', 'slot']).ngroups} pieces")
    if not test:
        x = D[D.gain.notna()]
        g = x.gain / 415 * 1e6
        print(f"on curves with a partner {len(x)}; line annotated there (>= 70 % of it) {(x.ok >= .7).mean():.3f}; gains > 0: {(g > 0).sum()} {g.clip(lower=0).sum():+.0f}e-6, "
              f"< 0: {(g < 0).sum()} {g.clip(upper=0).sum():+.0f}e-6")


# ------------------------------------------------------------------------------------------- places from the wrap network
def merged(P, y0s, ya, yb):
    """(rows, left, right): the tiles' row probabilities on one grid of 2 rows."""
    n = int((yb - ya) // 2)
    v, w = np.zeros((2, n)), np.full(n, 1e-6)
    k = np.arange(P.shape[2])
    e = np.minimum(np.minimum(k + 1, len(k) - k) / 40, 1.0) ** 2 + 1e-3
    for q, y0 in zip(P, y0s):
        i = (int(y0) - ya) // 2 + k
        m = (i >= 0) & (i < n)
        v[:, i[m]] += q[:, m] * e[m]
        w[i[m]] += e[m]
    return ya + 2 * np.arange(n) + 1., v[0] / w / 255, v[1] / w / 255


def joint(L, R, reach=5):
    """S[i] = best sqrt(L[i] R[i + d]) over |d| <= reach rows / 2, and that d."""
    n = len(L)
    best, bd = np.zeros(n), np.zeros(n, int)
    for d in sorted(range(-reach, reach + 1), key=abs):
        r = np.zeros(n)
        a, b = max(0, -d), min(n, n - d)
        r[a:b] = R[a + d:b + d]
        q = np.sqrt(L * r)
        m = q > best + 1e-9
        best[m], bd[m] = q[m], d
    return best, bd


def net_job(item):
    import wrapnet_data as WT
    wid, cell, gt, zone, path, G, net, tag = item
    curves = parse(cell)
    Z = ZC.Zone(wid, net, tag) if net else None
    T = N.Truth(gt, zone) if isinstance(gt, str) else None
    S = Scan(path, JOB["zips"], wid)
    out, cache = [], {}
    for (k, ya, l, r), (y0s, P) in G.items():
        if T is not None and ya not in T.w:
            continue
        rows, L, R = merged(P, y0s, ya, ya + W)
        J, dd = joint(L, R)
        pk = N.peaks(J, .06, 2)
        c = N.clip(curves[k], ya, ya + W)
        Q, part = path_of(c)
        if len(Q) < 50:
            continue
        have = []
        for p in c:
            s = N.sampled([p])
            for i, j in WT.split_lines(s, l, r):
                a, b = (s[i], s[j]) if s[i, 0] < s[j, 0] else (s[j], s[i])
                have.append((a[1], b[1]))
        have = np.array(have).reshape(-1, 2)
        hp = [float(max(J[max(int((v.mean() - ya) // 2) - 3, 0):int((v.mean() - ya) // 2) + 4], default=0.)) for v in have]
        if T is not None and ya not in cache:
            idx = [q for q, u in enumerate(curves) if any(p[:, 1].max() >= ya and p[:, 1].min() <= ya + W for p in u)]
            loc = [N.clip(curves[q], ya, ya + W) for q in idx]
            cache = {ya: (Pairs(T, ya, loc), {q: i for i, q in enumerate(idx)})}
        tl, tr = cKDTree(Q), None
        del tr
        inner = (Q[:, 0] > l + 15) & (Q[:, 0] < r - 15)
        ends = []                                                            # rows where our path stops or starts
        for p in c:
            ends += [p[0], p[-1]]
        ends = np.array(ends)
        got = []
        for i, v in pk:
            lo, hi = max(i - 1, 0), min(i + 2, len(L))
            j = i + dd[i]
            lo2, hi2 = max(j - 1, 0), min(j + 2, len(R))
            yl = float((rows[lo:hi] * L[lo:hi]).sum() / max(L[lo:hi].sum(), 1e-6))
            yr = float((rows[lo2:hi2] * R[lo2:hi2]).sum() / max(R[lo2:hi2].sum(), 1e-6))
            y = (yl + yr) / 2
            if not (ya + 2 < min(yl, yr) and max(yl, yr) < ya + W - 2):
                continue
            if len(have) and (np.abs(have - [yl, yr]).max(1) <= 5).any():
                continue
            dl, dr = float(tl.query([l, yl])[0]), float(tl.query([r, yr])[0])
            side = int(dr < dl)
            near = np.abs(Q[:, 1] - y) <= 3
            e = ends[np.abs(ends[:, 1] - (yr if side else yl)) <= 8]
            f = dict(id=wid, ya=ya, slot=k, l=l, r=r, w=r - l, y=y, yl=yl, yr=yr, side=side, J=float(v), PL=float(L[i]), PR=float(R[min(j, len(R) - 1)]),
                     massL=float(L[max(i - 6, 0):i + 7].sum()), massR=float(R[max(j - 6, 0):j + 7].sum()), dyl=yr - yl, dl=dl, dr=dr, dmin=min(dl, dr), dmax_=max(dl, dr),
                     ninner=int((near & inner).sum()), nnear=int(near.sum()), endd=float(np.abs(e[:, 0] - (r if side else l)).min()) if len(e) else 99.,
                     n=len(Q), xm=float(np.median(Q[:, 0])), nhave=len(have), phave=float(np.mean(hp)) if hp else -1.,
                     hnear=float(np.abs(have.mean(1) - y).min()) if len(have) else 999., wb=min(y - ya, ya + W - y))
            o = [u for u in pk if u[0] != i]
            f["npk"], f["pk_near"] = len(pk), float(min([abs(u[0] - i) * 2 for u in o], default=999))
            f["pk_best"] = float(max([u[1] for u in o if abs(u[0] - i) <= 12], default=0.))
            f["Jmean"], f["Jsum"] = float(np.mean([u[1] for u in pk])), float(sum(u[1] for u in pk))
            f.update(evidence(S, l, r, 1 if side else 0, y, y - 2, y + 2))
            if Z is not None:
                g = np.column_stack([np.arange(l + 8, r - 8, 4.), np.full(len(np.arange(l + 8, r - 8, 4.)), y)])
                f["zc_line"] = Z.curve(g)
                m = Z.section(y)[3]
                xs = np.arange(l + 4, r - 4, 4.)
                f["pz"], f["pzl"], f["pzr"] = float(Z.at(m[0], xs).mean()), float(Z.at(m[0], xs[:8]).mean()), float(Z.at(m[0], xs[-8:]).mean())
            got.append(f)
        if T is not None and got:
            pr, at = cache[ya]
            v, ok, paired = pr.gains(at[k], [np.array([[l + 1.5, f["yl"]], [r - 1.5, f["yr"]]]) for f in got])
            for f, q, o in zip(got, v, ok):
                f["gain"], f["ok"], f["paired"], f["nwin"] = q / len(T.w), o, paired, len(T.w)
        m = max(sum(f["J"] >= .3 for f in got), 1)                             # one more curve costs once, not per line
        for f in got:
            if f.get("paired") == -1 and f["gain"] == f["gain"]:
                f["gain"] /= m
        out += got
    return out


def single(D):
    """One scale range per place: the line of the more certain range among those within 5 rows on the same curve."""
    out, seen = [], {}
    for r in D.sort_values(["J", "pz"], ascending=False).itertuples():
        q = seen.setdefault((r.file, r.root, r.id, r.ya, r.slot), [])
        if all(abs(r.y - v) > 5 for v in q):
            q.append(r.y)
            out.append(r.Index)
    return D.loc[sorted(out)].reset_index(drop=True)


def cmd_net(a):
    test = a.set == "test"
    tag = "test" if test else "b12"
    sub = ZC.read(a.name, a.root, test).set_index("id").curves
    sol = None if test else pd.read_csv(f"{MAIN}/train_curves_b12.csv", dtype={"id": str}).set_index("id")
    JOB["zips"] = sorted(glob.glob(f"{TEST}/probs_test_*.zip") if test else glob.glob(f"{FULL}/probs_*.zip"))
    where = {}
    for d in (("test_images_01", "test_images_02") if test else ("train_images_b12",)):
        where.update({f[:-4]: f"{MAIN}/{d}/{f}" for f in os.listdir(f"{MAIN}/{d}") if f.endswith(".tif")})
    G = {}
    for f in sorted(glob.glob(f"{a.run}/pred_{a.pred}_*.csv")):
        m, P = pd.read_csv(f, dtype={"id": str}), np.load(f[:-4] + ".npz")["P"]
        for key, v in m.groupby(["id", "slot", "ya", "l", "r"]).indices.items():
            G.setdefault(key[0], {})[(int(key[1]), int(key[2]), float(key[3]), float(key[4]))] = (m.y0.values[v], P[v])
    items = [(w, sub[w], None if test else sol.curves[w], None if test else sol.zone[w], where[w], g, a.borders if a.borders != "zone" else None, tag) for w, g in G.items()]
    items.sort(key=lambda q: -len(q[5]))
    with Pool(a.jobs) as p:
        D = pd.DataFrame([x for r in p.map(net_job, items, chunksize=1) for x in r])
    modes = pd.read_csv(f"{MAIN}/test_modes.csv", dtype={"id": str}).set_index("id").iloc[:, 0] if test else None
    D["mode"] = D.id.map(modes) if test else MU.modes_of(D.id.values)
    D["file"], D["root"], D["src"] = a.name, a.root, "net"
    os.makedirs(WD, exist_ok=True)
    D.to_parquet(f"{WD}/{a.out}.parquet")
    print(f"== {a.name}: {len(D)} places from the network in {D.id.nunique()} wells, J >= .5: {(D.J >= .5).sum()}")
    if not test:
        x = D[D.gain.notna()]
        g = x.gain / 415 * 1e6
        print(f"on curves with a partner {len(x)}; gains > 0: {(g > 0).sum()} {g.clip(lower=0).sum():+.0f}e-6")
        for q in (.1, .2, .3, .4, .5, .6, .7, .8):
            m = x.J >= q
            print(f"   J >= {q}: {m.sum()} lines, annotated {(x.ok[m] >= .7).mean():.2f}, gain {g[m].sum():+.0f}e-6 (wins {g[m].clip(lower=0).sum():+.0f}, losses {g[m].clip(upper=0).sum():+.0f})")


FN = ["w", "side", "J", "PL", "PR", "massL", "massR", "dyl", "dl", "dr", "dmin", "dmax_", "ninner", "nnear", "endd", "n", "xm", "nhave", "phave", "hnear", "wb", "npk", "pk_near",
      "pk_best", "Jmean", "Jsum", "ink_out", "ink_e", "ink_e_far", "pm_out", "pm_e", "pm_line", "pm_ref", "ink_line", "zc_line", "pz", "pzl", "pzr", "WJ", "Wn", "Whave", "Wph", "LJ", "Ln", "is1",
      "isP"]


def frame_net(D):
    D = D.copy()
    if "zc_line" not in D:
        D["zc_line"] = np.nan
    D["is1"], D["isP"] = (D["mode"] == "1").astype(int), (D["mode"] == "P").astype(int)
    g = D.groupby(["file", "id"])                                                     # how the network sees the whole well
    D["WJ"], D["Wn"] = g.J.transform(lambda v: np.sort(v.values)[-20:].mean()), g.J.transform(lambda v: (v >= .4).sum())
    D["Whave"], D["Wph"] = g.nhave.transform("mean"), g.phave.transform(lambda v: v[v >= 0].mean() if (v >= 0).any() else -1.)
    D["lane"] = (D.r / 12).round().astype(int).astype(str) + "_" + (D.l / 12).round().astype(int).astype(str)
    g = D.groupby(["file", "id", "lane"])
    D["LJ"], D["Ln"] = g.J.transform("mean"), g.J.transform("size")
    return D


# ------------------------------------------------------------------------------------------------------------- gate
F = ["side", "w", "pl", "pr", "n", "xm", "y1y2", "hug", "nhug", "ngap", "bef", "aft", "st12", "dx12", "st40", "dx40", "dist", "over", "wb", "ink_in", "ink_rows", "ink_out",
     "ink_e", "ink_b", "ink_e_far", "pm_in", "pm_out", "pm_e", "pm_b", "pm_line", "pm_ref", "ink_line", "nev", "k_exit", "k_entry", "k_touch", "d_ink", "d_pm", "d_line", "zc_in",
     "zc_line", "L_ink", "L_pm", "L_n", "L_hug", "S_ink", "S_pm", "S_n", "is1", "isP"]


def frame(D):
    D = D.copy()
    for c in ("zc_in", "zc_line"):
        if c not in D:
            D[c] = np.nan
    D["y1y2"] = D.y2 - D.y1
    for k in ("exit", "entry", "touch"):
        D[f"k_{k}"] = (D.kind == k).astype(int)
    D["d_ink"], D["d_pm"], D["d_line"] = D.ink_in - D.ink_out, D.pm_in - D.pm_out, D.pm_line - D.pm_ref
    D["is1"], D["isP"] = (D["mode"] == "1").astype(int), (D["mode"] == "P").astype(int)
    g = D.groupby(["file", "id", "slot"])                                              # the same curve over the whole well
    D["L_ink"], D["L_pm"], D["L_n"], D["L_hug"] = g.d_ink.transform("mean"), g.d_pm.transform("mean"), g.y.transform("size"), g.hug.transform("mean")
    D["lane"] = D.side.astype(str) + "_" + (D.r / 12).round().astype(int).astype(str) + "_" + (D.l / 12).round().astype(int).astype(str)
    g = D.groupby(["file", "id", "lane"])                                              # every curve at this border of the well
    D["S_ink"], D["S_pm"], D["S_n"] = g.d_ink.transform("mean"), g.d_pm.transform("mean"), g.y.transform("size")
    return D


def fit_predict(tr, te, seeds=1, seed0=0, cap=.002):
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    u = tr.gain.notna() & (tr.gain.abs() > 1e-9)
    y, w = (tr.gain[u] > 0).astype(int), np.minimum(tr.gain.abs()[u], cap)
    w = (w / w.mean()).values
    fs = FN if "J" in tr else F
    X, Z = tr.loc[u, fs].fillna(-1.), te[fs].fillna(-1.)
    p = np.zeros(len(te))
    for s in range(seeds):
        for m in (ExtraTreesClassifier(300, min_samples_leaf=5, max_features=.4, random_state=seed0 + s, n_jobs=30),
                  HistGradientBoostingClassifier(max_iter=300, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=5.,
                                                 max_features=.5, random_state=seed0 + s)):
            p += m.fit(X, y, sample_weight=w).predict_proba(Z)[:, 1] / (2 * seeds)
    return p


# the network's evidence with its logic fixed (as in zonecut.py): more readily when the ends are more certain, the curve comes
# closer to a border there, and the well / curve shows more such lines
MONO = {"J": 1, "PL": 1, "PR": 1, "dmin": -1, "endd": 0, "WJ": 1, "Wn": 1, "LJ": 1, "Jmean": 1, "Whave": 1, "nhave": 1, "Wph": 1, "phave": 1, "pk_best": -1, "pk_near": 0, "pz": 1,
        "ninner": 0, "n": 0, "w": 0}


def fit_mono(tr, te, seeds=1, seed0=0, cap=.002):
    from sklearn.ensemble import HistGradientBoostingClassifier
    u = tr.gain.notna() & (tr.gain.abs() > 1e-9)
    y, w = (tr.gain[u] > 0).astype(int), np.minimum(tr.gain.abs()[u], cap)
    w, fs = (w / w.mean()).values, list(MONO)
    p = np.zeros(len(te))
    for s in range(seeds):
        m = HistGradientBoostingClassifier(max_iter=150, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=150, l2_regularization=20.,
                                           monotonic_cst=[MONO[c] for c in fs], random_state=seed0 + s)
        p += m.fit(tr.loc[u, fs], y, sample_weight=w).predict_proba(te[fs])[:, 1] / seeds
    return p


def gate(tr, te, kind, **kw):
    return fit_mono(tr, te, **kw) if kind == "mono" else fit_predict(tr, te, **kw) if kind == "free" else (fit_mono(tr, te, **kw) + fit_predict(tr, te, **kw)) / 2


def oof(D, parts=2, kind="free"):
    p = np.zeros(len(D))
    for s in range(parts):
        f = MU.folds_of(D.id.values, 5, s)
        for k in range(5):
            if (f == k).any():
                p[f == k] += gate(D[f != k], D[f == k], kind, seed0=s) / parts
    return p


def choose(D, thr):
    """Accepted lines: p >= thr, one scale range per place, nothing within 5 rows of a better line of the same curve."""
    k = D[D.p >= thr].sort_values("p", ascending=False)
    out, seen = [], {}
    for r in k.itertuples():
        q = seen.setdefault((r.id, r.ya, r.slot), [])
        if all(abs(r.y - v) > 5 for v in q):
            q.append(r.y)
            out.append(r.Index)
    return D.loc[out]


def apply_job(item):
    wid, cell, rows = item
    cell = json.loads(cell)
    for g in rows:
        cell[g["slot"]] = cell[g["slot"]] + [None, [round(g["l"] + 1.5, 2), round(g["yl"], 2)], [round(g["r"] - 1.5, 2), round(g["yr"], 2)]]
    return wid, json.dumps(cell, separators=(",", ":"))


def write_back(sub, K, jobs):
    if "yl" not in K:
        K = K.assign(yl=K.y, yr=K.y)
    by = {w: v[["slot", "l", "r", "yl", "yr"]].to_dict("records") for w, v in K.groupby("id")}
    s = sub.copy()
    with Pool(jobs) as p:
        new = dict(p.map(apply_job, [(w, c, by[w]) for w, c in zip(sub.id, sub.curves) if w in by], chunksize=1))
    s["curves"] = [new.get(w, c) for w, c in zip(sub.id, sub.curves)]
    return s


def load(tags):
    out = []
    for t in tags:
        d = pd.read_parquet(f"{WD}/{t}.parquet").assign(tag=t)
        out.append(frame_net(single(d)) if "J" in d else frame(d))
    return pd.concat(out, ignore_index=True)


def cmd_fit(a):
    D = load(a.tags)
    D["p"] = oof(D, kind=a.gate)
    D.to_parquet(f"{WD}/oof_{a.save or 'last'}.parquet")
    for t in a.tags:
        x = D[(D.tag == t) & D.gain.notna()]
        g = x.gain / 415 * 1e6
        o = np.argsort(x.p.values)
        y = (x.gain.values[o] > 0)
        auc = ((np.arange(1, len(y) + 1) * y).sum() - y.sum() * (y.sum() + 1) / 2) / max(y.sum() * (~y).sum(), 1)
        print(f"{t}: AUC {auc:.3f}, oracle {g.clip(lower=0).sum():+.0f}e-6 | " + " | ".join(f"p>={q}: {(x.p >= q).sum()} {g[x.p >= q].sum():+.0f}" for q in (.1, .2, .3, .4, .5, .6, .7, .8, .9)))
    lock = set(open(f"{MAIN}/rounds/lockbox-v4-pool8.txt").read().split())
    for t in a.tags[:a.score]:
        x = D[D.tag == t]
        sub = ZC.read(a.on or x.file.iloc[0], x.root.iloc[0], False)
        base = MU.score_b12(sub)
        mode = pd.Series(MU.modes_of(base.index), index=base.index)
        for q in a.thr:
            k = choose(x, q)
            s = write_back(sub, k, a.jobs)
            per = MU.score_b12(s)
            from holecut import verdict
            verdict(f"{t} ({x.file.iloc[0]}): lines p >= {q}: {len(k)} in {k.id.nunique()} wells", per, base, mode, lock)
            if a.save and t == a.tags[0] and q == a.thr[0]:
                MU.write_sub(s, f"{MAIN}/eval/{a.save}/submission.csv.zip")


def cmd_test(a):
    D, T = load(a.tags), load([a.tcands])
    T["p"] = gate(D, T, a.gate, seeds=3)
    k = choose(T, a.thr[0])
    sub = ZC.read(a.on or T.file.iloc[0], T.root.iloc[0], True)
    s = write_back(sub, k, a.jobs)
    MU.write_sub(s, f"{MAIN}/subs/{a.out}/submission.csv.zip")
    T.to_parquet(f"{MAIN}/subs/{a.out}/wraps.parquet")
    print(f"== {T.file.iloc[0]} -> subs/{a.out}: {len(k)} lines of {len(T)} places in {k.id.nunique()} wells; cells changed {(s.curves.values != sub.curves.values).sum()}")
    print("   wells by mode:", k.groupby("mode").id.nunique().to_dict(), "of", T.groupby("mode").id.nunique().to_dict())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cands", "net", "fit", "test"])
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--root", default=MAIN)
    ap.add_argument("--set", default="b12")
    ap.add_argument("--borders", default="zone")
    ap.add_argument("--pred")
    ap.add_argument("--run")
    ap.add_argument("--out")
    ap.add_argument("--save")
    ap.add_argument("--on", help="draw the lines in this file (same curve numbers) instead of the candidates' own")
    ap.add_argument("--gate", default="free", choices=["free", "mono", "mean"])
    ap.add_argument("--tcands")
    ap.add_argument("--thr", type=float, nargs="+", default=[.5])
    ap.add_argument("--score", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=48)
    a = ap.parse_args()
    a.name = a.tags[0]
    {"cands": cmd_cands, "net": cmd_net, "fit": cmd_fit, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
