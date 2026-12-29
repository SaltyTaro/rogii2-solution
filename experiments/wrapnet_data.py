"""Tiles for the wrap network (kernels/wrapnet/wrapnet.py). VM.

A curve that runs off the scale at one border of its track goes on at the opposite border; annotators join the two by a
flat line across the track (143,846 such lines in 2,950 of 5,913 train wells). The network sees the strip of one track
and the path of ONE curve as a tracer would have it (the lines taken out, the part on the other side usually missing),
and says in which rows a line belongs.

A tile = 704 rows of the strip [l - 12, r + 12] (l, r: limits of the curve's scale = zone rectangle -+ 25 px), width
resized to 384, JPEG + a path map (PNG: 1 = the level most of the curve is on, 2.. = parts on other levels, 200.. = the
stay at the border between two lines) + the lines' rows at the left and right border.

  python experiments/wrapnet_data.py train [--urls FILE] b01 ... b12
  python experiments/wrapnet_data.py pred NAME --root DIR --set b12|test --borders zone|v1 --out TAG [--urls FILE]
        tiles around every place where a piece of a finished file meets a border (its own path, lines taken out)
"""
import json
import os
import subprocess
import sys
import time
import zlib
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import secwin as N  # noqa: E402
from multiplicity import MAIN, W, parse  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
OUT = f"{MAIN}/wrapnet/tiles"
TR, TW, M = 704, 384, 12                       # rows, width and side margin (scan px) of a tile
PAD = 25.0
NEAR = 9.0


def strip(A, y0, l, r):
    """The tile's picture: rows y0 .. y0 + TR of the track, white outside the scan."""
    H, Wd = A.shape[:2]
    x0, x1 = int(round(l - M)), int(round(r + M))
    t = np.full((TR, x1 - x0, 3), 255, np.uint8)
    a, b, c, d = max(y0, 0), min(y0 + TR, H), max(x0, 0), min(x1, Wd)
    if b > a and d > c:
        t[a - y0:b - y0, c - x0:d - x0] = A[a:b, c:d]
    return cv2.resize(t, (TW, TR), interpolation=cv2.INTER_AREA if x1 - x0 >= TW else cv2.INTER_LINEAR)


def to_tile(p, y0, l, r):
    return np.column_stack([(p[:, 0] - (l - M)) * TW / (r - l + 2 * M), p[:, 1] - y0])


def split_lines(p, l, r, frac=.75, dy=12):
    """A sampled path (n, 2) -> [(first, last sample)] of its strokes from border to border."""
    if len(p) < 2:
        return []
    d = np.diff(p[:, 0])
    s = np.where(np.abs(d) > .9, np.sign(d), 0)
    e = np.r_[0, np.flatnonzero(np.diff(s)) + 1, len(s)]
    return [(int(a), int(b)) for a, b in zip(e[:-1], e[1:]) if s[a] != 0 and abs(p[b, 0] - p[a, 0]) >= frac * (r - l) and np.ptp(p[a:b + 1, 1]) <= dy]


def levels(parts, l, r):
    """(segments [(level, samples)], lines [(row at l, row at r)]) of an annotated curve; a line from r to l = level + 1."""
    seg, lines, lv = [], [], 0
    for q in parts:
        p = N.sampled([q])
        if len(p) < 2:
            continue
        if p[0, 1] > p[-1, 1]:
            p = p[::-1]
        a = 0
        for i, j in split_lines(p, l, r):
            if i > a:
                seg.append((lv, p[a:i + 1]))
            right_to_left = p[i, 0] > p[j, 0]
            yl, yr = (p[j, 1], p[i, 1]) if right_to_left else (p[i, 1], p[j, 1])
            lines.append((float(yl), float(yr)))
            lv += 1 if right_to_left else -1
            a = j
        if len(p) - a > 1:
            seg.append((lv, p[a:]))
    return seg, np.array(lines).reshape(-1, 2)


def well(item):
    wid, batch, cell, zone, nmax = item
    rng = np.random.default_rng(zlib.crc32(wid.encode()) + 5)
    z = np.asarray(json.loads(zone), float).reshape(-1, 4)
    C = []
    for parts in parse(cell):
        a = np.concatenate(parts)
        ov = [((a[:, 0] >= q[0]) & (a[:, 0] <= q[2]) & (a[:, 1] >= q[1]) & (a[:, 1] <= q[3])).sum() for q in z]
        q = z[int(np.argmax(ov))]
        l, r = q[0] + PAD, q[2] - PAD
        if r - l < 80:
            continue
        seg, lines = levels(parts, l, r)
        if not seg:
            continue
        touch = []
        for _, p in seg:
            m = (p[:, 0] <= l + NEAR) | (p[:, 0] >= r - NEAR)
            y = np.unique(np.rint(p[m, 1] / 8) * 8)
            if len(lines) and len(y):
                y = y[np.abs(y[:, None] - lines.mean(1)[None]).min(1) > 10]
            touch.append(y)
        touch = np.concatenate(touch) if touch else np.zeros(0)
        ys = np.concatenate([p[:, 1] for _, p in seg])
        C.append(dict(l=l, r=r, seg=seg, lines=lines, touch=touch, y0=ys.min(), y1=ys.max()))
    if not C:
        return wid, [], None
    jobs = []
    L = [(i, v) for i, c in enumerate(C) for v in c["lines"].mean(1)]
    Tt = [(i, v) for i, c in enumerate(C) for v in c["touch"]]
    for src, n in ((L, nmax // 2), (Tt, nmax // 3)):
        if src:
            for k in rng.choice(len(src), min(n, len(src)), replace=False):
                jobs.append(src[k])
    for _ in range(max(nmax // 6, 1)):
        i = int(rng.integers(len(C)))
        jobs.append((i, rng.uniform(C[i]["y0"], C[i]["y1"])))
    try:
        A = np.asarray(Image.open(f"{MAIN}/train_images_{batch}/{wid}.tif").convert("RGB"))
    except Exception as e:  # noqa: BLE001
        return wid, None, repr(e)
    out = []
    for i, v in jobs:
        c = C[i]
        l, r = c["l"], c["r"]
        y0 = int(v - rng.uniform(.15, .85) * TR)
        m = np.zeros((TR, TW), np.uint8)
        k = 2
        inside = [(lv, p, int(((p[:, 1] >= y0) & (p[:, 1] <= y0 + TR)).sum())) for lv, p in c["seg"]]
        inside = [q for q in inside if q[2]]
        tot = {}
        for lv, _, n in inside:
            tot[lv] = tot.get(lv, 0) + n
        main = max(tot, key=lambda q: tot[q]) if tot else 0                      # the level most of the curve is on HERE
        for lv, p, _ in sorted(inside, key=lambda q: q[0] == main):              # the main level on top
            q = np.rint(to_tile(p, y0, l, r) * 4).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(m, [q], False, 1 if lv == main else k, 2, cv2.LINE_8, 2)
            if lv != main:
                k = min(k + 1, 190)
        ln = c["lines"]
        ln = ln[(ln.mean(1) > y0 - 20) & (ln.mean(1) < y0 + TR + 20)] if len(ln) else ln
        ok, j = cv2.imencode(".jpg", strip(A, y0, l, r)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 87])
        ok, g = cv2.imencode(".png", m)
        out.append((y0, round(l, 1), round(r, 1), j.tobytes(), g.tobytes(), json.dumps(np.round(ln - y0, 1).tolist())))
    return wid, out, None


def upload(f, urls):
    if f in urls:
        r = subprocess.run(["curl", "-sSf", "--retry", "3", "-T", f"{OUT}/{f}", urls[f]], capture_output=True, text=True)
        print("uploaded" if r.returncode == 0 else f"FAILED {r.stderr[:200]}", f, flush=True)
        return r.returncode == 0
    return False


def cmd_train(batches, urls):
    for batch in batches:
        t0 = time.time()
        sol = pd.read_csv(f"{MAIN}/train_curves_{batch}.csv", dtype={"id": str})
        items = [(w, batch, c, z, 12 if batch == "b12" else 30) for w, c, z in zip(sol.id, sol.curves, sol.zone)]
        off, meta, bad = 0, [], []
        with open(f"{OUT}/{batch}.bin", "wb") as f, Pool(48) as pool:
            for wid, out, err in pool.imap_unordered(well, items, chunksize=1):
                if err:
                    bad.append((wid, err))
                    continue
                for y0, l, r, j, g, ln in out:
                    f.write(j)
                    f.write(g)
                    meta.append((wid, y0, l, r, off, len(j), off + len(j), len(g), ln))
                    off += len(j) + len(g)
        d = pd.DataFrame(meta, columns=["id", "y0", "l", "r", "off", "len", "moff", "mlen", "lines"])
        d.to_csv(f"{OUT}/{batch}.csv", index=False)
        print(f"{batch}: {len(d)} tiles of {d.id.nunique()} wells, with lines {(d.lines != '[]').mean():.2f}, {off / 1e6:.0f} MB, failed {len(bad)} "
              f"{bad[:2]}, {time.time() - t0:.0f} s", flush=True)
        for f in (f"{batch}.bin", f"{batch}.csv"):
            if upload(f, urls) and f.endswith(".bin") and batch != "b12":
                os.remove(f"{OUT}/{f}")


# ------------------------------------------------------------------------------------------- tiles of a finished file
def pred_well(item):
    import wrap as R
    import zonecut as ZC
    wid, cell, zone, net, tag, path, yas = item
    curves = parse(cell) if isinstance(cell, str) else []
    if not curves:
        return []
    RG = R.true_ranges(zone) if net == "zone" else R.net_ranges(ZC.Zone(wid, net, tag))
    if not RG:
        return []
    A, out = None, []
    for k, c in enumerate(curves):
        lo, hi = min(p[:, 1].min() for p in c), max(p[:, 1].max() for p in c)
        for ya in range(int(lo // W) * W, int(hi) + 1, W):
            if yas is not None and ya not in yas:
                continue
            q = N.clip(c, ya, ya + W)
            P, part = R.path_of(q)
            if len(P) < 50:
                continue
            done = set()
            for l, r, a, b, pl, pr in (RG if net == "zone" else R.fitting(RG, P)):
                key = (round(l / 6), round(r / 6))
                m = (P[:, 1] >= a) & (P[:, 1] <= b)
                if m.sum() < 50 or key in done:
                    continue
                Q = P[m]
                if ((Q[:, 0] >= l - 14) & (Q[:, 0] <= r + 14)).mean() < .95:
                    continue
                near = Q[(Q[:, 0] <= l + 14) | (Q[:, 0] >= r - 14), 1]
                if not len(near):
                    continue
                done.add(key)
                ys = np.unique(np.rint(near))
                tops, t = [], ys[0] - 120
                while True:                                              # tiles of 704 rows until every such row is >= 100 rows inside
                    tops.append(int(t))
                    rest = ys[ys > t + TR - 100]
                    if not len(rest):
                        break
                    t = max(rest[0] - 120, t + 300)
                # the whole curve's path around the tile (also from the windows next door), lines taken out
                segs = []
                for p in N.clip(c, tops[0] - 5, tops[-1] + TR + 5):
                    s = N.sampled([p])
                    u = 0
                    for i, j in split_lines(s, l, r):
                        if i > u:
                            segs.append(s[u:i + 1])
                        u = j
                    if len(s) - u > 1:
                        segs.append(s[u:])
                if A is None:
                    A = np.asarray(Image.open(path).convert("RGB"))
                for y0 in tops:
                    g = np.zeros((TR, TW), np.uint8)
                    for s in segs:
                        if s[:, 1].max() >= y0 and s[:, 1].min() <= y0 + TR:
                            cv2.polylines(g, [np.rint(to_tile(s, y0, l, r) * 4).astype(np.int32).reshape(-1, 1, 2)], False, 1, 2, cv2.LINE_8, 2)
                    j = cv2.imencode(".jpg", strip(A, y0, l, r)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()
                    out.append((wid, k, ya, round(l, 2), round(r, 2), y0, j, cv2.imencode(".png", g)[1].tobytes()))
    return out


def cmd_pred(name, root, which, borders, tag, urls):
    test = which == "test"
    sub = pd.read_csv(f"{root}/{'subs' if test else 'eval'}/{name}/submission.csv.zip", dtype={"id": str})
    where = {}
    for d in (("test_images_01", "test_images_02") if test else ("train_images_b12",)):
        where.update({f[:-4]: f"{MAIN}/{d}/{f}" for f in os.listdir(f"{MAIN}/{d}") if f.endswith(".tif")})
    sol = None if test else pd.read_csv(f"{MAIN}/train_curves_b12.csv", dtype={"id": str}).set_index("id")
    items = [(w, c, None if test else sol.zone[w], borders, which, where[w], None) for w, c in zip(sub.id, sub.curves)]
    items.sort(key=lambda q: -len(q[1]) if isinstance(q[1], str) else 0)
    t0, part, off, n, meta, f = time.time(), 0, 0, 0, [], None

    def close():
        f.close()
        pd.DataFrame(meta, columns=["id", "slot", "ya", "l", "r", "y0", "off", "len", "moff", "mlen"]).to_csv(f"{OUT}/pred_{tag}_{part}.csv", index=False)
        for e in ("bin", "csv"):
            if upload(f"pred_{tag}_{part}.{e}", urls) and e == "bin":
                os.remove(f"{OUT}/pred_{tag}_{part}.bin")

    with Pool(40) as pool:
        for out in pool.imap_unordered(pred_well, items, chunksize=1):
            for wid, k, ya, l, r, y0, j, g in out:
                if f is None:
                    f = open(f"{OUT}/pred_{tag}_{part}.bin", "wb")
                f.write(j)
                f.write(g)
                meta.append((wid, k, ya, l, r, y0, off, len(j), off + len(j), len(g)))
                off += len(j) + len(g)
                n += 1
            if off > 1.5e9:
                close()
                part, off, meta, f = part + 1, 0, [], None
    if f is not None:
        close()
    print(f"pred {tag} ({name}): {n} tiles in {part + 1} parts, {time.time() - t0:.0f} s", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    a, o = [], {}
    it = iter(sys.argv[1:])
    for v in it:
        if v.startswith("--"):
            o[v[2:]] = next(it)
        else:
            a.append(v)
    urls = dict(x.rstrip("\r\n").split("\t")[::-1] for x in open(o["urls"])) if "urls" in o else {}
    if a[0] == "train":
        cmd_train(a[1:], urls)
    else:
        cmd_pred(a[1], o.get("root", MAIN), o.get("set", "b12"), o.get("borders", "v1"), o["out"], urls)


if __name__ == "__main__":
    main()
