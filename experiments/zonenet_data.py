"""Training tiles for the zone network (kernels/zonenet/zonenet.py). VM.

The host scores only the tracks in which an annotator traced at least one curve; a zone rectangle = the track's scale
limits + 25 px on both sides, limited to the annotated depth range (zonefit: the left margin is 24-28 px for most of the
19,841 rectangles). So the rectangles label, for free, where the track borders are and which tracks were annotated.

A tile = 3,072 rows of the full scan (not the zone crop), 1/4 in y and 1/2 in x (JPEG, RGB, at most 1,024 wide), plus a
coarse raster of the annotated curves (16 rows x 4 px per cell, PNG).

  python experiments/zonenet_data.py [--urls FILE] b01 ... b12      -> $ROGII_MAIN/zonenet/tiles/<batch>.bin + .csv
      --urls: "url<TAB>file name" lines (presigned PUT); every finished batch is uploaded and its .bin deleted
  python experiments/zonenet_data.py --scan [--urls FILE] b12 test   inference tiles of whole scans: scan_<set>.bin + .csv
                                                                     (every 2,048 rows; scans wider than 2,048 px in steps)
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

MAIN = os.environ.get("ROGII_MAIN", "/data/rogii")
OUT = f"{MAIN}/zonenet/tiles"
Image.MAX_IMAGE_PIXELS = None
TR, DY, DX, MAXW = 3072, 4, 2, 2048            # scan rows per tile, reduction in y and x, scan columns per tile
CY, CX = 16, 4                                 # scan rows / px per cell of the curve raster


def cut(A, y0, x0):
    """The tile at (y0, x0) of a scan array: uint8 (TR / DY, w / DX, 3), white outside the scan."""
    H, W = A.shape[:2]
    w = min(MAXW, W - x0)
    w -= w % DX
    a, b = max(y0, 0), min(y0 + TR, H)
    t = np.full((TR, w, 3), 255, np.uint8)
    if b > a:
        t[a - y0:b - y0] = A[a:b, x0:x0 + w]
    return cv2.resize(t, (w // DX, TR // DY), interpolation=cv2.INTER_AREA)


def raster(parts, y0, x0):
    c = np.zeros((TR // CY, MAXW // CX), np.uint8)
    for p in parts:
        if p[:, 1].max() < y0 or p[:, 1].min() > y0 + TR:
            continue
        q = np.floor((p - [x0, y0]) / [CX, CY]).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(c, [q], False, 255, 1)
    return c


def parts_of(cell):
    out = []
    for c in json.loads(cell):
        cur = []
        for p in c + [None]:
            if p is None:
                if len(cur) > 1:
                    out.append(np.asarray(cur, float))
                cur = []
            else:
                cur.append(p)
    return out


def well(item):
    wid, batch, cell, zone, nmax = item
    try:
        A = np.asarray(Image.open(f"{MAIN}/train_images_{batch}/{wid}.tif").convert("RGB"))
        parts = parts_of(cell)
    except Exception as e:  # noqa: BLE001
        return wid, None, repr(e)
    rng = np.random.default_rng(zlib.crc32(wid.encode()) + 11)
    z = np.asarray(json.loads(zone), float).reshape(-1, 4)
    top, bot, W = z[:, 1].min(), z[:, 3].max(), A.shape[1]
    n = int(np.clip(round((bot - top) / 2400), 4, nmax))
    lo, hi = top - 900, max(bot - TR + 900, top - 899)
    out = []
    for i in range(n):
        y0 = int(lo + (i + rng.random()) / n * (hi - lo))
        x0 = int(rng.integers(0, W - MAXW + 1)) if W > MAXW else 0
        t = cut(A, y0, x0)
        ok, j = cv2.imencode(".jpg", t[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        ok, m = cv2.imencode(".png", raster(parts, y0, x0))
        r = [[round(a - x0, 1), round(b - y0, 1), round(c - x0, 1), round(d - y0, 1)] for a, b, c, d in z if d > y0 and b < y0 + TR]
        out.append((y0, x0, t.shape[1], j.tobytes(), m.tobytes(), json.dumps(r)))
    return wid, out, None


def scan_well(item):
    wid, path = item
    A = np.asarray(Image.open(path).convert("RGB"))
    hh, ww = A.shape[:2]
    ys = list(range(-512, max(hh - 1024, -511), 2048))                      # every row lies in the inner part of a tile
    xs = [0] if ww <= MAXW else sorted({int(v) for v in np.linspace(0, ww - MAXW, int(np.ceil((ww - MAXW) / 1200)) + 1)})
    out = []
    for y0 in ys:
        for x0 in xs:
            t = cut(A, y0, x0)
            ok, j = cv2.imencode(".jpg", t[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
            out.append((y0, x0, t.shape[1], j.tobytes()))
    return wid, hh, ww, out


def upload(f, urls):
    if f in urls:
        r = subprocess.run(["curl", "-sSf", "--retry", "3", "-T", f"{OUT}/{f}", urls[f]], capture_output=True, text=True)
        print("uploaded" if r.returncode == 0 else f"FAILED {r.stderr[:200]}", f, flush=True)
        return r.returncode == 0
    return False


def scan(sets, urls):
    for name in sets:
        t0 = time.time()
        if name == "test":
            items = [(f[:-4], f"{MAIN}/{d}/{f}") for d in ("test_images_01", "test_images_02") for f in sorted(os.listdir(f"{MAIN}/{d}")) if f.endswith(".tif")]
        else:
            ids = pd.read_csv(f"{MAIN}/train_curves_{name}.csv", dtype={"id": str}, usecols=["id"]).id
            items = [(w, f"{MAIN}/train_images_{name}/{w}.tif") for w in ids]
        part, n, off, meta, f = 0, 0, 0, [], None

        def close():
            pd.DataFrame(meta, columns=["id", "H", "W", "y0", "x0", "w", "off", "len"]).to_csv(f"{OUT}/scan_{name}_{part}.csv", index=False)
            for e in ("bin", "csv"):
                if upload(f"scan_{name}_{part}.{e}", urls) and e == "bin":
                    os.remove(f"{OUT}/scan_{name}_{part}.bin")

        with Pool(40) as pool:
            for wid, hh, ww, out in pool.imap_unordered(scan_well, items, chunksize=1):
                if f is None:
                    f = open(f"{OUT}/scan_{name}_{part}.bin", "wb")
                for y0, x0, w, j in out:
                    f.write(j)
                    meta.append((wid, hh, ww, y0, x0, w, off, len(j)))
                    off += len(j)
                    n += 1
                if off > 2.5e9:
                    f.close()
                    close()
                    part, off, meta, f = part + 1, 0, [], None
        if f is not None:
            f.close()
            close()
        print(f"scan {name}: {n} tiles of {len(items)} wells in {part + 1} parts, {time.time() - t0:.0f} s", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    a = sys.argv[1:]
    urls = {}
    if a[0] == "--scan":
        a = a[1:]
        if a[0] == "--urls":
            urls = dict(x.rstrip("\r\n").split("\t")[::-1] for x in open(a[1]))
            a = a[2:]
        return scan(a, urls)
    if a[0] == "--urls":
        urls = dict(x.rstrip("\r\n").split("\t")[::-1] for x in open(a[1]))
        a = a[2:]
    for batch in a:
        t0 = time.time()
        sol = pd.read_csv(f"{MAIN}/train_curves_{batch}.csv", dtype={"id": str})
        items = [(w, batch, c, z, 6 if batch == "b12" else 14) for w, c, z in zip(sol.id, sol.curves, sol.zone)]
        off, meta, bad = 0, [], []
        with open(f"{OUT}/{batch}.bin", "wb") as f, Pool(48) as pool:
            for wid, out, err in pool.imap_unordered(well, items, chunksize=1):
                if err:
                    bad.append((wid, err))
                    continue
                for y0, x0, w, j, m, r in out:
                    f.write(j)
                    f.write(m)
                    meta.append((wid, y0, x0, w, off, len(j), off + len(j), len(m), r))
                    off += len(j) + len(m)
        d = pd.DataFrame(meta, columns=["id", "y0", "x0", "w", "off", "len", "moff", "mlen", "rects"])
        d.to_csv(f"{OUT}/{batch}.csv", index=False)
        print(f"{batch}: {len(d)} tiles of {d.id.nunique()} wells, {off / 1e6:.0f} MB, failed {len(bad)} {bad[:2]}, "
              f"{time.time() - t0:.0f} s", flush=True)
        for f in (f"{batch}.bin", f"{batch}.csv"):
            if upload(f, urls) and f.endswith(".bin") and batch != "b12":
                os.remove(f"{OUT}/{f}")


if __name__ == "__main__":
    main()
