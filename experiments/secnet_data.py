"""Training tiles for the section-boundary network (kernels/secnet/secnet.py). VM.

A tile = 1,280 rows of the full scan, resized to 640 x 512 (JPEG, RGB). Targets from the annotators' zone rectangles:
a = last row of the upper section, b = first row of the lower one (annotated curves start within 3 rows of b). 90 % of
the 2,973 boundaries with a gap <= 300 rows are clean (no annotated curve runs through); boundaries where only some
tracks change, longer gaps and rows outside the zone carry no label (ignored in the loss).

  python experiments/secnet_data.py b01 b02 ... b12      -> $ROGII_MAIN/secdet/tiles/<batch>.bin + <batch>.csv
"""
import json
import os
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
import sections as S  # noqa: E402

MAIN = os.environ.get("ROGII_MAIN", "/data/rogii")
OUT = f"{MAIN}/secdet/tiles"
Image.MAX_IMAGE_PIXELS = None
TR, TW, DS = 1280, 512, 2
MAXGAP = 300


def well_labels(zone, cell):
    """(clean boundaries [(a, b)], ignored row ranges [(lo, hi)]) of one annotated well."""
    z = np.asarray(json.loads(zone), float).reshape(-1, 4)
    pos, ign = [], [(-1e9, z[:, 1].min() + 60), (z[:, 3].max() - 60, 1e9)]
    for a, b, _, _ in S.zone_bounds(zone):
        end, thr = np.abs(z[:, 3] - a) <= 40, (z[:, 1] < a - 60) & (z[:, 3] > b + 60)
        w = [(z[m, 2] - z[m, 0]).sum() for m in (end, thr)]
        if b - a <= MAXGAP and w[1] <= 0.3 * (w[0] + w[1]):
            pos.append((min(a, b), b))
        else:
            ign.append((a - 80, b + 80))
    for g in S.gt_bands(cell):                          # curves end / start without a zone boundary: not a clean label
        if g["kind"] != "null" and not any(p[0] - 80 <= g["b"] and p[1] + 80 >= g["a"] for p in pos):
            ign.append((g["a"] - 80, g["b"] + 80))
    return pos, ign


def tile(A, y0):
    H = A.shape[0]
    a, b = max(y0, 0), min(y0 + TR, H)
    t = np.full((TR, A.shape[1], 3), 255, np.uint8)
    if b > a:
        t[a - y0:b - y0] = A[a:b]
    return cv2.resize(t, (TW, TR // DS), interpolation=cv2.INTER_AREA)


def well(item):
    wid, batch, cell, zone, hard = item
    try:
        A = np.asarray(Image.open(f"{MAIN}/train_images_{batch}/{wid}.tif").convert("RGB"))
    except Exception as e:  # noqa: BLE001
        return wid, None, repr(e)
    rng = np.random.default_rng(zlib.crc32(wid.encode()) + 7)
    pos, ign = well_labels(zone, cell)
    z = np.asarray(json.loads(zone), float).reshape(-1, 4)
    rows = []
    for a, b in pos:
        for off in (-350, 0, 350):
            rows.append(("pos", (a + b) / 2 + off + rng.uniform(-40, 40)))
    rows += [("hard", r) for r in hard[:6]]
    lo, hi = z[:, 1].min(), z[:, 3].max()
    rows += [("rand", r) for r in rng.uniform(lo, max(hi, lo + 1), 3)]
    out = []
    for kind, c in rows:
        y0 = int(c) - TR // 2
        ok, j = cv2.imencode(".jpg", tile(A, y0)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        loc = lambda v: [[round(p - y0, 1), round(q - y0, 1)] for p, q in v if q > y0 and p < y0 + TR]  # noqa: E731
        out.append((kind, y0, j.tobytes(), json.dumps(loc(pos)), json.dumps([[max(p, -9999), min(q, 99999)] for p, q in loc(ign)])))
    return wid, out, None


def main():
    os.makedirs(OUT, exist_ok=True)
    for batch in sys.argv[1:]:
        t0 = time.time()
        sol = pd.read_csv(f"{MAIN}/train_curves_{batch}.csv", dtype={"id": str})
        m = pd.read_parquet(f"{MAIN}/secdet/mined_{batch}.parquet")
        m = m[(m.kind == "hard")].sort_values("p0", ascending=False)
        hard = {w: list(v.row) for w, v in m.groupby("id")}
        items = [(w, batch, c, z, hard.get(w, [])) for w, c, z in zip(sol.id, sol.curves, sol.zone)]
        off, meta, bad = 0, [], []
        with open(f"{OUT}/{batch}.bin", "wb") as f, Pool(48) as pool:
            for wid, out, err in pool.imap_unordered(well, items, chunksize=1):
                if err:
                    bad.append((wid, err))
                    continue
                for kind, y0, j, pos, ign in out:
                    f.write(j)
                    meta.append((wid, kind, y0, off, len(j), pos, ign))
                    off += len(j)
        d = pd.DataFrame(meta, columns=["id", "kind", "y0", "off", "len", "pos", "ign"])
        d.to_csv(f"{OUT}/{batch}.csv", index=False)
        print(f"{batch}: {len(d)} tiles {d.kind.value_counts().to_dict()}, {off / 1e6:.0f} MB, with a boundary "
              f"{(d.pos != '[]').mean():.2f}, failed {len(bad)} {bad[:2]}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
