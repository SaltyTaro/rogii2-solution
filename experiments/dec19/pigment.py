"""Collect evidence for distinct printed strokes over a sequence of narrow crops.

Long, stationary runs of grey pixels in the original coordinate system are
probably grid lines. Mask these before checking how many separate grey strokes
move with the other inks. Global features are independent of slot ordering.
"""

from pathlib import Path
import argparse
import time

import numpy as np
from numba import njit
import pandas as pd
import wells as w


@njit(cache=True)
def count(image, center):
    ks = (0, 4, 100, 20, 62)
    code = np.full(125, -1, np.int32)
    for i, c in enumerate(ks):
        code[c] = i
    n, h, width, _ = image.shape
    offset = 12
    terms = 23
    f = np.zeros((n, 5, terms), np.float32)
    for z in range(n):
        lo = center[z].min()
        size = center[z].max() - lo + width + 1
        rows = np.zeros((h, 2), np.int32)
        seen = np.zeros(size, np.int32)
        gray = np.zeros(size, np.int32)
        for j in range(h):
            dx = center[z, j] - lo
            for u in range(2):
                for k in range(offset, width - offset):
                    c = image[z, j, k, u]
                    if c == 62:
                        gray[dx + k] += 1
                        rows[j, u] += 1
                    if c == 62 or c == 124:
                        seen[dx + k] += 1
        runs = np.zeros((5, 8), np.int32)
        last = np.full(5, -1, np.int32)
        for j in range(h):
            dx = center[z, j] - lo
            for u in range(2):
                runs[:] = 0
                for k in range(offset, width - offset):
                    c = code[image[z, j, k, u]]
                    if c == -1:
                        continue
                    r = f[z, c]
                    r[0] += 1
                    if c == 4 and (
                        rows[j, u] >= 35 or gray[dx + k] > max(40, 0.42 * seen[dx + k])
                    ):
                        continue
                    info = runs[c]
                    if info[0] == 0:
                        info[1] = k
                        info[3] = 1
                    else:
                        if k - info[2] > 5:
                            info[3] += 1
                        info[4] = max(info[4], k - info[2])
                    info[0] += 1
                    info[2] = k
                    if k - info[5] == 1:
                        info[6] += 1
                    else:
                        info[6] = 1
                    info[5] = k
                    info[7] = max(info[7], info[6])
                for c in range(5):
                    r = f[z, c]
                    num, first, end, strokes, gap, _, _, wide = runs[c]
                    r[1] += num
                    r[2] += num > 0
                    if num == 0:
                        continue
                    r[3] += num >= 2
                    r[4] += num >= 3
                    r[5] += num >= 4
                    r[6] += num >= 6
                    r[7] += num >= 9
                    r[8] += wide >= 3
                    r[9] += wide >= 4
                    r[10] += wide >= 5
                    r[11] += strokes >= 2
                    r[12] += strokes >= 3
                    r[13] += gap >= 11
                    r[14] += gap >= 18
                    r[15] += end - first
                    r[16] += min(abs(end + first - width) * 0.5, 30.0)
                    r[17] += abs(end + first - width) > 24
                    r[18] += end - first >= 8 and num <= 5
                    r[19] += strokes == 1 and num == 1
                    d = 2 * j + u - last[c]
                    if last[c] >= 0:
                        r[20] += d >= 3
                        r[21] += d >= 6
                        r[22] += d >= 11
                    last[c] = 2 * j + u
    return f / (2 * h)


def aggregate(f):
    out = {}
    for n, x in (
        ("mean", np.mean(f, 0)),
        ("std", np.std(f, 0)),
        ("high", np.percentile(f, 85, 0)),
        ("low", np.percentile(f, 15, 0)),
    ):
        for i, c in enumerate("KBRGL"):
            out.update({f"{n}_{c}{j}": v for j, v in enumerate(x[i])})
        for i, c in enumerate("GRL"):
            a = x[(3, 2, 4)[i]]
            ref = (x[1] + x[2]) / 2
            for j in (0, 1, 2, 4, 8, 11, 13, 15, 20, 21):
                out[f"{n}_rel{c}{j}"] = a[j] / max(0.002, ref[j])
    return out


def one(path):
    with np.load(path) as z:
        slots = z["slots"]
        tag = str(z["tag"])
        center = z["center"]
        hist = z["hist"]
    if tag.startswith("b") and tag not in {f"b{i:02d}" for i in range(1, 12)}:
        raise ValueError("Unexpected batch")
    n = (slots >= 0).sum(1)
    sel = n >= 6
    if not sel.any():
        return
    raw = np.load(path.with_suffix(".npy"), mmap_mode="r")
    f = count(raw, center)
    denom = hist.sum() - hist[np.arange(1, 5) * 31].sum()
    purity = hist[[0, 4, 20, 100]].sum() / max(1, denom)
    y = int(np.bincount(n[sel]).argmax())
    return {
        "id": path.stem,
        "split": tag,
        "prior": y,
        "n": sel.sum(),
        "pure": purity,
        **aggregate(f[sel]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=15)
    a = p.parse_args()
    t = time.monotonic()
    files = [q for folder in a.root for q in sorted(folder.glob("*.npz"))]
    result = [one(files.pop())]
    with w.fork().Pool(a.jobs) as pool:
        for j, r in enumerate(pool.imap_unordered(one, files, chunksize=1), 2):
            result.append(r)
            if j % 200 == 0:
                print(f"{j} wells in {time.monotonic() - t:.1f}s")
    df = pd.DataFrame([d for d in result if d is not None]).sort_values("id")
    df.to_parquet(a.out, index=False)
    train = df[df.split.str.startswith("b") & (df.pure > 0.91) & (df.n >= 4)]
    print(train.groupby("prior")[["pure", "mean_G11", "mean_L1", "mean_L20"]].median())


if __name__ == "__main__":
    main()
