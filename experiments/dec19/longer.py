"""Revisit predominantly horizontal ends with a 120-pixel field of view.

Use the last predicted position as evidence. Only the affected arm of
the stroke changes, and a contraction must leave a substantial trace.
"""

import numpy as np
from numba import njit
from PIL import Image
import archive
import hinge as h
import history
import multimap
import strips as st
import wells as w


@njit(cache=True)
def endpoints(p, lim, arc):
    buf = np.empty((2 * (len(lim) - 1), 6), np.int32)
    n = 0
    for part in range(len(lim) - 1):
        left, right = lim[part], lim[part + 1] - 1
        length = arc[right] - arc[left]
        if right - left < 2 or length < 61:
            continue
        for step in (1, -1):
            i = left if step == 1 else right
            x, y = p[i]
            win = int(y // 1600)
            k = i
            while left <= k + step <= right:
                j = k + step
                if (
                    abs(arc[j] - arc[i]) > min(67.0, length * 0.499)
                    or abs(p[j, 1] - y) > 15
                ):
                    break
                if step * (p[j, 1] - p[k, 1]) < 0 or int(p[j, 1] // 1600) != win:
                    break
                k = j
                if abs(arc[k] - arc[i]) >= 48:
                    break
            width = abs(p[k, 0] - x)
            if width < 16 or width < 0.75 * abs(arc[k] - arc[i]):
                continue
            buf[n, 0] = min(i, k)
            buf[n, 1] = i
            buf[n, 2] = max(i, k)
            buf[n, 3] = 1 if x >= p[k, 0] else -1
            buf[n, 4] = part
            buf[n, 5] = win
            n += 1
    return buf[:n].copy()


def anchors(p, lim):
    d = np.hypot(*np.diff(p, axis=0).T)
    d[lim[1:-1] - 1] = 0.0
    arc = np.r_[0.0, np.cumsum(d)]
    return endpoints(p, lim, arc), arc


@njit(cache=True)
def features(
    p, lim, arc, earlier, table, slots, pix, prob, cnt, owner, kind, aux, x0, y0
):
    data = np.zeros((len(table), h.H, h.W, h.C), np.uint8)
    meta = np.zeros((len(table), 16), np.float32)
    for j in range(len(table)):
        a, i, b, s, k, _ = table[j]
        x, y = p[i]
        ox, oy = round(x), round(y)
        f = meta[j]
        f[0] = (x - ox) * s
        f[1] = y - oy
        f[2] = kind
        f[3] = s
        f[4] = min(1.0, min(y % 1600, 1600 - y % 1600) / 100.0)
        f[5] = min(1.0, (arc[lim[k + 1] - 1] - arc[lim[k]]) / 450.0)
        f[6] = s * (x - earlier[i, 0]) / 20.0
        f[7] = min(1.0, (p[lim[k + 1] - 1, 1] - p[lim[k], 1]) / 80.0)
        for m, r in enumerate(
            (np.int64(a), np.int64(b), max(np.int64(a), i - 1), min(np.int64(b), i + 1))
        ):
            f[8 + 2 * m] = s * (x - p[r, 0]) / 55.0
            f[9 + 2 * m] = abs(y - p[r, 1]) / 13.0
        for t in range(h.H):
            yy = min(max(oy + t - h.H // 2, 0), len(prob) - 1)
            for r in range(h.W):
                z = data[j, t, r]
                z[0] = z[1] = z[2] = 255
                for u in (-1, 0, 1):
                    xx = min(
                        max(ox + s * ((r - h.W // 2) * 3 + u), 0), prob.shape[1] - 1
                    )
                    for c in range(3):
                        z[c] = min(z[c], pix[yy, xx, c])
                    z[3] = max(z[3], prob[yy, xx])
                    z[4] = max(z[4], min(255, 86 * int(cnt[yy, xx])))
                    if owner[yy, xx] == slots[k] + 1:
                        z[5] = 255
                    elif owner[yy, xx] != 0:
                        z[6] = 255
                    if 0 <= xx - x0 < aux.shape[1] and 0 <= yy - y0 < aux.shape[0]:
                        z[8] = max(z[8], aux[yy - y0, xx - x0])
                    else:
                        z[8] = max(z[8], prob[yy, xx])
        for m in range(a, b):
            ds = arc[m + 1] - arc[m]
            size = max(1, int(np.ceil(ds)))
            for sample in range(size + 1):
                alpha = sample / size
                xx = (p[m, 0] + alpha * (p[m + 1, 0] - p[m, 0]) - ox) * s / 3 + h.W // 2
                yy = p[m, 1] + alpha * (p[m + 1, 1] - p[m, 1])
                wx, _ = h.weights(p, arc, a, i, b, s, arc[m] + ds * alpha, yy)
                yy += h.H // 2 - oy
                for t in range(int(yy), int(yy) + 2):
                    for r in range(int(xx), int(xx) + 2):
                        q = 255 * (1 - abs(yy - t)) * (1 - abs(xx - r)) * abs(wx)
                        if q > 0 and 0 <= r < h.W and 0 <= t < h.H:
                            data[j, t, r, 7] = max(data[j, t, r, 7], int(min(255.0, q)))
    return data, meta


def make(key):
    a = h.JOB["a"]
    path = a.dest / (key + ".npz")
    if path.exists():
        with np.load(path) as z:
            return len(z["table"])
    curves = archive.load(a.source, key)
    p, n, s = w.metric._flat(curves)
    earlier, en, es = w.metric._flat(archive.load(a.prior, key))
    if (
        not np.array_equal(en, n)
        or not np.array_equal(es, s)
        or not np.array_equal(earlier[:, 1], p[:, 1])
    ):
        raise ValueError(
            "The previous endpoint step must preserve depth and point count"
        )
    lim = np.r_[0, n.cumsum()]
    table, arc = anchors(p, lim)
    pm, cnt = [st.PixelMap(key, st.JOB["files"][k], (0, 0)).m for k in ("probs", "cnt")]
    with Image.open(st.JOB["paths"][key]) as im:
        pix = np.asarray(im.convert("RGB"))
    owner = history.ownership(p, lim, s, *pm.shape)
    mode = {"1": 0, "P": 0.33, "L": 0.33, "RGB": 0.67, "RGBA": 1.0}[
        st.JOB["modes"][key]
    ]
    files, crops = multimap.inputs(bool(a.truth or a.validation))
    x0 = y0 = 0
    if crops is not None:
        r = crops.loc[key]
        x0, y0 = int(r.x0), int(r.y0)
    aux = st.PixelMap(key, files[3][0], (0, 0)).m
    x, m = features(
        p, lim, arc, earlier, table, s, pix, pm, cnt, owner, mode, aux, x0, y0
    )
    del pix, pm, cnt, owner, aux
    y = {}
    if key in h.JOB["train"]:
        t, ok = h.targets(key, curves, p, lim, s, arc, table, h.LONG_MOVES)
        y = dict(target=t, valid=ok)
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, x=x, meta=m, table=table, **y)
    path.with_suffix(".tmp").replace(path)
    return len(table)


if __name__ == "__main__":
    h.main(make, __doc__)
