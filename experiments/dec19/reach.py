"""Horizontal dilation around printed extrema, including on shallow strokes.

Stretch or contract both arms by the same distance at the peak. The
fraction of the shift decreases with horizontal distance into each arm.
This leaves the depths and the order of the points on each arm intact.
"""

import numpy as np
from numba import njit
from PIL import Image
import archive
import hinge as h
import history
import multimap
import strips as st
import tips
import wells as w


@njit(cache=True)
def intervals(p, lim, arc, signs):
    out = np.empty((np.count_nonzero(signs), 6), np.int32)
    n = 0
    for k in range(len(lim) - 1):
        first = lim[k]
        last = lim[k + 1] - 1
        if last - first < 2 or arc[last] - arc[first] < 91:
            continue
        for i in range(first + 1, last):
            s = signs[i]
            if not s:
                continue
            x, y = p[i]
            win = int(y // 1600)
            a = i
            b = i
            for step in (-1, 1):
                j = i
                while first <= j + step <= last:
                    t = j + step
                    if int(p[t, 1] // 1600) != win or abs(arc[t] - arc[i]) > 34:
                        break
                    if s * (p[t, 0] - x) > 0.001 or (p[t, 1] - p[j, 1]) * step < 0:
                        break
                    j = t
                    if s * (x - p[t, 0]) >= 16 or abs(arc[t] - arc[i]) >= 25:
                        break
                if step < 0:
                    a = j
                else:
                    b = j
            if min((x - p[a, 0]) * s, (x - p[b, 0]) * s) < 5:
                continue
            out[n, 0] = a
            out[n, 1] = i
            out[n, 2] = b
            out[n, 3] = s
            out[n, 4] = k
            out[n, 5] = win
            n += 1
    return out[:n].copy()


def anchors(p, lim):
    d = np.hypot(*np.diff(p, axis=0).T)
    d[lim[1:-1] - 1] = 0
    arc = np.r_[0.0, np.cumsum(d)]
    sign = tips.peaks(p, lim, 5.0, 4.4)
    return intervals(p, lim, arc, sign), arc


@njit(cache=True)
def evidence(p, table, prob, ox, oy, x):
    for j in range(len(table)):
        _, i, _, s, _, _ = table[j]
        px, py = round(p[i, 0]) - ox, round(p[i, 1]) - oy
        for t in range(h.H):
            yy = py + t - h.H // 2
            for r in range(h.W):
                xx = px + s * (r - h.W // 2)
                if 0 <= xx < prob.shape[1] and 0 <= yy < prob.shape[0]:
                    x[j, t, r, 8] = prob[yy, xx]
                else:
                    x[j, t, r, 8] = x[j, t, r, 3]


def make(key):
    a = h.JOB["a"]
    path = a.dest / (key + ".npz")
    if path.is_file():
        with np.load(path) as z:
            return len(z["table"])
    curves = archive.load(a.source, key)
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    table, arc = anchors(p, lim)
    prob, cnt = [
        st.PixelMap(key, st.JOB["files"][k], (0, 0)).m for k in ("probs", "cnt")
    ]
    with Image.open(st.JOB["paths"][key]) as im:
        pix = np.asarray(im.convert("RGB"))
    owner = history.ownership(p, lim, s, *prob.shape)
    mode = {"1": 0, "P": 0.33, "L": 0.33, "RGB": 0.67, "RGBA": 1.0}[
        st.JOB["modes"][key]
    ]
    x, m = h.fields(p, arc, table, s, pix, prob, cnt, owner, mode, True)
    del pix, prob, cnt, owner
    # Warping leaves depth fixed, freeing the vertical-weight channel.
    files, crops = multimap.inputs(bool(a.truth or a.validation))
    ox = oy = 0
    if crops is not None:
        r = crops.loc[key]
        ox, oy = int(r.x0), int(r.y0)
    prior = st.PixelMap(key, files[3][0], (0, 0)).m
    evidence(p, table, prior, ox, oy, x)
    del prior
    y = {}
    if key in h.JOB["train"]:
        t, ok = h.targets(key, curves, p, lim, s, arc, table, h.END_MOVES, True)
        y = dict(target=t, valid=ok)
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, table=table, x=x, meta=m, **y)
    path.with_suffix(".tmp").replace(path)
    return len(table)


if __name__ == "__main__":
    h.main(make, __doc__)
