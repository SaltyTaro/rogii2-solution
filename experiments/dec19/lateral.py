"""Control points for short pieces with substantial horizontal extent.

The previous passes required a depth span over eighty rows. Many shorter
pieces are quite long along the curve. Use all their vertices including the
ends, avoiding simple connectors and the boundary of the scoring window.
"""

from numba import njit
import numpy as np
from PIL import Image

import archive
import axis
import contours
import history
import strips as st
import tent
import tips
import wells as w


@njit(cache=True)
def selected(p, lim):
    use = np.zeros(len(p), np.bool_)
    for k in range(len(lim) - 1):
        a, b = lim[k], lim[k + 1]
        if b - a < 3 or p[b - 1, 1] - p[a, 1] > 80.0:
            continue
        dist = 0.0
        for j in range(a + 1, b):
            dist += np.hypot(p[j, 0] - p[j - 1, 0], p[j, 1] - p[j - 1, 1])
        if dist < 61.0:
            continue
        for j in range(a, b):
            y = p[j, 1] % 1600.0
            if 6.0 <= y <= 1594.0:
                use[j] = True
    return np.flatnonzero(use).astype(np.int32)


@njit(cache=True)
def guide(p, lim):
    fit = p.copy()
    for k in range(len(lim) - 1):
        a, b = lim[k], lim[k + 1]
        if b - a < 3 or p[b - 1, 1] - p[a, 1] > 80.0:
            continue
        for j in range(a + 1, b - 1):
            for r in (j - 1, j + 1):
                x, y = p[r, 0] - p[j, 0], p[r, 1] - p[j, 1]
                scale = min(1.0, 7.0 / max(1.0e-8, np.hypot(x, y)))
                fit[j, 0] += 0.5 * scale * x
                fit[j, 1] += 0.5 * scale * y
    return fit


def make(key):
    a = tent.JOB["args"]
    dest = a.dest / key
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "index.npy").is_file():
        return len(np.load(dest / "index.npy"))
    curves = archive.load(a.source, key)
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    ix = selected(p, lim)
    if key in tent.JOB["train"]:
        y = axis.supervise(key, curves, p, lim, s, ix)
        np.save(dest / "target.npy", contours.pad(y))
    if len(ix):
        pm, cnt = [
            st.PixelMap(key, st.JOB["files"][k], (0, 0)).m for k in ("probs", "cnt")
        ]
        with Image.open(st.JOB["paths"][key]) as scan:
            pix = np.asarray(scan.convert("RGB"))
        mode = {"1": 0, "P": 85, "L": 85, "RGB": 170, "RGBA": 255}[st.JOB["modes"][key]]
        base = contours.fields(p, lim, ix, pm, pix, mode)
        mask = history.ownership(p, lim, s, *pm.shape)
        x = history.extra(
            base,
            p,
            lim,
            s,
            ix,
            guide(p, lim),
            tips.peaks(p, lim, 3.0, 3.0),
            mask,
            cnt,
            pix,
        )
    else:
        x = np.empty((0, axis.WIDTH), np.uint8)
    np.save(dest / "input.npy", contours.pad(x))
    np.save(dest / "index.npy", ix)
    return len(ix)


if __name__ == "__main__":
    tent.main(make, __doc__)
