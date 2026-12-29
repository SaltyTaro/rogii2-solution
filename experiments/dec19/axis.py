"""Estimate changes of coverage for both coordinates of the original vertices."""

import numpy as np
from numba import njit
from PIL import Image

import archive
import contours
import history
import strips as st
import tent as t
import tips
import wells as w

SEQ = contours.SEQ
WIDTH = history.WIDTH
LABELS = 8 * t.N + 2


@njit(cache=True)
def closest(p, lim, q, old):
    # Match a vertex to its nearest point on the previous trace, staying in
    # the same pen and part and using depth to prune unrelated segments.
    out = p.copy()
    for part in range(len(lim) - 1):
        a, b = old[part], old[part + 1]
        for j in range(lim[part], lim[part + 1]):
            x, y = p[j]
            while a + 1 < b - 1 and q[a + 1, 1] < y - 7:
                a += 1
            best = 7.0**2
            for k in range(a, b - 1):
                u, v = q[k]
                if v > y + 7:
                    break
                dx, dy = q[k + 1, 0] - u, q[k + 1, 1] - v
                f = min(
                    1.0,
                    max(
                        0.0,
                        ((x - u) * dx + (y - v) * dy) / max(1.0e-9, dx * dx + dy * dy),
                    ),
                )
                xx, yy = u + dx * f, v + dy * f
                d = (xx - x) ** 2 + (yy - y) ** 2
                if d < best:
                    best = d
                    out[j, 0] = xx
                    out[j, 1] = yy
    return out


def locations(p, lim, ix):
    part = np.searchsorted(lim[1:], ix, side="right")
    arc = np.r_[0.0, np.hypot(*np.diff(p, axis=0).T).cumsum()]
    return part, arc[ix] - arc[lim[part]]


def supervise(key, curves, p, lim, s, ix):
    part, pos = locations(p, lim, ix)
    q = p[ix]
    normal = np.zeros_like(q)
    rows = []
    for axis in (0, 1):
        normal[:, axis] = 1
        labels = t.targets(key, curves, q, part, s, pos, normal)
        normal[:, axis] = 0
        if (labels[:, t.SEARCH : -2 : t.N] > 0).any():
            raise ValueError("Zero shift changed the coverage")
        if axis == 0:
            kept = labels[:, -2:]
            rows.append(labels[:, :-2])
        else:
            if not np.array_equal(kept, labels[:, -2:]):
                raise ValueError("Target mismatch")
            rows.append(labels)
    return np.column_stack(rows)


def make(key):
    a = t.JOB["args"]
    dest = a.dest / key
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "index.npy").exists():
        return len(np.load(dest / "index.npy"))
    curves = archive.load(a.source, key)
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    ix = contours.selected(p, lim)
    if key in t.JOB["train"]:
        np.save(
            dest / "target.npy", contours.pad(supervise(key, curves, p, lim, s, ix))
        )
    old, m, ss = w.metric._flat(archive.load(a.prior, key))
    if not np.array_equal(ss, s):
        raise ValueError("Changed trace structure")
    previous = closest(p, lim, old, np.r_[0, m.cumsum()])
    pm, cc = [st.PixelMap(key, st.JOB["files"][k], (0, 0)).m for k in ("probs", "cnt")]
    with Image.open(st.JOB["paths"][key]) as im:
        pix = np.asarray(im.convert("RGB"))
    mode = {"1": 0, "P": 85, "L": 85, "RGB": 170, "RGBA": 255}[st.JOB["modes"][key]]
    base = contours.fields(p, lim, ix, pm, pix, mode)
    mask = history.ownership(p, lim, s, *pm.shape)
    x = history.extra(
        base, p, lim, s, ix, previous, tips.peaks(p, lim, 4.0, 6.0), mask, cc, pix
    )
    np.save(dest / "input.npy", contours.pad(x))
    np.save(dest / "index.npy", ix)
    return len(ix)


if __name__ == "__main__":
    t.main(make, __doc__)
