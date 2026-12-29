"""Learn terminal depth adjustments with both arms of a return stroke visible."""

import numpy as np
from numba import njit
from PIL import Image
import archive
import hinge as h
import history
import strips as st
import wells as w


MOVES = np.ascontiguousarray(h.END_MOVES[:, ::-1] * 0.60)


@njit(cache=True)
def select(p, lim, arc):
    table = np.empty((2 * (len(lim) - 1), 6), np.int32)
    n = 0
    for k in range(len(lim) - 1):
        first, last = lim[k], lim[k + 1] - 1
        if last - first < 2 or arc[last] - arc[first] < 89:
            continue
        for direction in (1, -1):
            i = first if direction == 1 else last
            y = p[i, 1]
            if not 13 <= y % 1600 <= 1587:
                continue
            win = int(y // 1600.0)
            j = i
            while first <= j + direction <= last:
                b = j + direction
                if (p[b, 1] - p[j, 1]) * direction < 0.0 or int(
                    p[b, 1] // 1600.0
                ) != win:
                    break
                if abs(arc[b] - arc[i]) > 43:
                    break
                j = b
                if abs(arc[j] - arc[i]) >= 29:
                    break
            if abs(arc[j] - arc[i]) < 12.0:
                continue
            table[n, 0] = min(i, j)
            table[n, 1] = i
            table[n, 2] = max(i, j)
            table[n, 3] = -direction
            table[n, 4] = k
            table[n, 5] = win
            n += 1
    return table[:n].copy()


def anchors(p, lim):
    delta = np.hypot(*np.diff(p, axis=0).T)
    delta[lim[1:-1] - 1] = 0.0
    arc = np.r_[0.0, np.cumsum(delta)]
    return select(p, lim, arc), arc


def make(key):
    a = h.JOB["a"]
    path = a.dest / (key + ".npz")
    if path.exists():
        with np.load(path) as z:
            return len(z["table"])
    curves = archive.load(a.source, key)
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    table, arc = anchors(p, lim)
    pm, cc = [
        st.PixelMap(key, st.JOB["files"][field], (0, 0)).m for field in ("probs", "cnt")
    ]
    with Image.open(st.JOB["paths"][key]) as scan:
        pix = np.asarray(scan.convert("RGB"))
    owner = history.ownership(p, lim, s, *pm.shape)
    mode = {"1": 0, "P": 0.33, "L": 0.33, "RGB": 0.67, "RGBA": 1.0}[
        st.JOB["modes"][key]
    ]
    # Feed the profile along depth into the horizontal axis of the CNN.
    x, m = h.fields(
        p[:, ::-1].copy(),
        arc,
        table,
        s,
        pix.transpose(1, 0, 2),
        pm.T,
        cc.T,
        owner.T,
        mode,
    )
    del pix, pm, cc, owner
    first, mid, last = table[:, :3].T
    m[:, 4] = np.minimum(
        1.0, np.minimum(p[mid, 1] % 1600, 1600 - p[mid, 1] % 1600) / 120.0
    )
    m[:, 6] = np.minimum(1.0, (arc[last] - arc[first]) / 40.0)
    m[:, 7] = np.minimum(1.0, (p[last, 1] - p[first, 1]) / 12.0)
    # Reflection is now across the width of the scan. Both copies of an
    # anchor describe its absolute distance from the endpoint.
    for k in (8, 12):
        m[:, k : k + 2] = np.maximum(m[:, k : k + 2], m[:, k + 2 : k + 4])
        m[:, k + 2 : k + 4] = m[:, k : k + 2]
    y = {}
    if key in h.JOB["train"]:
        t, ok = h.targets(key, curves, p, lim, s, arc, table, MOVES, depth=True)
        y = dict(target=t, valid=ok)
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, x=x, meta=m, table=table, **y)
    path.with_suffix(".tmp").replace(path)
    return len(table)


if __name__ == "__main__":
    h.main(make, __doc__)
