"""Estimate how closely earlier curve decoders support each local translation.

Use a sparse grid of subpixel samples for each of five earlier decoders.
The donors are anonymous sets of curves. No slot or panel identity has to
survive the intervening reassignment and filtering steps.
"""

import numpy as np
from numba import njit
import archive
import normal as nm
import tent
import wells as w

SOURCES = ("raw1", "raw2", "rawb", "raw4", "aux2")
WIDTH = nm.WIDTH + len(SOURCES) * nm.SPAN
SEQ, LABELS = nm.SEQ, nm.LABELS


@njit(cache=True)
def profiles(p, lim, q, orient):
    # Cells cover the furthest offset, with five extra pixels for the
    # distance transform. Every query examines at most nine cells.
    cell = 16
    dx = p[1:, 0] - p[:-1, 0]
    dy = p[1:, 1] - p[:-1, 1]
    dx[lim[1:-1] - 1] = 0
    dy[lim[1:-1] - 1] = 0
    lengths = np.maximum(1.0, np.ceil(np.sqrt(dx * dx + dy * dy) / 0.82)).astype(
        np.int64
    )
    n = lengths.sum() + 1
    nx = int(p[:, 0].max() // cell) + 2
    ny = int(p[:, 1].max() // cell) + 2
    head = np.full((ny, nx), -1, np.int32)
    link = np.empty(n, np.int32)
    xs = np.empty(n, np.float64)
    ys = np.empty(n, np.float64)
    used = 0
    for i in range(len(p)):
        x, y = p[i]
        m = lengths[i] if i + 1 < len(p) else 1
        for j in range(m):
            xx = x if j == 0 else x + dx[i] * j / m
            yy = y if j == 0 else y + dy[i] * j / m
            a, b = int(xx // cell), int(yy // cell)
            if not (0 <= a < nx and 0 <= b < ny):
                continue
            xs[used] = xx
            ys[used] = yy
            link[used] = head[b, a]
            head[b, a] = used
            used += 1
    out = np.empty((len(q), nm.SPAN), np.uint8)
    d = np.empty(nm.SPAN, np.float64)
    for i in range(len(q)):
        x, y = q[i]
        a, b = int(x // cell), int(y // cell)
        vx, vy = orient[i]
        d.fill(25.0)
        for r in range(max(0, b - 1), min(ny, b + 2)):
            for c in range(max(0, a - 1), min(nx, a + 2)):
                k = head[r, c]
                while k >= 0:
                    u, v = xs[k] - x, ys[k] - y
                    k = link[k]
                    s = u * vx + v * vy + nm.B
                    t = u * vy - v * vx
                    if abs(t) > 5 or s < -5 or s > nm.SPAN + 4:
                        continue
                    for e in range(max(0, int(s) - 5), min(nm.SPAN, int(s) + 6)):
                        value = t * t + (e - s) ** 2
                        d[e] = min(d[e], value)
        for j in range(nm.SPAN):
            out[i, j] = max(0, round(275.4 / (1.0 + 0.5 * d[j]) - 20.4))
    return out


def add(a, key, x, q, orient):
    test = "" if a.truth or a.validation else "test"
    out = np.empty((len(q), WIDTH), np.uint8)
    out[:, : nm.G] = x[:, : nm.G]
    data = out[:, nm.G :].reshape(len(q), nm.SPAN, nm.C + len(SOURCES))
    data[:, :, : nm.C] = x[:, nm.G :].reshape(len(q), nm.SPAN, nm.C)
    for j, name in enumerate(SOURCES):
        prior = archive.load(a.prior / (name + test), key, allow_empty=True)
        if not prior:
            # Two of the short scans have no predictions from the 14r
            # stack. A blank channel is the correct distance evidence.
            data[:, :, nm.C + j] = 0
            continue
        p, n, _ = w.metric._flat(prior)
        data[:, :, nm.C + j] = profiles(p, np.r_[0, n.cumsum()], q, orient)
    return out


def make(key):
    return tent.make(key, extra=add)


if __name__ == "__main__":
    tent.main(make, __doc__)
