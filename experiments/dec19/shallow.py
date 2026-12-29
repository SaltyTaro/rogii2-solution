"""Sample within the long, shallow segments between the short-stroke vertices."""

import numpy as np
from numba import njit
import tent


@njit(cache=True)
def lattice(p, lim, step=tent.STEP):
    length = np.zeros(len(p))
    cap = 0
    for k in range(len(lim) - 1):
        a, b = lim[k], lim[k + 1]
        if b - a < 3 or p[b - 1, 1] - p[a, 1] > 80.0:
            continue
        for j in range(a + 1, b):
            length[j] = length[j - 1] + np.hypot(
                p[j, 0] - p[j - 1, 0], p[j, 1] - p[j - 1, 1]
            )
        cap += int(length[b - 1] // step) + 1
    prev = np.empty(cap, np.int32)
    alpha = np.empty(cap)
    part = np.empty(cap, np.int32)
    edge = np.zeros(len(lim), np.int64)
    n = 0
    for k in range(len(lim) - 1):
        a, b = lim[k], lim[k + 1]
        stop = length[b - 1]
        if stop >= 61.0:
            j = a
            d = step * 0.5
            while d < stop:
                while j + 1 < b and length[j + 1] <= d:
                    j += 1
                if j + 1 >= b:
                    break
                frac = (d - length[j]) / (length[j + 1] - length[j])
                y = p[j, 1] + frac * (p[j + 1, 1] - p[j, 1])
                if 6 <= y % 1600 <= 1594:
                    prev[n] = j
                    alpha[n] = frac
                    part[n] = k
                    n += 1
                d += step
        edge[k + 1] = n
    return prev[:n], alpha[:n], part[:n], edge, length


def make(key):
    return tent.make(key, grid=lattice)


if __name__ == "__main__":
    tent.main(make, __doc__)
