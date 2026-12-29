"""A shared displacement field for nearby parts of the same pen.

For each control point on the stroke, translate the area around it along
its normal. Track changes in the local element of length as well as the
coverage of both curves in the assignment. Neighbouring arms can jointly
lose a reference sample when they move in the same direction.
"""

import numpy as np
from numba import njit
from PIL import Image

import archive
import strips as st
import contours
import flanks
import history
import normal as nm
import tent
import wells as w

STEP = 5.35
RADIUS = 6.8
LIMIT = 16.0
DELTA = 0.54
MAXIMUM = nm.SEARCH * DELTA
SEQ = nm.SEQ
WIDTH = nm.WIDTH + 3 * nm.SPAN
LABELS = nm.LABELS
CELL = 8.0


@njit(cache=True)
def lattice(p, lim):
    lengths = np.zeros(len(p))
    size = 0
    for a, b in zip(lim[:-1], lim[1:]):
        for j in range(a + 1, b):
            lengths[j] = lengths[j - 1] + np.hypot(
                p[j, 0] - p[j - 1, 0], p[j, 1] - p[j - 1, 1]
            )
        size += 1 + int(lengths[b - 1] / STEP)
    left = np.empty(size, np.int32)
    fraction = np.empty(size)
    group = np.empty(size, np.int32)
    edges = np.zeros(len(lim), np.int64)
    n = 0
    for part in range(len(lim) - 1):
        a, b = lim[part : part + 2]
        end = lengths[b - 1]
        k = a
        if b >= a + 3 and end > 48.1:
            count = max(1, round(end / STEP))
            for i in range(count):
                z = (i + 0.5) * end / count
                while k + 1 < b and lengths[k + 1] <= z:
                    k += 1
                if k + 1 >= b:
                    break
                alpha = (z - lengths[k]) / (lengths[k + 1] - lengths[k])
                y = p[k, 1] + alpha * (p[k + 1, 1] - p[k, 1])
                if min(y % 1600.0, 1600.0 - y % 1600.0) < 3.0:
                    continue
                left[n], fraction[n], group[n] = k, alpha, part
                n += 1
        edges[part + 1] = n
    return left[:n], fraction[:n], group[:n], edges, lengths


@njit(cache=True, inline="always")
def ink(p):
    a, b, c = int(p[0]), int(p[1]), int(p[2])
    if min(a, b, c) > 125 and max(a, b, c) - min(a, b, c) < 77:
        return 512
    return (a // 32) * 64 + (b // 32) * 8 + (c // 32)


@njit(cache=True, inline="always")
def find(row, col, eindex, x0, x1):
    i = eindex[row - row % 2]
    end = eindex[row - row % 2 + 1]
    while i < end and x1[i] < col - 1:
        i += 1
    return i if i < end and x0[i] <= col + 1 else -1


@njit(cache=True)
def identity(f, q, orient, edges, pix, prob, eindex, x0, x1, emb):
    """Learn a pen colour and a typical instance embedding for this part."""
    n = len(q)
    result = np.empty((n, WIDTH), np.uint8)
    h, width = prob.shape
    for i in range(n):
        result[i, : nm.G] = f[i, : nm.G]
        for j in range(nm.SPAN):
            a = nm.G + j * (nm.C + 3)
            b = nm.G + j * nm.C
            for k in range(nm.C):
                result[i, a + k] = f[i, b + k]
    for u in range(len(edges) - 1):
        a, b = edges[u], edges[u + 1]
        if a >= b:
            continue
        center = np.zeros(513)
        outer = np.zeros(513)
        mean = np.zeros(8)
        mass = 0.0
        for j in range(a, b):
            vx, vy = orient[j]
            for t in range(-10, 11):
                x = max(0, min(width - 1, round(q[j, 0] + vx * t)))
                y = max(0, min(h - 1, round(q[j, 1] + vy * t)))
                k = ink(pix[y, x])
                if k != 512:
                    outer[k] += 1.0
                    if abs(t) <= 3:
                        center[k] += 1.0 - abs(t) / 4.0
                if abs(t) <= 1:
                    r = find(y, x, eindex, x0, x1)
                    if r >= 0:
                        wt = 0.3 + 0.7 * prob[y, x] / 255.0
                        for c in range(8):
                            mean[c] += wt * emb[r, c]
                        mass += wt
        mean /= max(1.0, mass)
        score = center / (outer + 3.0)
        score *= 255.0 / max(0.20, score.max())
        for j in range(a, b):
            vx, vy = orient[j]
            for t in range(-nm.B, nm.B + 1):
                x = max(0, min(width - 1, round(q[j, 0] + vx * t)))
                y = max(0, min(h - 1, round(q[j, 1] + vy * t)))
                col = nm.G + (t + nm.B) * (nm.C + 3) + nm.C
                result[j, col] = st.cap(score[ink(pix[y, x])])
                r = find(y, x, eindex, x0, x1)
                affinity = 0.0
                if r >= 0 and mass > 1.0:
                    d = 0.0
                    for c in range(8):
                        d += (mean[c] - emb[r, c]) ** 2
                    affinity = st.cap(255.0 - 80.0 * np.sqrt(d))
                result[j, col + 1] = affinity
                total = 0.0
                for i in (-4, -2, 0, 2, 4):
                    x1p = max(0, min(width - 1, round(q[j, 0] + vx * t - vy * i)))
                    y1p = max(0, min(h - 1, round(q[j, 1] + vy * t + vx * i)))
                    total += score[ink(pix[y1p, x1p])]
                result[j, col + 2] = st.cap(0.2 * total)
    return result


@njit(cache=True, inline="always")
def weight(x, y):
    t = 1.0 - (x * x + y * y) / (RADIUS * RADIUS)
    if t <= 0:
        return 0.0
    return t * t


@njit(cache=True)
def grid(p, x0, y0, nx, ny):
    head = np.full((ny, nx), -1, np.int32)
    link = np.empty(len(p), np.int32)
    for j in range(len(p)):
        i, k = int((p[j, 1] - y0) / CELL), int((p[j, 0] - x0) / CELL)
        link[j] = head[i, k]
        head[i, k] = j
    return head, link


@njit(cache=True)
def neighbour_table(q, g):
    """Cache possible pairs in the range of the maximum allowed shift."""
    x0 = min(q[:, 0].min(), g[:, 0].min()) - 1
    y0 = min(q[:, 1].min(), g[:, 1].min()) - 1
    nx = 1 + int((max(q[:, 0].max(), g[:, 0].max()) - x0) / CELL)
    ny = 1 + int((max(q[:, 1].max(), g[:, 1].max()) - y0) / CELL)
    h, links = grid(g, x0, y0, nx, ny)
    covered = np.zeros(len(g), np.int32)
    pairs = np.empty(max(100, len(q) * 22), np.int32)
    ptr = np.zeros(len(q) + 1, np.int64)
    used = matched = 0
    for j in range(len(q)):
        x, y = q[j]
        extent = 4.001 + MAXIMUM
        ok = False
        for r in range(
            max(0, int((y - y0 - extent) / CELL)),
            min(ny, int((y - y0 + extent) / CELL) + 1),
        ):
            for c in range(
                max(0, int((x - x0 - extent) / CELL)),
                min(nx, int((x - x0 + extent) / CELL) + 1),
            ):
                i = h[r, c]
                while i >= 0:
                    dx = g[i, 0] - x
                    dy = g[i, 1] - y
                    dd = dx * dx + dy * dy
                    if dd <= extent * extent:
                        if used >= len(pairs):
                            buf = np.empty(len(pairs) * 2, np.int32)
                            buf[:used] = pairs
                            pairs = buf
                        pairs[used] = i
                        used += 1
                        if dd <= 16.0 + 1e-8:
                            covered[i] += 1
                            ok = True
                    i = links[i]
        matched += ok
        ptr[j + 1] = used
    return ptr, pairs, covered, matched


@njit(cache=True)
def score(q, slopes, g, zone, query, orient):
    n = len(query)
    result = np.zeros((n, LABELS), np.uint8)
    if not len(g) or not len(q) or not n:
        return result
    ptr, pairs, covered, hit = neighbour_table(q, g)
    pr = hit / len(q)
    rec = np.sum(covered > 0) / len(g)
    # Derivatives of the harmonic mean with respect to precision and
    # recall. The normalisation gives similar weights across windows.
    ratio = min(4.5, max(0.6, len(q) / len(g)))
    cp = (2.0 * rec / max(0.7, pr + rec)) ** 2 * ratio ** (-0.68)
    cr = (2.0 * pr / max(0.7, pr + rec)) ** 2 * ratio**0.32
    x0 = q[:, 0].min() - 1.0
    y0 = q[:, 1].min() - 1.0
    nx = 1 + int((q[:, 0].max() - x0) / CELL)
    ny = 1 + int((q[:, 1].max() - y0) / CELL)
    head, link = grid(q, x0, y0, nx, ny)
    seen = np.zeros(len(g), np.int32)
    stamp = np.full(len(g), -1, np.int32)
    touched = np.empty(len(g), np.int32)
    bits = np.empty(len(g), np.int32)
    mid = 1 << nm.SEARCH
    full = (1 << nm.N) - 1
    precision = np.empty(nm.N)
    recall = np.empty(nm.N)
    for idx in range(n):
        x, y = query[idx]
        ok = False
        for z in zone:
            if z[0] + 3.0 < x < z[2] - 3.0 and z[1] + 2.0 < y < z[3] - 2.0:
                ok = True
                break
        if not ok:
            continue
        vx, vy = orient[idx]
        ix = int((x - x0) / CELL)
        iy = int((y - y0) / CELL)
        precision[:] = 0.0
        recall[:] = 0.0
        count = nq = 0
        for r in range(max(0, iy - 1), min(ny, iy + 2)):
            for c in range(max(0, ix - 1), min(nx, ix + 2)):
                j = head[r, c]
                while j >= 0:
                    dx = q[j, 0] - x
                    dy = q[j, 1] - y
                    wt = weight(dx, dy)
                    if wt < 0.015:
                        j = link[j]
                        continue
                    nq += 1
                    mask = 0
                    for k in range(ptr[j], ptr[j + 1]):
                        i = pairs[k]
                        u = g[i, 0] - q[j, 0]
                        v = g[i, 1] - q[j, 1]
                        if (u * u + v * v) > (4.00001 + wt * MAXIMUM) ** 2:
                            continue
                        pos = tent.support(
                            u * vx + v * vy, u * vy - v * vx, 4.0, wt * DELTA
                        )
                        if not pos:
                            continue
                        mask |= pos
                        if stamp[i] != idx:
                            seen[i] = 0
                            touched[count] = i
                            count += 1
                            bits[i] = 0
                            stamp[i] = idx
                        bits[i] |= pos
                        if pos & mid:
                            seen[i] += 1
                    sx = slopes[j, 0]
                    sy = slopes[j, 1]
                    grad = weight(dx + sx * 0.5, dy + sy * 0.5) - weight(
                        dx - sx * 0.5, dy - sy * 0.5
                    )
                    dot = sx * vx + sy * vy
                    unshifted = (1.0 if mask & mid else 0.0) - pr
                    for k in range(nm.N):
                        u = grad * (k - nm.SEARCH) * DELTA
                        density = np.sqrt(max(0.08, 1.0 + u * (2.0 * dot + u)))
                        cur = (1.0 if mask & (1 << k) else 0.0) - pr
                        precision[k] += cur * density - unshifted
                    j = link[j]
        if nq < 2:
            continue
        for j in range(count):
            i = touched[j]
            if seen[i] < covered[i] or bits[i] == full:
                continue
            for k in range(nm.N):
                recall[k] += (1.0 if bits[i] & (1 << k) else 0.0) - (
                    1.0 if covered[i] else 0.0
                )
        for k in range(nm.N):
            for task, val in enumerate((cp * precision[k], cr * recall[k])):
                result[idx, (task + (2 if val < 0.0 else 0)) * nm.N + k] = min(
                    255, round(abs(val) * 255.0 / LIMIT)
                )
        result[idx, -2] = 1
        result[idx, -1] = min(255, nq)
    return result


def targets(key, curves, q, part, slot, orient):
    truth, zones = archive.load(tent.JOB["args"].truth, key, True)
    gt = w.metric._Parts(truth)
    prior = w.metric._Parts(curves)
    zone = dict(st.mu.zone_windows(zones))
    pairs = tent.JOB["pairs"][key]
    groups = (q[:, 1] // 1600).astype(np.int64) * 1000 + slot[part]
    order = groups.argsort(kind="stable")
    out = np.zeros((len(q), LABELS), np.uint8)
    for ix in np.split(order, np.flatnonzero(np.diff(groups[order])) + 1):
        if not len(ix):
            continue
        win, sid = divmod(groups[ix[0]], 1000)
        ya = win * w.W
        gid = pairs.get((ya, sid), -1)
        if gid < 0:
            continue
        g = w.metric._clip_window(gt.curves[gid], zone[ya])
        p = w.metric._clip_window(prior.curves[sid], zone[ya])
        out[ix] = score(p, flanks.slope(p), g, zone[ya], q[ix], orient[ix])
    return out


def make(key):
    a = tent.JOB["args"]
    dest = a.dest / key
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "index.npy").exists():
        return len(np.load(dest / "index.npy"))
    curves = archive.load(a.source, key)
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    left, alpha, part, edges, ss = lattice(p, lim)
    q = p[left] + (p[left + 1] - p[left]) * alpha[:, None]
    orient = nm.axes(p, left)
    pm, cc = [st.PixelMap(key, st.JOB["files"][k], (0, 0)).m for k in ("probs", "cnt")]
    with Image.open(st.JOB["paths"][key]) as im:
        pix = np.asarray(im.convert("RGB"))
    owner = history.ownership(p, lim, s, *pm.shape)
    mode = {"1": 0, "P": 85, "L": 85, "RGB": 170, "RGBA": 255}[st.JOB["modes"][key]]
    raw = nm.rgb_profile(q, orient, edges, p, left, alpha, s, pix, pm, cc, owner, mode)
    del owner, cc
    y, x0, x1, emb, _ = st.ef.read_table(key)
    # The warmup runs in the parent. Each process must own its ZIP handles.
    for z in st.ef.JOB["open"].values():
        z.close()
    st.ef.JOB["open"].clear()
    index = np.searchsorted(y, np.arange(len(pm) + 1))
    x = identity(raw, q, orient, edges, pix, pm, index, x0, x1, emb)
    del raw, pix, pm, emb
    np.save(dest / "input.npy", contours.pad(x))
    del x
    if key in tent.JOB["train"]:
        target = targets(key, curves, q, part, s, orient)
        if (target[:, nm.SEARCH : -2 : nm.N] > 0).any():
            raise ValueError("Zero shift changed coverage")
        np.save(dest / "target.npy", contours.pad(target))
    np.save(dest / "index.npy", left)
    return len(left)


if __name__ == "__main__":
    tent.main(make, __doc__)
