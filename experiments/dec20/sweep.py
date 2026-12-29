"""Estimate the value of simplifying the outward end of a reversal.

For each excursion measure the two points where the trace crosses a
candidate cutoff. Replace the outer arc by the direct connection between
these points. Count both the samples lost along the predicted trajectory
and the loss of coverage along the matched reference.
"""

import numpy as np
from numba import njit
from PIL import Image

import archive
import strips as st
import hinge
import history
import wells as w

DIST = np.array([1.35, 2.4, 3.9, 6.0, 9.5, 14.0, 21.0, 31.5, 46.0])
MAXAGE = 9.0
SHIFT = np.array([-24, -16, -11, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 9])
DEPTH = np.arange(-6, 6)
WIDTH = 16
CHANNEL = 7


@njit(cache=True)
def events(p, lim, arc, minimum=3.4):
    spans = np.empty((len(p), 6), np.int32)
    reach = np.empty(len(p))
    used = 0
    for part in range(len(lim) - 1):
        first = lim[part]
        last = lim[part + 1] - 1
        if last - first < 3 or arc[last] - arc[first] < 87.0:
            continue
        for i in range(first + 1, last):
            x, y = p[i]
            step = x - p[i - 1, 0]
            if step == 0.0 or y % 1600.0 < 4.0 or y % 1600.0 > 1596.0:
                continue
            d = 1 if step > 0 else -1
            if (p[i + 1, 0] - x) * d > 0.0:
                continue
            prom = 1.0e4
            for direction in (-1, 1):
                t = i + direction
                best = 0.0
                while first <= t <= last:
                    dt = (p[t, 1] - y) * direction
                    dx = (x - p[t, 0]) * d
                    if dt < 0 or dt > MAXAGE or dx < 0 or (direction == -1 and dx == 0):
                        break
                    best = max(best, dx)
                    if best > DIST[-1] + 2 or abs(arc[t] - arc[i]) > 145.0:
                        break
                    t += direction
                prom = min(prom, best)
            if prom >= minimum:
                spans[used, 0] = first
                spans[used, 1] = i
                spans[used, 2] = last
                spans[used, 3] = d
                spans[used, 4] = part
                spans[used, 5] = int(y // 1600.0)
                reach[used] = prom
                used += 1
    return spans[:used].copy(), reach[:used].copy()


def anchors(p, lim, partial=False):
    delta = np.hypot(*np.diff(p, axis=0).T)
    delta[lim[1:-1] - 1] = 0.0
    arc = np.r_[0.0, np.cumsum(delta)]
    table, reach = events(p, lim, arc)
    if partial:
        keep = p[table[:, 2], 1] - p[table[:, 0], 1] <= 350.0
        table, reach = table[keep], reach[keep]
    return table, reach, arc


@njit(cache=True)
def cut(p, arc, row, r):
    low, i, high, d, _, win = row
    x, y = p[i]
    left = right = i
    u = v = y
    s = t = arc[i]
    for direction in (-1, 1):
        j = i
        while low <= j + direction <= high:
            k = j + direction
            if (p[k, 0] - x) * d <= -r:
                a = (x - d * r - p[j, 0]) / (p[k, 0] - p[j, 0])
                depth = p[j, 1] + a * (p[k, 1] - p[j, 1])
                dist = arc[j] + a * (arc[k] - arc[j])
                if direction < 0:
                    left = k
                    u = depth
                    s = dist
                else:
                    right = k
                    v = depth
                    t = dist
                break
            if (p[k, 1] - y) * direction > MAXAGE:
                break
            j = k
    return left, right, x - d * r, u, v, s, t


def clipped(sp, zone):
    begin = np.searchsorted(sp.ys, zone[:, 1].min())
    end = np.searchsorted(sp.ys, zone[:, 3].max(), side="right")
    ii = np.sort(sp.order[begin:end])
    pts = sp.pts[ii]
    part = sp.part[ii]
    inside = np.zeros(len(pts), bool)
    for x, y, r, b in zone:
        inside |= (
            (pts[:, 0] >= x) & (pts[:, 1] >= y) & (pts[:, 0] <= r) & (pts[:, 1] <= b)
        )
    adjacent = np.r_[False, (np.diff(ii) == 1) & (np.diff(part) == 0)]
    start = inside & ~(np.r_[False, inside[:-1]] & adjacent)
    seg = start.cumsum()
    size = np.bincount(seg[inside], minlength=seg[-1] + 1)
    ok = inside & (size[seg] >= 50)
    return pts[ok], ii[ok]


@njit(cache=True)
def covered(q, gt):
    # For the removal of one continuous interval of the predicted path,
    # only the first and last contributors to a reference point matter.
    n = len(q)
    hit = np.zeros(n + 1, np.int64)
    first = np.full(len(gt), n, np.int64)
    last = np.full(len(gt), -1, np.int64)
    lo = 0
    for i in np.argsort(q[:, 1]):
        x, y = q[i]
        while lo < len(gt) and gt[lo, 1] < y - 4.000001:
            lo += 1
        for j in range(lo, len(gt)):
            if gt[j, 1] > y + 4.000001:
                break
            if (x - gt[j, 0]) ** 2 + (y - gt[j, 1]) ** 2 <= 16.00000001:
                hit[i + 1] = 1
                first[j] = min(first[j], i)
                last[j] = max(last[j], i)
    return np.cumsum(hit), first, last


@njit(cache=True)
def cap_loss(q, indices, gt, p, arc, table, reach, local, rows):
    hit, first, last = covered(q, gt)
    n, m = len(q), len(gt)
    out = np.zeros((len(rows), len(DIST), 2), np.float32)
    valid = np.zeros((len(rows), len(DIST)), np.bool_)
    pp = hit[n] / n
    rr = (last >= 0).sum() / m
    scale = max(0.6, min(4.0, n / m))
    cp = (rr / max(0.5, 0.5 * (pp + rr))) ** 2 * scale ** (-0.65)
    cr = (pp / max(0.5, 0.5 * (pp + rr))) ** 2 * scale**0.35
    for h, idx in enumerate(rows):
        low, i, high, d, part, win = table[idx]
        pos = local[part] - arc[low]
        for j, r in enumerate(DIST):
            if r > reach[idx]:
                break
            a, b, x, u, v, s, t = cut(p, arc, table[idx], r)
            if (
                a == i
                or b == i
                or v < u
                or u - win * 1600 < 1.0
                or v - win * 1600 > 1599.0
            ):
                continue
            left_index = np.searchsorted(indices, s + pos)
            k = np.searchsorted(indices, t + pos)
            if (
                k <= left_index
                or k - left_index < (t - s) * 0.87
                or n - k + left_index < 50
            ):
                continue
            # Samples in the new connecting segment. Include the two
            # adjoining endpoints in the recall calculation.
            ng = miss = 0.0
            height = v - u
            bins = max(1, int(np.ceil(height)))
            contact = np.zeros(bins, np.bool_)
            lower = np.searchsorted(gt[:, 1], u - 4.001)
            upper = np.searchsorted(gt[:, 1], v + 4.001)
            for z in range(lower, upper):
                dx = x - gt[z, 0]
                dy = gt[z, 1] - u
                inside = False
                if abs(dx) <= 4.0:
                    side = dy - min(height, max(0.0, dy))
                    if dx * dx + side * side <= 16.0:
                        inside = True
                        for f in range(bins):
                            delta = dy - height * (f + 0.5) / bins
                            if dx * dx + delta * delta <= 16.0:
                                contact[f] = True
                if inside:
                    if last[z] < 0:
                        ng += 1.0
                elif last[z] >= 0 and first[z] >= left_index and last[z] < k:
                    miss += 1.0
            old = hit[k] - hit[left_index]
            length_loss = k - left_index - height
            new = height * contact.sum() / bins
            # Change in the proportion of matched samples at fixed
            # denominator, corrected for the new path length.
            change = (pp * length_loss - old + new) * n / (n - length_loss)
            valid[h, j] = True
            out[h, j, 0] = change * cp
            out[h, j, 1] = (ng - miss) * cr
    return out, valid


def targets(key, curves, p, arc, table, reach, slots):
    truth, zones = archive.load(hinge.JOB["a"].truth, key, True)
    gt = w.metric._Parts(truth)
    current = w.metric._Parts(curves)
    zone = dict(st.mu.zone_windows(zones))
    pairs = hinge.JOB["pairs"][key]
    group = table[:, 5] * 1000 + slots[table[:, 4]]
    order = group.argsort(kind="stable")
    local = np.zeros(len(slots), np.int64)
    k = 0
    for sp in current.curves:
        lengths = np.bincount(sp.part)
        local[k : k + len(lengths)] = lengths.cumsum() - lengths
        k += len(lengths)
    if k != len(slots):
        raise ValueError("Wrong number of parts")
    out = np.zeros((len(table), len(DIST), 2), np.float32)
    valid = np.zeros((len(table), len(DIST)), bool)
    for ix in np.split(order, np.flatnonzero(np.diff(group[order])) + 1):
        if len(ix) == 0:
            continue
        win, sid = divmod(group[ix[0]], 1000)
        ya = win * 1600
        gid = pairs.get((ya, sid), -1)
        if gid < 0:
            continue
        ref = w.metric._clip_window(gt.curves[gid], zone[ya])
        q, idx = clipped(current.curves[sid], zone[ya])
        ref = ref[ref[:, 1].argsort(kind="stable")]
        out[ix], valid[ix] = cap_loss(q, idx, ref, p, arc, table, reach, local, ix)
    return out, valid


@njit(cache=True)
def fields(p, arc, slots, table, reach, pix, pm, cnt, owner, mode):
    task = np.empty((len(table), len(DEPTH), WIDTH, CHANNEL), np.uint8)
    shape = np.zeros((len(table), 16 + 6 * len(DIST)), np.float32)
    for k in range(len(table)):
        first, i, last, side, part, win = table[k]
        x, y = p[i]
        u, v = round(x), round(y)
        f = shape[k]
        f[0] = (x - u) * side
        f[1] = y - v
        f[2] = mode
        f[3] = side
        f[4] = np.log1p(reach[k]) * 0.3
        f[5] = min(1.0, (arc[last] - arc[first]) / 1600)
        f[6] = min(1.0, (p[last, 1] - p[first, 1]) / 200)
        f[7] = min(1.0, min(y - 1600 * win, 1600 * (win + 1) - y) / 80)
        for step in (-1, 1):
            j = i
            for m, radius in enumerate((8.0, 25.0)):
                while (
                    first <= j + step <= last and abs(arc[j + step] - arc[i]) < radius
                ):
                    j += step
                col = 8 + 4 * m + (step + 1)
                f[col] = side * (x - p[j, 0]) / radius
                f[col + 1] = abs(p[j, 1] - y) / radius
        for j, r in enumerate(DIST):
            if reach[k] < r:
                break
            a, b, left, lo, hi, s, t = cut(p, arc, table[k], r)
            ix = 16 + 6 * j
            f[ix] = 1.0 if b > a else 0.0
            f[ix + 1] = (y - lo) / MAXAGE
            f[ix + 2] = (hi - y) / MAXAGE
            f[ix + 3] = np.log(max(1.0, (arc[i] - s) / r))
            f[ix + 4] = np.log(max(1.0, (t - arc[i]) / r))
            f[ix + 5] = np.log1p(b - a) / 4.0
        for h, dy in enumerate(DEPTH):
            yy = max(0, min(pm.shape[0] - 1, v + dy))
            for r, dx in enumerate(SHIFT):
                xx = max(0, min(pm.shape[1] - 1, u + dx * side))
                z = task[k, h, r]
                for c in range(3):
                    z[c] = pix[yy, xx, c]
                z[3] = pm[yy, xx]
                z[4] = min(255, 85 * int(cnt[yy, xx]))
                z[5] = 255 if owner[yy, xx] == slots[part] + 1 else 0
                z[6] = 255 if owner[yy, xx] and not z[5] else 0
    return task, shape


def make(key):
    a = hinge.JOB["a"]
    path = a.dest / (key + ".npz")
    if path.is_file():
        with np.load(path) as t:
            return len(t["table"])
    curves = archive.load(a.source, key)
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    table, reach, arc = anchors(p, lim, partial=not (a.truth or a.validation))
    prob, cnt = [
        st.PixelMap(key, st.JOB["files"][k], (0, 0)).m for k in ("probs", "cnt")
    ]
    with Image.open(st.JOB["paths"][key]) as im:
        pix = np.asarray(im.convert("RGB"))
        mode = {"1": 0, "P": 0.33, "L": 0.33, "RGB": 0.67, "RGBA": 1.0}[im.mode]
    owner = history.ownership(p, lim, s, *prob.shape)
    image, meta = fields(p, arc, s, table, reach, pix, prob, cnt, owner, mode)
    del pix, prob, cnt, owner
    data = {}
    if key in hinge.JOB["train"]:
        t, ok = targets(key, curves, p, arc, table, reach, s)
        data = dict(target=t.astype(np.float16), valid=ok)
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, table=table, x=image, meta=meta.astype(np.float16), **data)
    path.with_suffix(".tmp").replace(path)
    return len(table)


if __name__ == "__main__":
    hinge.main(make, __doc__)
