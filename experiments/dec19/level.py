"""Estimate the depth of the nearly horizontal line at a scale wrap.

The images are centred at both ends of the existing straight connector.
Images on the right are reflected so the stroke always enters from the
same direction. A translation in depth preserves the slope and length.
"""

import numpy as np
from numba import njit
from PIL import Image
import archive
import ends_audit
import hinge
import history
import multimap
import strips as st
import wells as w

RADIUS = 12
N = 2 * RADIUS + 1
H = 49
W = 24
C = 10


def selected(p, lim):
    part = np.flatnonzero(np.diff(lim) == 2)
    a = lim[part]
    lo = np.minimum(p[a, 1], p[a + 1, 1])
    hi = np.maximum(p[a, 1], p[a + 1, 1])
    dx = np.abs(p[a, 0] - p[a + 1, 0])
    use = (
        (dx >= 70)
        & (hi - lo <= 13)
        & (lo // 1600 == hi // 1600)
        & (lo % 1600 >= 14)
        & (hi % 1600 <= 1586)
    )
    return part[use].astype(np.int32)


@njit(cache=True)
def fields(p, lim, slot, part, rgb, pm, cc, owner, aux, x0, y0, kind):
    data = np.zeros((len(part), 2, H, W, C), np.uint8)
    for j in range(len(part)):
        k = part[j]
        a = lim[k]
        other = a + 1
        if p[a, 0] > p[other, 0]:
            a, other = other, a
        for side in range(2):
            i = a if side == 0 else other
            b = other if side == 0 else a
            sign = 1 if side == 0 else -1
            x, y = p[i]
            dx, dy = p[b] - p[i]
            for t in range(H):
                offset = t - H // 2
                yy = min(max(0, round(y + offset)), len(pm) - 1)
                total = 0.0
                for g in range(1, 25):
                    row = min(max(0, round(y + offset + dy * g / 25)), len(pm) - 1)
                    col = min(max(0, round(x + dx * g / 25)), pm.shape[1] - 1)
                    total += pm[row, col]
                for r in range(W):
                    xx = min(max(0, round(x) + sign * (r - W // 2)), pm.shape[1] - 1)
                    z = data[j, side, t, r]
                    for c in range(3):
                        z[c] = rgb[yy, xx, c]
                    z[3] = pm[yy, xx]
                    z[4] = min(255, 85 * int(cc[yy, xx]))
                    z[5] = 255 if owner[yy, xx] == slot[k] + 1 else 0
                    z[6] = (
                        255
                        if owner[yy, xx] != 0 and owner[yy, xx] != slot[k] + 1
                        else 0
                    )
                    z[7] = int(total / 24.0)
                    z[8] = pm[yy, xx]
                    if 0 <= xx - x0 < aux.shape[1] and 0 <= yy - y0 < aux.shape[0]:
                        z[8] = aux[yy - y0, xx - x0]
                    z[9] = kind
    return data


@njit(cache=True)
def counts(pred, part, gt, which):
    # A reference sample is credited to the line only if no other part
    # covers it. Use the range of depth shifts whose distance is <= 4.
    n = len(gt)
    first = np.full(n, -1, np.int64)
    out = np.zeros((len(which), N, 2), np.float32)
    valid = np.zeros(len(which), np.bool_)
    lo = 0
    for i in range(len(pred)):
        x, y = pred[i]
        while lo < n and gt[lo, 1] < y - 4.00001:
            lo += 1
        for j in range(lo, n):
            if gt[j, 1] > y + 4.00001:
                break
            if (gt[j, 0] - x) ** 2 + (gt[j, 1] - y) ** 2 <= 16.00000001:
                if first[j] == -1:
                    first[j] = part[i]
                elif first[j] != part[i]:
                    first[j] = -2
    byx = np.argsort(gt[:, 0])
    ordered = gt[byx, 0]
    mask = np.zeros(n, np.int64)
    for k in range(len(which)):
        ix = np.flatnonzero(part == which[k])
        if len(ix) < 55:
            continue
        valid[k] = True
        mask.fill(0)
        for i in ix:
            x, y = pred[i]
            bits = 0
            start = np.searchsorted(ordered, x - 4.00001)
            for t in range(start, n):
                dx = ordered[t] - x
                if dx > 4.00001:
                    break
                j = byx[t]
                if abs(gt[j, 1] - y) > 4.00001 + RADIUS or abs(dx) > 4.00000001:
                    continue
                r = np.sqrt(max(0.0, 16.00000001 - dx * dx))
                dy = gt[j, 1] - y
                a = max(0, int(np.ceil(dy - r)) + RADIUS)
                b = min(N - 1, int(np.floor(dy + r)) + RADIUS)
                if a > b:
                    continue
                change = (1 << (b + 1)) - (1 << a)
                bits |= change
                if first[j] == -1 or first[j] == which[k]:
                    mask[j] |= change
            for v in range(N):
                out[k, v, 0] += float((bits >> v) & 1)
        for j in range(n):
            if mask[j] > 0:
                for v in range(N):
                    out[k, v, 1] += float((mask[j] >> v) & 1)
        out[k] /= len(ix)
    return out, valid


def targets(key, c, p, lim, slots, part):
    args = hinge.JOB["a"]
    gt, zones = archive.load(args.truth, key, True)
    gp = w.metric._Parts(gt)
    pp = w.metric._Parts(c)
    z = dict(st.mu.zone_windows(zones))
    labels = np.zeros((len(part), N, 2), np.float32)
    valid = np.zeros(len(part), bool)
    first = np.searchsorted(slots, np.arange(len(c)))
    code = (p[lim[part], 1] // 1600).astype(np.int64) * 1000 + slots[part]
    order = np.argsort(code)
    for ix in np.split(order, np.flatnonzero(np.diff(code[order])) + 1):
        if not len(ix):
            continue
        win, s = divmod(code[ix[0]], 1000)
        ya = win * w.W
        gi = hinge.JOB["pairs"][key].get((ya, s), -1)
        if gi < 0:
            continue
        q, k = ends_audit.clipped(pp.curves[s], z[ya])
        g = w.metric._clip_window(gp.curves[gi], z[ya])
        g = g[np.argsort(g[:, 1], kind="stable")]
        labels[ix], valid[ix] = counts(q, k, g, part[ix] - first[s])
    return labels, valid


def make(key):
    a = hinge.JOB["a"]
    file = a.dest / (key + ".npz")
    if file.exists():
        with np.load(file) as z:
            return len(z["table"])
    c = archive.load(a.source, key)
    p, n, s = w.metric._flat(c)
    lim = np.r_[0, n.cumsum()]
    ix = selected(p, lim)
    if len(ix):
        pm, cc = [
            st.PixelMap(key, st.JOB["files"][k], (0, 0)).m for k in ("probs", "cnt")
        ]
        with Image.open(st.JOB["paths"][key]) as im:
            pix = np.asarray(im.convert("RGB"))
        owner = history.ownership(p, lim, s, *pm.shape)
        kind = {"1": 0, "P": 85, "L": 85, "RGB": 170, "RGBA": 255}[st.JOB["modes"][key]]
        paths, crops = multimap.inputs(bool(a.truth or a.validation))
        aux = st.PixelMap(key, paths[3][0], (0, 0)).m
        dx = dy = 0
        if crops is not None:
            r = crops.loc[key]
            dx, dy = int(r.x0), int(r.y0)
        x = fields(p, lim, s, ix, pix, pm, cc, owner, aux, dx, dy, kind)
        del pix, pm, cc, owner, aux
    else:
        x = np.empty((0, 2, H, W, C), np.uint8)
    y = {}
    if key in hinge.JOB["train"]:
        t, ok = targets(key, c, p, lim, s, ix)
        y = dict(target=t, valid=ok)
    with file.with_suffix(".tmp").open("wb") as f:
        np.savez(f, table=ix, x=x, **y)
    file.with_suffix(".tmp").replace(file)
    return len(ix)


if __name__ == "__main__":
    hinge.main(make, __doc__)
