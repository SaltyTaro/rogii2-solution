"""Estimate whether visible ink continues beyond the end of a traced stroke.

Look down the outgoing depth direction. For each candidate ray, estimate
the loss of precision and the gain of reference coverage as its length
increases. Reference coverage from the current stroke is counted first.
"""

import numpy as np
from numba import njit
from PIL import Image

import archive
import hinge as h
import history
import strips as st
import wells as w

ANGLES = np.arange(-90, 91, 15)
DIRECTION = np.round(
    np.column_stack((np.sin(np.deg2rad(ANGLES)), np.cos(np.deg2rad(ANGLES)))), 12
)
LENGTH = np.array([3, 6, 9, 12, 16], np.int32)
MOVES = np.vstack(
    (np.zeros((1, 2)), (DIRECTION[:, None, :] * LENGTH[None, :, None]).reshape(-1, 2))
)
MIRROR = [0] + list(np.arange(1, len(MOVES)).reshape(len(ANGLES), -1)[::-1].ravel())
ORIGIN = 6


@njit(cache=True)
def select(p, lim, arc):
    buf = np.empty((2 * (len(lim) - 1), 6), np.int32)
    n = 0
    for k in range(len(lim) - 1):
        a, b = lim[k], lim[k + 1] - 1
        if b <= a or arc[b] - arc[a] < 64.0:
            continue
        for s in (-1, 1):
            i = a if s < 0 else b
            x, y = p[i]
            if not (17 <= y % 1600 < 1583):
                continue
            if s * (y - p[i - s, 1]) < 0:
                continue
            if s * (y - p[b if s < 0 else a, 1]) < 0:
                continue
            buf[n, 0] = a
            buf[n, 1] = i
            buf[n, 2] = b
            buf[n, 3] = s
            buf[n, 4] = k
            buf[n, 5] = int(y // 1600)
            n += 1
    return buf[:n].copy()


def anchors(p, lim):
    delta = np.hypot(*np.diff(p, axis=0).T)
    delta[lim[1:-1] - 1] = 0.0
    arc = np.r_[0.0, np.cumsum(delta)]
    return select(p, lim, arc), arc


@njit(cache=True)
def fields(p, arc, slots, table, pix, prob, cnt, owner, mode, scale):
    image = np.zeros((len(table), h.H, h.W, h.C), np.uint8)
    meta = np.zeros((len(table), 16), np.float32)
    for row in range(len(table)):
        a, i, b, s, k, _ = table[row]
        x, y = p[i]
        ox, oy = round(x), round(y)
        f = meta[row]
        f[0] = (x - ox) / scale
        f[1] = (y - oy) * s / scale
        f[2] = mode
        f[3] = s
        f[4] = min(y % 1600, 1600 - y % 1600, 160.0) / 160.0
        f[5] = min(1.0, (arc[b] - arc[a]) / 640.0)
        f[6] = min(1.0, (p[b, 1] - p[a, 1]) / 160.0)
        f[7] = 1.0 if b - a == 1 else 0.0
        r = i
        for j, length in enumerate((2.0, 6.0, 14.0, 32.0)):
            while abs(arc[i] - arc[r - s]) < length:
                r -= s
            t = (length - abs(arc[i] - arc[r])) / max(1.0e-6, abs(arc[r] - arc[r - s]))
            u, v = p[r] + t * (p[r - s] - p[r])
            f[8 + 2 * j] = (x - u) / length
            f[9 + 2 * j] = s * (y - v) / length
        for iy in range(h.H):
            yy = min(max(0, oy + (iy - ORIGIN) * s * scale), prob.shape[0] - 1)
            for ix in range(h.W):
                xx = min(max(0, ox + (ix - h.W // 2) * scale), prob.shape[1] - 1)
                z = image[row, iy, ix]
                for m in range(3):
                    z[m] = pix[yy, xx, m]
                z[3] = prob[yy, xx]
                z[4] = min(255, 85 * int(cnt[yy, xx]))
                z[5] = 255 if owner[yy, xx] == slots[k] + 1 else 0
                z[6] = 255 if owner[yy, xx] and not z[5] else 0
                if scale == 2:
                    for py in range(max(0, yy - 1), min(yy + 2, prob.shape[0])):
                        for px in range(max(0, xx - 1), min(xx + 2, prob.shape[1])):
                            if prob[py, px] > z[3]:
                                z[3] = prob[py, px]
                                for m in range(3):
                                    z[m] = pix[py, px, m]
                            z[4] = max(z[4], min(255, 85 * int(cnt[py, px])))
                            if owner[py, px] == slots[k] + 1:
                                z[5] = 255
                            elif owner[py, px]:
                                z[6] = 255
        # Mark the actual incoming path and the location of its endpoint.
        r = i
        for j in range(45):
            length = 0.5 * j * scale
            while abs(arc[i] - arc[r - s]) < length:
                r -= s
            t = (length - abs(arc[i] - arc[r])) / max(1.0e-6, abs(arc[r] - arc[r - s]))
            u, v = p[r] + t * (p[r - s] - p[r])
            u = (u - ox) / scale + h.W // 2
            v = (v - oy) * s / scale + ORIGIN
            for iy in range(int(v), int(v) + 2):
                for ix in range(int(u), int(u) + 2):
                    if 0 <= iy < h.H and 0 <= ix < h.W:
                        z = image[row, iy, ix]
                        f0 = (
                            255
                            * max(0.0, 1.0 - abs(u - ix))
                            * max(0.0, 1.0 - abs(v - iy))
                        )
                        z[7] = max(z[7], int(f0))
                        if j == 0:
                            z[8] = max(z[8], int(f0))
    return image, meta


@njit(cache=True)
def value(p, table, group, gt, prior, order, ys, zone, scale):
    target = np.zeros((len(group), len(MOVES), 2), np.float32)
    valid = np.zeros(len(group), np.bool_)
    local = np.empty((len(gt), 3))
    covered = np.empty(len(gt))
    for j in range(len(group)):
        _, i, _, sign, _, _ = table[group[j]]
        x, y = p[i]
        if not any_rect(x, y, zone):
            continue
        valid[j] = True
        n = 0
        radius = LENGTH[-1] * scale + 5
        for k in range(
            np.searchsorted(gt[:, 1], y - radius), np.searchsorted(gt[:, 1], y + radius)
        ):
            gx, gy = gt[k]
            if abs(gx - x) > radius or sign * (gy - y) < -4.5:
                continue
            best = 20.0
            for m in range(np.searchsorted(ys, gy - 4.5), len(ys)):
                if ys[m] > gy + 4.5:
                    break
                a = order[m]
                d = (gx - prior[a, 0]) ** 2 + (gy - prior[a, 1]) ** 2
                best = min(best, d)
                if best < 12:
                    break
            local[n, 0] = gx - x
            local[n, 1] = (gy - y) * sign
            local[n, 2] = h.credit(best)
            n += 1
        for angle in range(len(DIRECTION)):
            u, v = DIRECTION[angle]
            for m in range(n):
                covered[m] = local[m, 2]
            cost = 0.0
            credit = 0.0
            level = 0
            for k in range(1, LENGTH[-1] * scale + 1):
                best = 20.0
                for m in range(n):
                    dx = k * u - local[m, 0]
                    if abs(dx) > 4.5:
                        continue
                    dy = k * v - local[m, 1]
                    d = dx * dx + dy * dy
                    if d > 19.5:
                        continue
                    best = min(best, d)
                    hit = h.credit(d)
                    if hit > covered[m]:
                        credit += hit - covered[m]
                        covered[m] = hit
                cost += 1.0 - h.credit(best)
                if k == LENGTH[level] * scale:
                    a = 1 + angle * len(LENGTH) + level
                    target[j, a, 0] = -cost
                    target[j, a, 1] = credit
                    level += 1
    return target, valid


@njit(cache=True)
def any_rect(x, y, zone):
    for r in zone:
        if r[0] + 7 <= x <= r[2] - 7 and r[1] + 5 <= y <= r[3] - 5:
            return True
    return False


def targets(key, curves, p, slots, table, scale):
    truth, zones = archive.load(h.JOB["a"].truth, key, True)
    gt = w.metric._Parts(truth)
    prior = w.metric._Parts(curves)
    zone = dict(st.mu.zone_windows(zones))
    pairs = h.JOB["pairs"][key]
    code = table[:, 5] * 1000 + slots[table[:, 4]]
    order = code.argsort(kind="stable")
    out = np.zeros((len(table), len(MOVES), 2), np.float32)
    valid = np.zeros(len(table), bool)
    for ids in np.split(order, np.flatnonzero(np.diff(code[order])) + 1):
        if not len(ids):
            continue
        win, sid = divmod(code[ids[0]], 1000)
        ya = win * w.W
        gid = pairs.get((ya, sid), -1)
        if gid < 0:
            continue
        obj = prior.curves[sid]
        ref = w.metric._clip_window(gt.curves[gid], zone[ya])
        ref = ref[ref[:, 1].argsort(kind="stable")]
        out[ids], valid[ids] = value(
            p, table, ids, ref, obj.pts, obj.order, obj.ys, zone[ya], scale
        )
    return out, valid


def make(key, scale=1):
    a = h.JOB["a"]
    path = a.dest / (key + ".npz")
    if path.is_file():
        with np.load(path) as z:
            return len(z["table"])
    curves = archive.load(a.source, key)
    p, n, s = w.metric._flat(curves)
    table, arc = anchors(p, np.r_[0, n.cumsum()])
    prob, cnt = [
        st.PixelMap(key, st.JOB["files"][k], (0, 0)).m for k in ("probs", "cnt")
    ]
    with Image.open(st.JOB["paths"][key]) as im:
        pix = np.asarray(im.convert("RGB"))
    owner = history.ownership(p, np.r_[0, n.cumsum()], s, *prob.shape)
    mode = {"1": 0, "P": 0.33, "L": 0.33, "RGB": 0.67, "RGBA": 1.0}[
        st.JOB["modes"][key]
    ]
    image, meta = fields(p, arc, s, table, pix, prob, cnt, owner, mode, scale)
    del pix, prob, cnt, owner
    data = {}
    if key in h.JOB["train"]:
        t, ok = targets(key, curves, p, s, table, scale)
        data = dict(target=t, valid=ok)
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, table=table, x=image, meta=meta, **data)
    path.with_suffix(".tmp").replace(path)
    return len(table)


if __name__ == "__main__":
    h.main(make, __doc__)
