"""Measure how depth and separation of returning strokes affect two-way coverage.

A sharp bend can be shorter than the printed line, displaced along depth or
spread over too few rows. Apply a smooth transformation to the neighbouring
arms and train on each possibility. The image includes the unaligned older
tracers across a field twice as wide as the native crop.
"""

import numpy as np
from numba import njit
from PIL import Image

import archive
import flanks as fl
import hinge
import history
import strips as st
import wells as w


RX = 27.0
RY = 8.5
PATCH = (16, 32, 14)
STEPS = (0.85, 1.8, 3.4, 5.8, 9.0, 14.0, 20.0)
DEPTH = (0.44, 0.91, 1.6, 2.8, 4.1)
OPEN = (0.5, 1.0, 1.55, 2.1)
MOVES = np.array(
    [(0.0, 0.0, 0.0)]
    + [(s * d, 0.0, 0.0) for d in STEPS for s in (-1.0, 1.0)]
    + [(0.0, s * d, 0.0) for d in DEPTH for s in (-1.0, 1.0)]
    + [(0.0, 0.0, s * d) for d in OPEN for s in (-1.0, 1.0)]
)


@njit(cache=True, inline="always")
def weights(x, y):
    f = max(0.0, 1.0 - abs(x) / RX)
    g = max(0.0, 1.0 - (y / RY) ** 2)
    h = f * g * g
    # Opposite directions on the entering and leaving arms. No jump at
    # the turning point and no displacement beyond the support.
    return h, h * min(1.0, max(-1.0, 0.43 * y))


@njit(cache=True)
def expand(raw, p, table, pix, pm, owner):
    h, width, channels = PATCH
    out = np.zeros((len(raw), h, width, channels), np.uint8)
    out[:, :, :, :9] = raw
    for j in range(len(table)):
        x, y = p[table[j, 1]]
        s = table[j, 3]
        for v in range(h):
            r = min(pm.shape[0] - 1, max(0, round(y) + v - fl.OY))
            for u in range(width):
                k = min(pm.shape[1] - 1, max(0, round(x) + 2 * (u - fl.OX) * s))
                cell = out[j, v, u]
                cell[9] = min(pix[r, k, 0], pix[r, k, 1], pix[r, k, 2])
                cell[10] = pm[r, k]
                cell[11] = 255 if owner[r, k] else 0
    return out


@njit(cache=True)
def previous(out, p, table, mask, channel, value):
    h, width, channels = PATCH
    for j in range(len(table)):
        x, y = p[table[j, 1]]
        s = table[j, 3]
        for v in range(h):
            r = round(y) + v - fl.OY
            if r < 0 or r >= mask.shape[0]:
                continue
            for u in range(width):
                k = round(x) + 2 * (u - fl.OX) * s
                if k > 0 and k + 1 < mask.shape[1] and (mask[r, k] or mask[r, k + s]):
                    out[j, v, u, channel] += value


@njit(cache=True)
def score(p, table, rows, q, slopes, g, zone):
    n = len(MOVES)
    out = np.zeros((len(rows), n, 2), np.float32)
    valid = np.zeros(len(rows), np.bool_)
    if not len(q) or not len(g):
        return out, valid
    left = np.searchsorted(g[:, 1], q[:, 1] - 8.51)
    right = np.searchsorted(g[:, 1], q[:, 1] + 8.51)
    ref = np.zeros(len(g))
    pre = np.zeros(len(q))
    for j in range(len(q)):
        x, y = q[j]
        for k in range(left[j], right[j]):
            dd = (x - g[k, 0]) ** 2 + (y - g[k, 1]) ** 2
            if dd < 19.6:
                h = fl.quality(dd)
                ref[k] = max(ref[k], h)
                pre[j] = max(pre[j], h)
    pr = pre.mean()
    rec = ref.mean()
    ratio = min(4.2, max(0.6, len(q) / len(g)))
    cp = (2.0 * rec / max(0.75, pr + rec)) ** 2 * ratio ** (-0.61)
    cr = (2.0 * pr / max(0.75, pr + rec)) ** 2 * ratio**0.39
    pr = max(0.78, pr)
    best = np.empty(n)
    gain = np.empty((len(g), n))
    for rank in range(len(rows)):
        _, i, _, s, _, _ = table[rows[rank]]
        x, y = p[i]
        if not any_inside(zone, x, y):
            continue
        lo = np.searchsorted(g[:, 1], y - RY - 9)
        hi = np.searchsorted(g[:, 1], y + RY + 9)
        if hi <= lo:
            continue
        gain[lo:hi, :] = 0.0
        count = 0
        for j in range(
            np.searchsorted(q[:, 1], y - RY - 14), np.searchsorted(q[:, 1], y + RY + 14)
        ):
            dx = (q[j, 0] - x) * s
            dy = q[j, 1] - y
            if abs(dx) > RX + 9.0:
                continue
            h, v = weights(dx, dy)
            if h < 0.001:
                for k in range(max(lo, left[j]), min(hi, right[j])):
                    dd = (q[j, 0] - g[k, 0]) ** 2 + (q[j, 1] - g[k, 1]) ** 2
                    if dd < 19.6:
                        val = fl.quality(dd)
                        for d in range(n):
                            gain[k, d] = max(gain[k, d], val)
                continue
            count += 1
            sx = slopes[j, 0] * s
            sy = slopes[j, 1]
            b, d1 = weights(dx + 0.5 * sx, dy + 0.5 * sy)
            a, d0 = weights(dx - 0.5 * sx, dy - 0.5 * sy)
            best[:] = 0.0
            for k in range(max(lo, left[j]), min(hi, right[j])):
                u = (g[k, 0] - q[j, 0]) * s
                t = g[k, 1] - q[j, 1]
                if abs(u) > 4.45 + 20.0 * h or abs(t) > 4.45 + 4.1 * h:
                    continue
                for d in range(n):
                    shift_x = u - MOVES[d, 0] * h
                    r = t - MOVES[d, 1] * h - MOVES[d, 2] * v
                    dd = shift_x * shift_x + r * r
                    if dd < 19.6:
                        f = fl.quality(dd)
                        best[d] = max(best[d], f)
                        gain[k, d] = max(gain[k, d], f)
            for d in range(1, n):
                u = MOVES[d, 0] * (b - a)
                t = MOVES[d, 1] * (b - a) + MOVES[d, 2] * (d1 - d0)
                scale = np.sqrt(max(0.04, 1.0 + u * (2 * sx + u) + t * (2 * sy + t)))
                out[rank, d, 0] += cp * ((best[d] - pr) * scale - (best[0] - pr))
        if count < 2:
            continue
        valid[rank] = True
        for k in range(lo, hi):
            for d in range(1, n):
                out[rank, d, 1] += cr * (gain[k, d] - gain[k, 0])
    return out, valid


@njit(cache=True, inline="always")
def any_inside(zone, x, y):
    for z in zone:
        if z[0] + 12.0 < x < z[2] - 12.0 and z[1] + 6.0 < y < z[3] - 6.0:
            return True
    return False


def labels(key, curves, p, slots, table):
    truth, zones = archive.load(hinge.JOB["a"].truth, key, True)
    gt = w.metric._Parts(truth)
    pred = w.metric._Parts(curves)
    zone = dict(st.mu.zone_windows(zones))
    pairs = hinge.JOB["pairs"][key]
    group = table[:, 5] * 1000 + slots[table[:, 4]]
    order = group.argsort(kind="stable")
    out = np.zeros((len(table), len(MOVES), 2), np.float32)
    valid = np.zeros(len(table), bool)
    for ix in np.split(order, np.flatnonzero(np.diff(group[order])) + 1):
        if not len(ix):
            continue
        win, sid = divmod(group[ix[0]], 1000)
        ya = win * w.W
        gid = pairs.get((ya, sid), -1)
        if gid < 0:
            continue
        ref = w.metric._clip_window(gt.curves[gid], zone[ya])
        q = w.metric._clip_window(pred.curves[sid], zone[ya])
        ref = ref[ref[:, 1].argsort(kind="stable")]
        sort = q[:, 1].argsort(kind="stable")
        out[ix], valid[ix] = score(
            p, table, ix, q[sort], fl.slope(q)[sort], ref, zone[ya]
        )
    return dict(target=out, valid=valid)


def make(key):
    a = hinge.JOB["a"]
    path = a.dest / (key + ".npz")
    if path.is_file():
        with np.load(path) as f:
            return len(f["table"])
    curves = archive.load(a.source, key)
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    table, arc, travel = fl.anchors(p, lim, s)
    prob, cnt = [
        st.PixelMap(key, st.JOB["files"][k], (0, 0)).m for k in ("probs", "cnt")
    ]
    with Image.open(st.JOB["paths"][key]) as im:
        pix = np.asarray(im.convert("RGB"))
    owner = history.ownership(p, lim, s, *prob.shape)
    mode = {"1": 0, "P": 0.33, "L": 0.33, "RGB": 0.67, "RGBA": 1.0}[
        st.JOB["modes"][key]
    ]
    raw, meta = fl.fields(p, lim, s, arc, table, travel, pix, prob, cnt, owner, mode)
    image = expand(raw, p, table, pix, prob, owner)
    shape = prob.shape
    del raw, pix, prob, cnt, owner
    for label, channel, strength in (
        ("main", 12, 255),
        ("v19l", 13, 85),
        ("v15", 13, 85),
        ("v17", 13, 85),
    ):
        c = archive.load(a.prior / label, key, allow_empty=True)
        if not c:
            continue
        x, sz, slots = w.metric._flat(c)
        mask = history.ownership(x, np.r_[0, sz.cumsum()], slots, *shape)
        previous(image, p, table, mask, channel, strength)
        del mask
    data = labels(key, curves, p, s, table) if key in hinge.JOB["train"] else {}
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, table=table, x=image, meta=meta, **data)
    path.with_suffix(".tmp").replace(path)
    return len(table)


if __name__ == "__main__":
    hinge.main(make, __doc__)
