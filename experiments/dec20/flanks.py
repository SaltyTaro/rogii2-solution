"""Learn a lateral correction shared by neighbouring samples of the same pen.

A turn is an anchor for a displacement field in scan coordinates. All parts
of this pen inside the neighbourhood move in concert. The label accounts
for a change in the sample density as the stroke stretches or contracts.
"""

import numpy as np
from numba import njit
from PIL import Image

import archive
import hinge
import history
import strips as st
import tips
import wells as w

RX = 14.0
RY = 6.0
MOVES = np.array(
    [
        0.0,
        -0.65,
        0.65,
        -1.25,
        1.25,
        -2.1,
        2.1,
        -3.35,
        3.35,
        -5.1,
        5.1,
        -7.5,
        7.5,
        -10.0,
        10.0,
    ]
)
PATCH = (16, 32, 9)
OX, OY = 15, 8


def anchors(p, lim, slots):
    step = np.hypot(*np.diff(p, axis=0).T)
    step[lim[1:-1] - 1] = 0.0
    arc = np.r_[0.0, step.cumsum()]
    length = arc[lim[1:] - 1] - arc[lim[:-1]]
    signs = tips.peaks(p, lim, 5.0, 3.0)
    ix = np.flatnonzero(signs)
    k = np.searchsorted(lim[1:], ix, side="right")
    keep = length[k] > 48.1
    i, k = ix[keep], k[keep]
    table = np.column_stack(
        (lim[k], i, lim[k + 1] - 1, signs[i], k, p[i, 1] // 1600)
    ).astype(np.int32)
    code = (p[:, 1] // 1600).astype(np.int64) * 1000 + np.repeat(slots, np.diff(lim))
    travel = np.bincount(code[:-1], weights=step, minlength=1 + int(code.max()))
    return table, arc, travel[code[i]]


@njit(cache=True, inline="always")
def weight(dx, dy):
    return max(0.0, 1.0 - abs(dx) / RX) * max(0.0, 1.0 - abs(dy) / RY)


@njit(cache=True)
def fields(p, lim, slots, arc, table, travel, pix, pm, cnt, owners, mode):
    h, wid, channels = PATCH
    data = np.zeros((len(table), h, wid, channels), np.uint8)
    meta = np.zeros((len(table), 16), np.float32)
    for r in range(len(table)):
        a, i, b, s, k, win = table[r]
        x, y = p[i]
        ox, oy = round(x), round(y)
        f = meta[r]
        f[0] = (x - ox) * s
        f[1] = y - oy
        f[2] = mode
        f[3] = s
        f[4] = min(1.0, np.log1p(travel[r] / 1600.0) / 3.0)
        f[5] = min(1.0, (arc[b] - arc[a]) / 1300.0)
        f[6] = min(1.0, (p[b, 1] - p[a, 1]) / 120.0)
        f[7] = min(1.0, min(y % 1600, 1600 - y % 1600) / 55.0)
        for step in (-1, 1):
            j = i
            for m, t in enumerate((5.0, 17.0)):
                while a <= j + step <= b and abs(arc[j + step] - arc[i]) <= t:
                    j += step
                u, v = p[j]
                if a <= j + step <= b:
                    z = (t - abs(arc[j] - arc[i])) / max(
                        1.0e-7, abs(arc[j + step] - arc[j])
                    )
                    u += z * (p[j + step, 0] - u)
                    v += z * (p[j + step, 1] - v)
                col = 8 + 4 * m + (step + 1)
                f[col] = s * (x - u) / t
                f[col + 1] = abs(v - y) / t
        for u in range(h):
            yy = max(0, min(pm.shape[0] - 1, oy + u - OY))
            for v in range(wid):
                xx = max(0, min(pm.shape[1] - 1, ox + (v - OX) * s))
                d = data[r, u, v]
                for c in range(3):
                    d[c] = pix[yy, xx, c]
                d[3] = pm[yy, xx]
                d[4] = min(255, 85 * int(cnt[yy, xx]))
                d[5] = 255 if owners[yy, xx] == slots[k] + 1 else 0
                d[6] = 255 if owners[yy, xx] and not d[5] else 0
        # Include the subpixel offset of the turning vertex and the
        # shape and direction of both arms leaving it.
        for step in (-1, 1):
            j = i
            for m in range(45):
                t = 0.5 * m
                while a <= j + step <= b and abs(arc[j + step] - arc[i]) < t:
                    j += step
                if not a <= j + step <= b:
                    break
                z = (t - abs(arc[j] - arc[i])) / max(
                    1.0e-7, abs(arc[j + step] - arc[j])
                )
                u = OX + s * (p[j, 0] + z * (p[j + step, 0] - p[j, 0]) - ox)
                v = OY + p[j, 1] + z * (p[j + step, 1] - p[j, 1]) - oy
                for yy in range(int(v), int(v) + 2):
                    for xx in range(int(u), int(u) + 2):
                        if 0 <= yy < h and 0 <= xx < wid:
                            amp = (
                                255.0
                                * max(0.0, 1.0 - abs(u - xx))
                                * max(0.0, 1.0 - abs(v - yy))
                            )
                            data[r, yy, xx, 7] = max(int(amp), data[r, yy, xx, 7])
                            if m == 0:
                                data[r, yy, xx, 8] = int(amp)
    return data, meta


@njit(cache=True, inline="always")
def quality(d):
    return min(1.0, max(0.0, 0.5 + (16.0 - d) / 7.2))


def slope(q):
    # Centre the local length measurement. Breaks between separate parts
    # have no tangent contribution, including along very short terminal arms.
    v = np.diff(q, axis=0)
    n = np.hypot(*v.T)
    v[(n < 0.4) | (n > 1.7)] = 0.0
    z = np.zeros_like(q)
    z[1:] += v
    z[:-1] += v
    z /= np.maximum(1.0e-6, np.hypot(*z.T))[:, None]
    return z


@njit(cache=True)
def score(p, table, ids, q, direction, gt, zone):
    n_move = len(MOVES)
    out = np.zeros((len(ids), n_move, 2), np.float32)
    valid = np.zeros(len(ids), np.bool_)
    ratio = min(3.8, max(0.8, len(q) / len(gt)))
    cp = ratio ** (-0.66)
    cr = ratio**0.34
    base = 0
    j0 = 0
    # A local precision cost depends on the total current precision.
    for j in range(len(q)):
        x, y = q[j]
        while j0 < len(gt) and gt[j0, 1] < y - 4.0:
            j0 += 1
        for i in range(j0, len(gt)):
            if gt[i, 1] > y + 4.0:
                break
            if (gt[i, 0] - x) ** 2 + (gt[i, 1] - y) ** 2 <= 16.0:
                base += 1
                break
    missing = min(0.22, 1.0 - base / len(q))
    qs = np.empty((len(q), 5))
    gs = np.empty((len(gt), 2))
    covered = np.empty((len(gt), n_move))
    density = np.empty(n_move)
    best = np.empty(n_move)
    for r in range(len(ids)):
        a, i, b, s, k, win = table[ids[r]]
        x, y = p[i]
        ok = False
        for rect in zone:
            if rect[0] + 9.0 < x < rect[2] - 9.0 and rect[1] + 5.0 < y < rect[3] - 5.0:
                ok = True
                break
        if not ok:
            continue
        nq = ng = changed = 0
        for j in range(
            np.searchsorted(q[:, 1], y - RY - 9.0),
            np.searchsorted(q[:, 1], y + RY + 9.0),
        ):
            dx = (q[j, 0] - x) * s
            dy = q[j, 1] - y
            if abs(dx) > RX + 9.0:
                continue
            u, v = direction[j, 0] * s, direction[j, 1]
            wt = weight(dx, dy)
            grad = weight(dx + 0.5 * u, dy + 0.5 * v) - weight(
                dx - 0.5 * u, dy - 0.5 * v
            )
            if wt > 0:
                changed += 1
            qs[nq, 0] = dx
            qs[nq, 1] = dy
            qs[nq, 2] = wt
            qs[nq, 3] = u
            qs[nq, 4] = grad
            nq += 1
        if changed < 2:
            continue
        valid[r] = True
        for j in range(
            np.searchsorted(gt[:, 1], y - RY - 4.5),
            np.searchsorted(gt[:, 1], y + RY + 4.5),
        ):
            dx = (gt[j, 0] - x) * s
            if abs(dx) > RX + 4.5:
                continue
            gs[ng, 0] = dx
            gs[ng, 1] = gt[j, 1] - y
            for d in range(n_move):
                covered[ng, d] = 0.0
            ng += 1
        for t in range(nq):
            u, v, g, slope_x, grad = qs[t]
            if g <= 0.0:
                # This point is static. It can still cover a label.
                for z in range(ng):
                    dx, dy = u - gs[z, 0], v - gs[z, 1]
                    dd = dx * dx + dy * dy
                    if dd < 19.6:
                        h = quality(dd)
                        for d in range(n_move):
                            covered[z, d] = max(covered[z, d], h)
                continue
            for d in range(n_move):
                best[d] = 0.0
                slope = grad * MOVES[d]
                density[d] = np.sqrt(max(0.04, 1.0 + slope * (2.0 * slope_x + slope)))
            for z in range(ng):
                dy = gs[z, 1] - v
                if abs(dy) > 4.45:
                    continue
                dx = gs[z, 0] - u
                if abs(dx) > 4.45 + g * 10.0:
                    continue
                for d in range(n_move):
                    lateral = dx - g * MOVES[d]
                    h = quality(dy * dy + lateral * lateral)
                    best[d] = max(best[d], h)
                    covered[z, d] = max(covered[z, d], h)
            for d in range(1, n_move):
                # Linearisation of the fraction of matched points.
                diff = (best[d] - 1.0 + missing) * density[d] - (
                    best[0] - 1.0 + missing
                )
                out[r, d, 0] += cp * diff
        for z in range(ng):
            for d in range(1, n_move):
                out[r, d, 1] += cr * (covered[z, d] - covered[z, 0])
    return out, valid


def targets(key, curves, p, slots, table):
    truth, zones = archive.load(hinge.JOB["a"].truth, key, True)
    gt = w.metric._Parts(truth)
    prior = w.metric._Parts(curves)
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
        q = w.metric._clip_window(prior.curves[sid], zone[ya])
        ref = ref[ref[:, 1].argsort(kind="stable")]
        sort = q[:, 1].argsort(kind="stable")
        out[ix], valid[ix] = score(p, table, ix, q[sort], slope(q)[sort], ref, zone[ya])
    return out, valid


def make(key):
    a = hinge.JOB["a"]
    path = a.dest / (key + ".npz")
    if path.is_file():
        with np.load(path) as f:
            return len(f["table"])
    curves = archive.load(a.source, key)
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    table, arc, travel = anchors(p, lim, s)
    prob, cnt = [
        st.PixelMap(key, st.JOB["files"][k], (0, 0)).m for k in ("probs", "cnt")
    ]
    with Image.open(st.JOB["paths"][key]) as im:
        pix = np.asarray(im.convert("RGB"))
    owner = history.ownership(p, lim, s, *prob.shape)
    mode = {"1": 0, "P": 0.33, "L": 0.33, "RGB": 0.67, "RGBA": 1.0}[
        st.JOB["modes"][key]
    ]
    image, meta = fields(p, lim, s, arc, table, travel, pix, prob, cnt, owner, mode)
    del pix, prob, cnt, owner
    data = {}
    if key in hinge.JOB["train"]:
        t, ok = targets(key, curves, p, s, table)
        data = dict(target=t, valid=ok)
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, table=table, x=image, meta=meta, **data)
    path.with_suffix(".tmp").replace(path)
    return len(table)


if __name__ == "__main__":
    hinge.main(make, __doc__)
