"""Lateral correction at contacts using the two pens' appearance.

Sample every four rows, aligned with the identity embedding map. Estimate
a colour profile and a mean embedding for each trace in the window, putting
most weight on rows away from competing curves. At a contact compare all
candidate positions to that trace and its nearest neighbour.
"""

from numba import njit
import numpy as np
from PIL import Image

import archive
import contours
import donors
import history
import normal as nm
import strips as st
import tent
import wells as w

STEP = 4.0
RADIUS = 7.5
MAXMOVE = 9.6
LIMIT = 16.0


@njit(cache=True)
def lattice(p, lim):
    n = 0
    for k in range(len(lim) - 1):
        lo, hi = lim[k], lim[k + 1] - 1
        if hi - lo >= 2:
            n += max(0, int((p[hi, 1] - p[lo, 1]) / STEP) + 2)
    index = np.empty(n, np.int32)
    alpha = np.empty(n)
    part = np.empty(n, np.int32)
    edges = np.zeros(len(lim), np.int64)
    used = 0
    for k in range(len(lim) - 1):
        lo, hi = lim[k], lim[k + 1] - 1
        a, b = p[lo, 1], p[hi, 1]
        if b - a > 80.0 and hi - lo >= 2:
            t = np.ceil((a - 2.0) / STEP) * STEP + 2.0
            i = lo
            while t < b:
                while i < hi and p[i + 1, 1] <= t:
                    i += 1
                if i >= hi:
                    break
                ya = np.floor(t / 1600) * 1600
                if t - ya > 7 and t - ya < 1593 and min(b, ya + 1600) - max(a, ya) > 80:
                    index[used] = i
                    alpha[used] = (t - p[i, 1]) / (p[i + 1, 1] - p[i, 1])
                    part[used] = k
                    used += 1
                t += STEP
        edges[k + 1] = used
    return index[:used], alpha[:used], part[:used], edges


@njit(cache=True)
def tone(rgb):
    r, g, b = int(rgb[0]), int(rgb[1]), int(rgb[2])
    if min(r, g, b) > 145 and max(r, g, b) - min(r, g, b) < 55:
        return 0
    return 1 + (r // 32) * 64 + (g // 32) * 8 + (b // 32)


@njit(cache=True)
def resemblance(g, e, avg, weights, emb):
    if g < 0 or e < 0 or weights[g] < 2.0:
        return 0.0
    d = 0.0
    for h in range(8):
        d += (avg[g, h] - emb[e, h]) ** 2
    return 255.0 / (1.0 + 0.55 * d)


@njit(cache=True)
def additional(q, slots, groups, codes, nwin, pix, pm, owner, first, x0, x1, emb):
    n = len(q)
    other = np.full(n, -1, np.int32)
    separation = np.full(n, 18.0, np.float32)
    matched = np.full((n, nm.SPAN), -1, np.int32)
    inks = np.zeros((n, nm.SPAN), np.int16)
    ngrp = len(codes)
    appearance = np.zeros((ngrp, 513), np.float32)
    total = np.zeros_like(appearance)
    vectors = np.zeros((ngrp, 8))
    norm = np.zeros(ngrp)
    for i in range(n):
        g = groups[i]
        x, y = q[i]
        cy = max(0, min(len(pm) - 1, int(round(y))))
        cx = round(x)
        win = int(y // 1600)
        for xx in range(max(0, cx - 18), min(pm.shape[1], cx + 19)):
            label = owner[cy, xx]
            if label == 0 or label == slots[i] + 1:
                continue
            d = abs(xx - x)
            if d >= separation[i]:
                continue
            if label == 65535:
                separation[i] = d
                continue
            code = (int(label) - 1) * nwin + win
            near = np.searchsorted(codes, code)
            if near < ngrp and codes[near] == code:
                other[i] = near
                separation[i] = d
        confidence = max(0.065, min(1.0, separation[i] / 10.0))
        k = first[cy]
        end = first[cy + 1]
        for j in range(nm.SPAN):
            xx = cx + j - nm.B
            if xx < 0 or xx >= pm.shape[1]:
                continue
            c = tone(pix[cy, xx])
            inks[i, j] = c
            w0 = confidence * (0.24 + 0.76 * pm[cy, xx] / 255.0)
            if c:
                total[g, c] += w0
                appearance[g, c] += w0 * max(0.0, 1.0 - abs(xx - x) / 4.0)
            while k < end and x1[k] < xx:
                k += 1
            if k < end and x0[k] <= xx:
                matched[i, j] = k
                if abs(xx - x) < 1.6:
                    for z in range(8):
                        vectors[g, z] += confidence * emb[k, z]
                    norm[g] += confidence
    for g in range(ngrp):
        vectors[g] /= max(1.0, norm[g])
        strength = appearance[g] / (total[g] + 3.5)
        scale = max(0.10, strength.max())
        appearance[g] = strength / scale
    out = np.zeros((n, nm.SPAN, 5), np.uint8)
    for i in range(n):
        g = groups[i]
        rival = other[i]
        for j in range(nm.SPAN):
            c = inks[i, j]
            k = matched[i, j]
            out[i, j, 0] = st.cap(255 * appearance[g, c])
            out[i, j, 1] = st.cap(resemblance(g, k, vectors, norm, emb))
            if rival >= 0:
                out[i, j, 2] = st.cap(255 * appearance[rival, c])
                out[i, j, 3] = st.cap(resemblance(rival, k, vectors, norm, emb))
            out[i, j, 4] = st.cap(14.0 * separation[i])
    return out


def make(key):
    a = tent.JOB["args"]
    dest = a.dest / key
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "index.npy").is_file():
        return len(np.load(dest / "index.npy"))
    curves = archive.load(a.source, key)
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    left, alpha, part, edges = lattice(p, lim)
    q = p[left] + (p[left + 1] - p[left]) * alpha[:, None]
    q[:, 1] = np.rint(q[:, 1])
    orient = np.zeros_like(q)
    orient[:, 0] = 1
    pm, cc = [
        st.PixelMap(key, st.JOB["files"][field], (0, 0)).m for field in ("probs", "cnt")
    ]
    with Image.open(st.JOB["paths"][key]) as scan:
        pix = np.asarray(scan.convert("RGB"))
    owner = history.ownership(p, lim, s, *pm.shape)
    mode = {"1": 0, "P": 85, "L": 85, "RGB": 170, "RGBA": 255}[st.JOB["modes"][key]]
    x = nm.rgb_profile(q, orient, edges, p, left, alpha, s, pix, pm, cc, owner, mode)
    # The first well is built before forking the workers. Avoid passing an
    # open archive and its shared file offset from parent to children.
    try:
        y, x0, x1, emb, _ = st.ef.read_table(key)
    finally:
        for handle in st.ef.JOB["open"].values():
            handle.close()
        st.ef.JOB["open"].clear()
    first = np.searchsorted(y, np.arange(len(pm) + 1))
    nwin = len(pm) // 1600 + 2
    codes, groups = np.unique(
        s[part] * nwin + (q[:, 1] // 1600).astype(int), return_inverse=True
    )
    add = additional(
        q, s[part], groups, codes, nwin, pix, pm, owner, first, x0, x1, emb
    )
    del pix, pm, cc, owner, emb
    out = np.empty((len(q), donors.WIDTH), np.uint8)
    out[:, : nm.G] = x[:, : nm.G]
    profiles = out[:, nm.G :].reshape(len(q), nm.SPAN, nm.C + 5)
    profiles[:, :, : nm.C] = x[:, nm.G :].reshape(len(q), nm.SPAN, nm.C)
    profiles[:, :, nm.C :] = add
    np.save(dest / "input.npy", contours.pad(out))
    del out, profiles, x, add
    if key in tent.JOB["train"]:
        z = tent.targets(
            key, curves, q, part, s, q[:, 1], orient, RADIUS, MAXMOVE, LIMIT, True
        )
        if (z[:, tent.SEARCH : -2 : tent.N] > 0).any():
            raise ValueError("Zero shift changed the stroke")
        np.save(dest / "target.npy", contours.pad(z))
    np.save(dest / "index.npy", left)
    return len(left)


if __name__ == "__main__":
    tent.main(make, __doc__)
