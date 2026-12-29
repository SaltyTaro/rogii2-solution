"""Find unresolved endpoints, including short fragments and cut ends by a window.

Train on the remaining coverage in the matched reference. A reference
pixel of a short curve has larger weight than a pixel of a longer curve.
"""

import numpy as np
from PIL import Image

import archive
import fan
import hinge
import history
import strips as st
import wells as w


def anchors(p, lim):
    a = lim[:-1]
    b = lim[1:] - 1
    steps = np.hypot(*np.diff(p, axis=0).T)
    steps[b[:-1]] = 0.0
    arc = np.r_[0.0, steps.cumsum()]
    i = np.column_stack((a, b)).ravel()
    side = np.tile([-1, 1], len(a))
    k = np.repeat(np.arange(len(a)), 2)
    keep = (arc[b[k]] - arc[a[k]] >= 44.1) & (b[k] > a[k])
    keep &= p[b[k], 1] >= p[a[k], 1]
    keep &= side * (p[i, 1] - p[np.clip(i - side, 0, len(p) - 1), 1]) >= 0.0
    table = np.column_stack((a[k], i, b[k], side, k, p[i, 1] // 1600)).astype(np.int32)
    return table[keep], arc


def targets(key, curves, p, slots, table):
    truth, zones = archive.load(hinge.JOB["a"].truth, key, True)
    gt = w.metric._Parts(truth)
    prior = w.metric._Parts(curves)
    zone = dict(st.mu.zone_windows(zones))
    pairs = hinge.JOB["pairs"][key]
    group = table[:, 5] * 1000 + slots[table[:, 4]]
    order = group.argsort(kind="stable")
    out = np.zeros((len(table), len(fan.MOVES), 2), np.float32)
    valid = np.zeros(len(table), bool)
    for ix in np.split(order, np.flatnonzero(np.diff(group[order])) + 1):
        if not len(ix):
            continue
        win, sid = divmod(group[ix[0]], 1000)
        ya = win * w.W
        gid = pairs.get((ya, sid), -1)
        if gid < 0:
            continue
        q = prior.curves[sid]
        ref = w.metric._clip_window(gt.curves[gid], zone[ya])
        current = w.metric._clip_window(q, zone[ya])
        ref = ref[ref[:, 1].argsort(kind="stable")]
        t, ok = fan.value(p, table, ix, ref, q.pts, q.order, q.ys, zone[ya], 1)
        ratio = np.clip(len(current) / len(ref), 0.8, 3.8)
        t[:, :, 0] /= ratio**0.70
        t[:, :, 1] *= ratio**0.30
        out[ix] = t
        valid[ix] = ok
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
    table, arc = anchors(p, lim)
    prob, cnt = [
        st.PixelMap(key, st.JOB["files"][k], (0, 0)).m for k in ("probs", "cnt")
    ]
    with Image.open(st.JOB["paths"][key]) as im:
        pix = np.asarray(im.convert("RGB"))
    owner = history.ownership(p, lim, s, *prob.shape)
    mode = {"1": 0, "P": 0.33, "L": 0.33, "RGB": 0.67, "RGBA": 1.0}[
        st.JOB["modes"][key]
    ]
    image, meta = fan.fields(p, arc, s, table, pix, prob, cnt, owner, mode, 1)
    del pix, prob, cnt, owner
    # Give the network a measure of total pen travel in this window.
    # Each part which crosses a cut contributes in each window it spans.
    win = (p[:, 1] // 1600).astype(np.int64)
    group = win[:-1] * 1000 + np.repeat(s, n)[:-1]
    amount = np.bincount(
        group, weights=np.diff(arc), minlength=int(win.max() + 1) * 1000
    )
    travel = amount[table[:, 5] * 1000 + s[table[:, 4]]]
    meta[:, 4] = np.minimum(1.0, meta[:, 4] * 6)
    meta[:, 5] = np.minimum(1.0, np.log1p(32 * meta[:, 5]) / 3.5)
    meta[:, 6] = np.clip(np.log1p(travel / 1600.0) / 3.0, 0.0, 1.0)
    data = {}
    if key in hinge.JOB["train"]:
        t, ok = targets(key, curves, p, s, table)
        data = dict(target=t, valid=ok)
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, table=table, x=image, meta=meta, travel=travel, **data)
    path.with_suffix(".tmp").replace(path)
    return len(table)


if __name__ == "__main__":
    hinge.main(make, __doc__)
