"""Apply a local field normal to each pen while preserving the depth order."""

import argparse
from pathlib import Path

import numpy as np
from numba import njit

import mesh
import arc_apply
import bundle
import normal
import screen
import tent_apply
import wells as w

# Recall multiplier, loss penalty, cost, minimum, continuity, amplitude,
# limit on frequent large displacements, insert controls, radial sharing.
SETTINGS = {
    "faint": (1.03, 1.08, 0.008, 0.005, 0.26, 0.27, 0.27, 0, True),
    "mild": (1.10, 1.06, 0.006, 0.004, 0.26, 0.43, 0.30, 2, True),
    "fixed": (1.10, 1.06, 0.006, 0.004, 0.26, 0.43, 0.30, 0, True),
    "clear": (1.10, 1.035, 0.004, 0.002, 0.28, 0.60, 0.31, 2, True),
    "firm": (1.12, 1.0, 0.003, 0.002, 0.28, 0.83, 0.33, 2, True),
    "pull": (1.52, 1.02, 0.006, 0.004, 0.30, 0.53, 0.29, 2, True),
    "follow": (1.94, 1.03, 0.007, 0.006, 0.28, 0.52, 0.30, 2, True),
    "center": (0.71, 1.04, 0.006, 0.004, 0.28, 0.52, 0.29, 2, True),
    "short": (1.08, 1.10, 0.010, 0.010, 0.09, 0.43, 0.25, 2, True),
    "soft": (1.14, 1.05, 0.004, 0.002, 0.55, 0.57, 0.32, 2, True),
    "linear": (1.10, 1.06, 0.006, 0.004, 0.26, 0.43, 0.30, 2, False),
    "strong": (1.35, 1.02, 0.005, 0.002, 0.25, 0.62, 0.31, 2, False),
    "axial": (1.10, 1.05, 0.006, 0.004, 0.25, 0.53, 0.30, 1, True),
    "depth": (1.10, 1.05, 0.006, 0.004, 0.25, 0.53, 0.30, 2, True),
    "calm": (1.24, 1.065, 0.006, 0.004, 0.33, 0.36, 0.28, 1, True),
    "fine": (1.15, 1.06, 0.007, 0.007, 0.22, 0.46, 0.26, 1, True),
    "adaptive": (1.35, 1.03, 0.005, 0.003, 0.26, 0.60, 0.30, 2, False),
    "trace": (1.46, 1.025, 0.005, 0.003, 0.30, 0.55, 0.32, 2, False),
    "smooth": (1.24, 1.04, 0.004, 0.003, 0.45, 0.61, 0.31, 2, False),
    "energy": (1.24, 1.01, 0.004, 0.002, 0.22, 0.69, 0.31, 2, False),
    "clean": (1.32, 1.055, 0.006, 0.005, 0.30, 0.48, 0.30, 1, False),
    "tense": (1.58, 1.02, 0.004, 0.002, 0.23, 0.68, 0.30, 2, False),
}


@njit(cache=True, inline="always")
def hash_cell(k, i, j, n):
    return ((k * 19349663) ^ (i * 73856093) ^ (j * 83492791)) % n


@njit(cache=True)
def share(p, lim, s, controls, part, move):
    width = mesh.RADIUS
    size = 2 * len(controls) + 1
    head = np.full(size, -1, np.int32)
    link = np.empty(len(controls), np.int32)
    cx = np.empty(len(controls), np.int32)
    cy = np.empty(len(controls), np.int32)
    for k in range(len(controls)):
        cx[k] = int(controls[k, 0] // width)
        cy[k] = int(controls[k, 1] // width)
        z = hash_cell(s[part[k]], int(cx[k]), int(cy[k]), size)
        link[k] = head[z]
        head[z] = k
    out = np.zeros_like(p)
    moved = np.zeros_like(controls)
    row = 0
    for i in range(len(p) + len(controls)):
        if i < len(p):
            while lim[row + 1] <= i:
                row += 1
            if lim[row + 1] - lim[row] < 3:
                continue
            slot = s[row]
            x, y = p[i]
        else:
            slot = s[part[i - len(p)]]
            x, y = controls[i - len(p)]
        a = int(x // width)
        b = int(y // width)
        dx = dy = den = 0.0
        for u in range(a - 1, a + 2):
            for v in range(b - 1, b + 2):
                t = head[hash_cell(slot, u, v, size)]
                while t >= 0:
                    if s[part[t]] == slot and cx[t] == u and cy[t] == v:
                        if int(y // 1600.0) == int(controls[t, 1] // 1600.0):
                            d = mesh.weight(controls[t, 0] - x, controls[t, 1] - y)
                            dx += d * move[t, 0]
                            dy += d * move[t, 1]
                            den += d
                    t = link[t]
        den = max(0.88, den)
        if i < len(p):
            out[i, 0] = dx / den
            out[i, 1] = dy / den
        else:
            moved[i - len(p), 0] = dx / den
            moved[i - len(p), 1] = dy / den
    return out, moved


@njit(cache=True)
def shift(p, lim, move, depth, end_weight=0.58):
    """Project separately on every part, with fixed positions at window edges."""
    out = p.copy()
    edits = 0
    m = np.empty(len(p))
    cnt = np.empty(len(p), np.int32)
    for a, b in zip(lim[:-1], lim[1:]):
        if b - a < 3:
            continue
        k = 0
        changed = False
        for i in range(a, b):
            amp = end_weight if i == a or i == b - 1 else 1.0
            dx = move[i, 0] * amp
            y = p[i, 1]
            dy = move[i, 1] * amp * depth
            if abs(dx) > 0.004 or abs(dy) > 0.004:
                changed = True
            if abs(dx) > 0.004:
                out[i, 0] = round(max(0.0, p[i, 0] + dx), 2)
            low = 1600.0 * np.floor(y / 1600.0)
            if min(y - low, low + 1600.0 - y) < 1.6:
                dy = 0.0
            m[k] = y + dy
            cnt[k] = 1
            while k > 0 and m[k - 1] > m[k]:
                m[k - 1] = (m[k] * cnt[k] + m[k - 1] * cnt[k - 1]) / (
                    cnt[k] + cnt[k - 1]
                )
                cnt[k - 1] += cnt[k]
                k -= 1
            k += 1
        if not changed:
            continue
        j = a
        for i in range(k):
            for _ in range(cnt[i]):
                out[j, 1] = round(m[i], 2)
                j += 1
        n = 0
        valid = True
        length = 0.0
        for i in range(a, b):
            if out[i, 1] // 1600.0 != p[i, 1] // 1600.0:
                valid = False
                break
            if out[i, 0] != p[i, 0] or out[i, 1] != p[i, 1]:
                n += 1
            if i == a:
                continue
            dx = out[i, 0] - out[i - 1, 0]
            dy = out[i, 1] - out[i - 1, 1]
            if dy < 0 or dy == 0 and (dx == 0 or dx * (p[i, 0] - p[i - 1, 0]) < 0):
                valid = False
                break
            length += np.hypot(dx, dy)
        if valid and length > 48.1:
            edits += n
        else:
            out[a:b] = p[a:b]
    return out, edits


def read(a, key, curves):
    bit = a.scans[key] == "1"
    if bit and all(
        "_eligible" in name or "_safe" in name or "_deep" in name for name in a.variants
    ):
        return
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    left, alpha, part, ends, d = mesh.lattice(p, lim)
    if a.inputs and not np.array_equal(left, np.load(a.inputs / key / "index.npy")):
        raise ValueError(key)
    scores = np.load(a.pred / (key + ".npy"))[: len(left)].astype(np.float32)
    if scores.shape != (len(left), 4, normal.N) or not np.isfinite(scores).all():
        raise ValueError("Scores")
    pos = d[left] + (d[left + 1] - d[left]) * alpha
    q = p[left] + (p[left + 1] - p[left]) * alpha[:, None]
    return (
        p,
        lim,
        s,
        left,
        alpha,
        part,
        ends,
        d,
        pos,
        q,
        normal.axes(p, left),
        scores,
        bit,
    )


def apply(curves, data, variant):
    if data is None:
        return curves, 0
    p, lim, s, left, alpha, part, ends, d, pos, q, axes, scores, bit = data
    if not len(left):
        return curves, 0
    name, _, flag = variant.partition("_")
    if bit and flag in ("eligible", "safe", "deep"):
        return curves, 0
    *config, amp, guard, dense, radial = SETTINGS[name]
    move = tent_apply.offsets(
        pos, part, axes, scores, *config, mesh.LIMIT, mesh.STEP, mesh.DELTA
    )
    amp *= np.clip((guard - (np.abs(move).max(1) > 1.0).mean()) / 0.115, 0.0, 1.0)
    if amp == 0:
        return curves, 0
    if name == "depth":
        move[:, 0] = 0.0
    if name == "axial":
        move[:, 1] = 0.0
    if flag in ("long", "shallow"):
        deep = p[lim[part + 1] - 1, 1] - p[lim[part], 1] > 80.0
        move[deep if flag == "shallow" else ~deep] = 0.0
    if flag in ("eligible", "safe", "deep"):
        length = d[lim[part + 1] - 1]
        span = p[lim[part + 1] - 1, 1] - p[lim[part], 1]
        if flag == "deep":
            move[span < 80.0] = 0.0
        if flag == "eligible":
            move[(length < 172.0) | (span < 32.0)] = 0.0
        if flag == "safe":
            move[(length < 245.0) | (span < 68.0)] = 0.0
    if radial:
        raw, move = share(p, lim, s, q, part, move)
    else:
        raw = arc_apply.interpolate(p, lim, ends, d, pos, move)
    points, change, newlim = arc_apply.insert(
        p, lim, raw, left, alpha, move, dense, amp
    )
    updated, count = shift(points, newlim, change, 0.54 if flag == "flat" else 1.0)
    return (bundle.split(updated, newlim, s, len(curves)) if count else curves), count


def warm():
    p = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    lim = np.array([0, 3], np.int64)
    s = np.zeros(1, np.int64)
    a = np.zeros(1, np.int32)
    q = p[:1]
    move = tent_apply.offsets(
        np.zeros(1),
        a,
        q,
        np.zeros((1, 4, normal.N), np.float32),
        *SETTINGS["clear"][:5],
        mesh.LIMIT,
        mesh.STEP,
        mesh.DELTA,
    )
    share(p, lim, s, q, a, move)
    shift(p, lim, p, 1.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    screen.add(parser)
    parser.add_argument("pred", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--test", action="store_true")
    parser.set_defaults(variants=list(SETTINGS))
    args = parser.parse_args()
    mesh.st.init("test" if args.test else "train")
    args.scans = mesh.st.JOB["modes"]
    warm()
    screen.execute(args, read, apply)
