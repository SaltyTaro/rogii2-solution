"""Adjust a local branch only where it separates from confident sector traces."""

import argparse
from pathlib import Path

import numpy as np
from numba import njit
import bundle
import joint
import pen_apply
import screen
import sector_motion
import wells as w

# confidence threshold, separation, amplitude, depth tolerance, spacing, endpoints
OPTIONS = {
    "deeper": (0.34, 1.55, 1.0, 2.0, 2.0, True),
    "precise": (0.42, 1.70, 0.95, 2.0, 2.0, True),
    "active": (0.32, 2.10, 0.95, 2.25, 2.5, True),
    "thin": (0.35, 1.30, 0.87, 2.7, 3.0, True),
    "quick": (0.33, 1.60, 0.88, 1.6, 3.5, True),
    "crisp": (0.34, 1.45, 0.93, 2.5, 1.8, True),
    "confident": (0.40, 2.30, 0.84, 2.5, 0.0, True),
    "certain": (0.66, 2.7, 0.93, 2.5, 0.0, False),
    "near": (0.55, 1.55, 0.78, 2.0, 0.0, False),
    "firm": (0.46, 2.5, 0.89, 2.0, 0.0, True),
    "close": (0.42, 1.25, 0.83, 1.8, 0.0, True),
    "sparse": (0.60, 2.5, 0.93, 2.0, 5.0, False),
    "sample": (0.54, 2.6, 0.98, 2.0, 3.0, True),
    "edge": (0.50, 1.8, 0.78, 2.0, 4.0, True),
    "strong": (0.39, 1.85, 0.92, 1.8, 3.0, True),
    "tip": (0.51, 1.25, 0.82, 1.0, 3.0, False),
    "center": (0.51, 1.0, 0.77, 3.0, 4.0, True),
    "easy": (0.62, 1.0, 0.56, 3.0, 0.0, True),
}


def read(a, key, c):
    if key not in a.active:
        return
    slots, ya, center, _ = pen_apply.get_meta(a.folder, key)
    p, lim, sid, grid = bundle.info(c)
    orig = pen_apply.raster_rows(grid, slots, ya)
    use = ((slots >= 0).sum(1) >= 6)[:, None] & (slots >= 0)
    keys = np.column_stack(
        (np.broadcast_to(ya[:, None] // w.W, slots.shape)[use], slots[use])
    )
    stats = []
    for path in a.models:
        with np.load(path / (key + ".npz")) as d:
            v = d["position" if a.centers and "position" in d else "trace"].astype(
                np.float32
            )
        v = np.concatenate([v, np.zeros_like(v[:, :1])], axis=1)
        if v.shape[:2] != slots.shape or not np.isfinite(v).all():
            raise ValueError(key)
        x = v[..., 0] + center[:, None, :]
        j, h, _ = joint.align(orig, x, v[..., 1])
        view = v[j, h][use]
        view[..., 0] += np.broadcast_to(center[:, None, :], x.shape)[use]
        stats.append(view)
    lookup = np.full(
        (max(int((p[:, 1].max()) // w.W), keys[:, 0].max()) + 1, len(c)), -1, np.int32
    )
    lookup[keys[:, 0], keys[:, 1]] = np.arange(len(keys))
    if len(np.unique(keys, axis=0)) != len(keys):
        raise ValueError("Duplicate curve ownership")
    target, q = sector_motion.combine(np.stack(stats))
    return p, lim, sid, lookup, target, q


@njit(cache=True)
def move(x, y, row, target, q, conf, minimum, amp, tol):
    if row < 0:
        return 0.0
    t = (y % 1600.0) * 0.5
    a = int(t)
    b = min(a + 1, 799)
    u = t - a
    conf0 = q[row, a] * (1 - u) + q[row, b] * u
    if conf0 < conf:
        return 0.0
    goal = target[row, a] * (1 - u) + target[row, b] * u
    dx = goal - x
    if abs(dx) < minimum or abs(dx) > 38.0:
        return 0.0
    # A trace close to the proposed vertex at a slightly different depth
    # is often a sloping stroke, for which a horizontal move is unnecessary.
    dist = abs(dx)
    for k in range(max(0, a - 4), min(800, a + 6)):
        delta = abs(target[row, k] - x)
        dist = min(dist, np.hypot(delta, 2.0 * (t - k) / tol))
    if dist < minimum:
        return 0.0
    prob = min(1.0, max(0.0, (conf0 - conf) * 4.9))
    length = min(1.0, (dist - minimum) * 0.64)
    return min(23.0, max(-23.0, dx * amp * prob * length))


@njit(cache=True)
def project(p, lim, s, lookup, target, q, conf, minimum, amp, tol, spacing, ends):
    n = len(p)
    if spacing > 0.0:
        for j in range(len(s)):
            a, b = lim[j], lim[j + 1] - 1
            n += int((p[b, 1] - p[a, 1]) / spacing) + 1
    out = np.empty((n, 2), np.float64)
    ptr = np.zeros(len(lim), np.int64)
    size = changed = 0
    for j, slot in enumerate(s):
        a, b = lim[j], lim[j + 1]
        good = (p[b - 1, 1] - p[a, 1]) > 90
        for i in range(a, b):
            x, y = p[i]
            r = lookup[int(y // 1600), slot]
            d = 0.0
            if r >= 0 and good and (ends or (i > a and i + 1 < b)):
                d = move(x, y, r, target, q, conf, minimum, amp, tol)
            z = x if abs(d) < 0.05 else np.round(x + d, 2)
            if i > a and y == out[size - 1, 1] and z == out[size - 1, 0]:
                z = x
            changed += int(z != x)
            out[size, 0] = z
            out[size, 1] = y
            size += 1
            if r < 0 or not good or spacing <= 0 or i + 1 == b:
                continue
            x1, y1 = p[i + 1]
            if y1 - y < 1.45 * spacing or int(y1 // 1600) != int(y // 1600):
                continue
            count = int(np.floor((y1 - y) / spacing + 0.5))
            for v in range(1, count):
                t = np.round(y + (y1 - y) * v / count, 2)
                mid = x + (x1 - x) * (t - y) / (y1 - y)
                d = move(mid, t, r, target, q, conf, minimum, amp, tol)
                if abs(d) < 0.45:
                    continue
                out[size, 0] = np.round(mid + d, 2)
                out[size, 1] = t
                size += 1
                changed += 1
        ptr[j + 1] = size
    if size > n:
        raise ArithmeticError("Allocation too small")
    return out[:size], ptr, changed


def apply(curves, inputs, variant):
    if inputs is None:
        return curves, 0
    out, ptr, n = project(*inputs, *OPTIONS[variant])
    if not n:
        return curves, 0
    if len(out) > 5000000:
        raise ValueError("Vertex limit")
    return bundle.split(out, ptr, inputs[2], len(curves)), n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("folder", type=Path)
    p.add_argument("--models", nargs="+", type=Path, required=True)
    p.add_argument("--test", action="store_true")
    p.add_argument("--centers", action="store_true")
    p.set_defaults(variants=list(OPTIONS))
    args = p.parse_args()
    args.active = pen_apply.select(args.folder, args.test, 0.91)
    project(
        np.array([[0.0, 0.0], [1.0, 100.0]]),
        np.array([0, 2]),
        np.array([0], np.int64),
        np.array([[-1]], np.int32),
        np.zeros((1, 800), np.float32),
        np.zeros((1, 800), np.float32),
        *OPTIONS["edge"],
    )
    print(f"Eligible wells {len(args.active)}")
    screen.execute(args, read, apply)
