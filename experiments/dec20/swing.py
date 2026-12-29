"""Local lateral displacements for overlapping sector curves.

Measure two-way coverage changes for a compact smooth displacement along
the depth axis, keeping a single trajectory through every crossing.
"""

import argparse
from pathlib import Path
import time

from numba import njit
import numpy as np
import archive
import bundle
import multiplicity as mu
import pen_apply
import wells as w


STEP = 1.08
HALF = 11
N = 2 * HALF + 1
RADIUS = 8.0
L = 800
JOB = {}


@njit(cache=True)
def targets(q, g, ya):
    # A bit in the coverage mask denotes a hit for one lateral shift.
    # Stationary points beyond the support of the displacement can still
    # cover a reference point close to the edge of that support.
    target = np.zeros((L, 4 * N + 1), np.uint8)
    planes = np.zeros((4, N), np.float64)
    hit = np.zeros(len(g), np.int64)
    left = np.searchsorted(g[:, 1], q[:, 1] - 4.0000001)
    right = np.searchsorted(g[:, 1], q[:, 1] + 4.0000001, side="right")
    all_bits = (1 << N) - 1
    for k in range(L):
        y = ya + 2 * k
        a = np.searchsorted(q[:, 1], y - RADIUS, "left")
        b = np.searchsorted(q[:, 1], y + RADIUS, "right")
        if a == b:
            continue
        start = np.searchsorted(q[:, 1], y - RADIUS - 8.01, "left")
        stop = np.searchsorted(q[:, 1], y + RADIUS + 8.01, "right")
        lo = np.searchsorted(g[:, 1], y - RADIUS - 4.01, "left")
        hi = np.searchsorted(g[:, 1], y + RADIUS + 4.01, "right")
        hit[lo:hi] = 0
        planes[:, :] = 0.0
        for i in range(start, stop):
            x, z = q[i]
            taper = max(0.0, 1.0 - ((z - y) / RADIUS) ** 2) ** 2
            h = 0
            for j in range(max(left[i], lo), min(right[i], hi)):
                dx = g[j, 0] - x
                dy = g[j, 1] - z
                extent = 16.0000001 - dy * dy
                if taper < 1.0e-7:
                    if dx * dx <= extent:
                        hit[j] = all_bits
                    continue
                radius = np.sqrt(max(0.0, extent))
                s = max(0, HALF + int(np.ceil((dx - radius) / (taper * STEP))))
                t = min(N, 1 + HALF + int(np.floor((dx + radius) / (taper * STEP))))
                if s < t:
                    mask = (1 << t) - (1 << s)
                    h |= mask
                    hit[j] |= mask
            if taper < 1.0e-7 or h == all_bits or not h:
                continue
            if h & (1 << HALF):
                for j in range(N):
                    planes[2, j] += 1 - ((h >> j) & 1)
            else:
                for j in range(N):
                    planes[0, j] += (h >> j) & 1
        for i in range(lo, hi):
            h = hit[i]
            if h == all_bits or not h:
                continue
            if h & (1 << HALF):
                for j in range(N):
                    planes[3, j] += 1 - ((h >> j) & 1)
            else:
                for j in range(N):
                    planes[1, j] += (h >> j) & 1
        for plane in range(4):
            ratio = 1.0 if plane % 2 == 0 else min(2.0, max(0.5, len(q) / len(g)))
            for j in range(N):
                target[k, plane * N + j] = min(
                    255, round(8.0 * planes[plane, j] * ratio)
                )
        target[k, -1] = 1
    return target


# Codes 1 to 255, centered at 127.5 for quantities that can change sign.
# 0 is reserved for missing rows.
X = 13
SPEEDS = (1, 3, 8, 21)
V = 4 * len(SPEEDS)
WIDTH = 1 + X + 2 * V + 24


def motion(x, k):
    z = np.pad(x, ((0, 0), (k, k)), mode="edge")
    return (z[:, 2 * k :] - z[:, : -2 * k]) / np.sqrt(k), (
        z[:, 2 * k :] + z[:, : -2 * k] - 2 * x
    ) / np.sqrt(k)


def features(p, v, alt, center, idx, fit, style):
    valid = np.isfinite(p)
    x, b, u, m, r, s, xw, wq, pv, xe, sv = v.transpose(2, 0, 1)
    x2, b2, u2, m2, r2, s2 = alt.transpose(2, 0, 1)
    p = np.where(valid, p, x + center)
    px = p - center
    comb = [
        (x - px) / 11.0,
        (x2 - px) / 11.0,
        (xw - px) / 11.0,
        (xe - px) / 11.0,
        (x + m - px) / 11.0,
        (x2 + m2 - px) / 11.0,
        (x - x2) / 4.0,
        (x - xw) / 4.0,
        (x - xe) / 4.0,
        px / 33.0,
        m / 6.0,
        m2 / 6.0,
        (x - px) / 3.0,
    ]
    vel = []
    bend = []
    for xx in (p, x + center, x2 + center, center.astype(np.float32)):
        for length in SPEEDS:
            a, h = motion(xx, length)
            vel.append(a / 12.0)
            bend.append(h / 12.0)
    other = [
        b,
        u,
        r / 12.0,
        s / 7.0,
        b2,
        u2,
        r2 / 12.0,
        s2 / 7.0,
        wq,
        pv,
        sv / 5.0,
        np.broadcast_to(fit[:, None], p.shape),
        abs(px) / 24.0,
    ]
    other += [np.broadcast_to((idx[:, None] == j), p.shape) for j in range(8)]
    other += [np.full(p.shape, style == j) for j in range(3)]
    assert len(comb) == X and len(other) == 24
    ans = np.empty((*p.shape, WIDTH), np.uint8)
    ans[..., 0] = valid * 255
    for i, x in enumerate(comb + vel + bend + other, 1):
        y = x * 127.0 + 127.5 if i <= X + 2 * V else x * 255.0
        ans[..., i] = np.clip(np.rint(y), 1, 255)
    ans[~valid] = 0
    return ans


def clip(parts, slot, z):
    q = w.metric._clip_window(parts.curves[slot], z)
    return q[np.argsort(q[:, 1], kind="stable")]


def rows(key):
    a = JOB["args"]
    base = a.root / key
    c = archive.load(a.source, key)
    with np.load(a.assigned / (key + ".npz")) as t:
        slots = t["slot"]
        ya = t["ya"]
        coord = pen_apply.raster_rows(bundle.info(c)[-1], slots[:, None], ya)[:, 0]
        x = features(
            coord,
            t["pred"].astype("f"),
            t["alt"].astype("f"),
            t["center"],
            t["idx"],
            t["fit"],
            int(t["style"]),
        )
        base.mkdir(exist_ok=False)
        np.save(base / "input.npy", x)
        np.save(base / "index.npy", np.stack([slots, ya], axis=1))
        if "gi" in t:
            truth, zones = archive.load(a.truth, key, True)
            grid = dict(mu.zone_windows(zones))
            g, p = w.metric._Parts(truth), w.metric._Parts(c)
            y = np.zeros((*x.shape[:2], 4 * N + 1), np.uint8)
            for i, (slot, k, gi) in enumerate(zip(slots, ya, t["gi"])):
                if gi < 0 or k not in grid:
                    continue
                q = clip(p, slot, grid[k])
                r = clip(g, gi, grid[k])
                if len(q) >= 120 and len(r) >= 120:
                    y[i] = targets(q, r, k)
            np.save(base / "target.npy", y)
    return len(x)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for col in ("source", "assigned", "root"):
        p.add_argument(col, type=Path)
    p.add_argument("--truth", type=Path)
    p.add_argument("--jobs", type=int, default=16)
    a = p.parse_args()
    keys = sorted(f.stem for f in a.assigned.glob("*.npz"))
    a.root.mkdir(exist_ok=False, parents=True)
    start = time.monotonic()
    JOB.update(args=a)
    if a.truth:
        targets(np.ones((1, 2)), np.ones((1, 2)), 0)
    with w.fork().Pool(a.jobs) as pool:
        n = pool.map(rows, keys, chunksize=1)
    print(f"{sum(n):,} curves in {len(n)} wells in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
