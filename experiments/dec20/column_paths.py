"""Find unclaimed vertical bands in a full-width annotation density map."""

import argparse
from pathlib import Path
import time

from numba import njit
import numpy as np
import pandas as pd

import archive
import balance
import multiplicity as mu
import strips as st
import track_data
import wells as w
import zonecut


JOB = {}
H = 200
N = w.W // H
M = w.W // track_data.STEP


@njit(cache=True)
def clear(grid, h, wid):
    near = np.zeros((h, wid), np.float32)
    scale = H // track_data.STEP
    for t in range(grid.shape[1]):
        row = t // scale
        if row >= h:
            break
        for j in range(grid.shape[0]):
            x = grid[j, t]
            if x < 0:
                continue
            for i in range(max(0, int(x / 2) - 6), min(wid, int(x / 2) + 7)):
                near[row, i] += (
                    max(0.0, min(1.0, 1.8 - 0.15 * abs(x - i * 2 - 0.5))) / scale
                )
    return near


@njit(cache=True)
def paths(heat, near):
    n, wid = heat.shape
    scores = heat - np.minimum(1.0, near) * 0.92
    back = np.empty((n, wid), np.int32)
    out = np.zeros((3, n), np.int32)
    count = 0
    for r in range(3):
        state = scores[0].copy()
        for t in range(1, n):
            add = scores[t].copy()
            for j in range(wid):
                a = j
                u = state[j]
                for k in range(max(0, j - 4), min(wid, j + 5)):
                    q = state[k] - 0.024 * abs(k - j) - 0.009 * (k - j) ** 2
                    if q > u:
                        u = q
                        a = k
                back[t, j] = a
                add[j] += u
            state = add
        idx = np.argmax(state)
        if state[idx] < 0.16 * n:
            break
        for t in range(n - 1, -1, -1):
            out[r, t] = idx
            scores[t, max(0, idx - 6) : min(wid, idx + 7)] = -3.0
            if t > 0:
                idx = back[t, idx]
        count += 1
    return out[:count]


def proposal(zone, grid, heat, ya, ink, mass):
    lo = ya // H
    hi = min(lo + N, len(heat))
    if hi - lo < N or ya + w.W > zone.H:
        return
    h = heat[lo:hi]
    u = mass[lo:hi]
    v = 0.63 * h[:, :, 1] + 0.37 * h[:, :, 0]
    if v.max(axis=1).mean() < 0.20:
        return
    idx = np.arange(N)
    shift = np.arange(-2, 3)
    y = ya + H * (idx + 0.5) - 0.5
    steps = ya + 3 + track_data.STEP * np.arange(M)
    blocks = slice(ya // 8, ya // 8 + M)
    current = grid[:, blocks]
    for rank, columns in enumerate(paths(v, u)):
        if (u[idx, columns] > 0.4).sum() > 2:
            continue
        section, start, end, profile, edges = zone.section(ya + 800.0)
        zp = profile[0]
        sel = (columns[:, None] + shift).clip(0, h.shape[1] - 1)
        weights = h[idx[:, None], sel, 0] + 0.001
        offsets = ((sel - columns[:, None]) * weights).sum(1) / weights.sum(1)
        x = (columns + offsets) * 2 + 0.5
        xx = np.interp(steps, y, x)
        if np.any(x >= zone.W) or np.min(x) < 0:
            continue
        ax = np.r_[x[0], x, x[-1]]
        line = np.round(np.column_stack((ax, np.r_[ya + 0.5, y, ya + w.W - 0.5])), 2)
        dist = np.abs(current - xx)
        best = (dist < 5.5).mean(axis=1).max(initial=0.0)
        if best > 0.4:
            continue
        keep = h[idx, columns]
        pm = (
            ink[steps, np.rint(xx).astype(int).clip(0, zone.W - 1)].astype(float)
            / 255.0
        )
        low = np.maximum(0, np.rint(xx).astype(int) - 3)
        high = np.minimum(zone.W, low + 7)
        peak = (
            ink[
                steps[:, None],
                np.minimum(low[:, None] + np.arange(7), high[:, None] - 1),
            ].max(1)
            / 255.0
        )
        trajectory = np.column_stack([xx, steps])
        z = zone.curve(trajectory)
        off = min(
            (
                abs(x.mean() - d - 25 * (1 - 2 * i))
                for i, q in enumerate(edges)
                for d, p, f in q
                if p > 0.24
            ),
            default=9999.0,
        )
        rate = np.minimum(np.abs(current - xx), 100.0)
        near = (rate < 9).mean(1)
        prev = grid[:, max(0, ya // 8 - M) : ya // 8]
        post = grid[:, ya // 8 + M : ya // 8 + 2 * M]

        def continuity(g, pos):
            return (abs(g - pos) < 9).sum(1).max(initial=0.0) / M

        a = continuity(prev, x[0])
        b = continuity(post, x[-1])
        data = dict(
            ya=ya,
            rank=rank,
            zone=zone.at(zp, x).mean(),
            edge=off,
            segment=section,
            room=min(end - ya - w.W, ya - start),
            xmean=x.mean(),
            xstd=x.std(),
            xrange=np.ptp(x),
            drift=abs(x[0] - x[-1]),
            motion=abs(np.diff(x)).mean(),
            best=best,
            close=(dist < 5.5).any(axis=0).mean(),
            nearby=near.max(initial=0.0),
            at=v[idx, columns].mean(),
            inner=keep[:, 0].mean(),
            ink=pm.mean(),
            peak=peak.mean(),
            zonemap=z,
            before=a,
            after=b,
            outer=keep[:, 2].mean(),
            q=keep[:, 1].mean(),
            weak=keep[:, 1].min(),
            strong=keep[:, 1].max(),
            hits=(keep[:, 1] > 0.6).mean(),
            mild=(keep[:, 1] > 0.35).mean(),
            present=np.count_nonzero((current > 0).sum(1) > 100),
            path=line.ravel().tolist(),
        )
        yield data


def support(key, grid, heat):
    ok = []
    for win in range((len(heat) + N - 1) // N):
        pos = grid[:, win * M : (win + 1) * M]
        for slot in np.flatnonzero((pos >= 0).sum(1) > 25):
            x = pos[slot]
            indices = np.flatnonzero(x >= 0)
            y = (win * N + indices // 25).clip(0, len(heat) - 1)
            col = (
                ((x[indices] - 0.5) / 2).round().astype(int).clip(0, heat.shape[1] - 1)
            )
            bins = (col[:, None] + np.arange(-2, 3)).clip(0, heat.shape[1] - 1)
            q = heat[y, col]
            wide = heat[y[:, None], bins, 1].max(1)
            ok.append(
                (
                    key,
                    win * 1600,
                    slot,
                    np.ptp(x[indices]),
                    q[:, 0].mean(),
                    q[:, 1].mean(),
                    q[:, 2].mean(),
                    wide.mean(),
                    (wide > 0.5).mean(),
                    np.quantile(wide, 0.85),
                )
            )
    return ok


def label(curves, truth, key, items):
    true, zone = archive.load(truth, key, True)
    g = w.metric._Parts(true)
    p = w.metric._Parts(curves)
    wins = 0
    for ya, z in mu.zone_windows(zone):
        gates = [balance.prep(r) for _, r in mu.wcurves(g, z)]
        if not gates:
            continue
        wins += 1
        if ya not in items:
            continue
        q = mu.wcurves(p, z)
        base = balance.matrix([r for _, r in q], gates)
        val = balance.total(base)
        den = 0.5 * (len(q) + len(gates))
        for it in items[ya]:
            line = np.array(it["path"]).reshape(-1, 2)
            piece = w.metric._prepare([line], z)
            if piece is None:
                continue
            extra = balance.matrix([piece], gates)
            new = balance.total(np.vstack([base, extra]))
            it.update(
                delta=new / (den + 0.5) - val / den, score=extra.max(), gain=new - val
            )
    for parts in items.values():
        for it in parts:
            it["nwin"] = wins


def one(key):
    a = JOB["a"]
    curves = archive.load(a.source, key)
    zone = zonecut.Zone(key, "v1", "test" if a.test else "b12")
    x = track_data.chart(curves, zone.H)
    h = np.load(a.maps / (key + ".npy")).astype(np.float32)
    ink = st.PixelMap(key, st.JOB["files"]["probs"], (0, 0)).m
    if ink.shape != (zone.H, zone.W):
        raise ValueError(key)
    near = clear(x, *h.shape[:2])
    items = {}
    for ya in range(0, zone.H, 1600):
        vals = list(proposal(zone, x, h, ya, ink, near))
        if vals:
            items[ya] = vals
    if key in JOB["dev"] and items:
        label(curves, a.truth, key, items)
    return [
        dict(id=key, mode=st.JOB["modes"][key], **it)
        for v in items.values()
        for it in v
    ], support(key, x, h)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "maps", "save"):
        p.add_argument(arg, type=Path)
    p.add_argument("--test", action="store_true")
    p.add_argument("--truth", type=Path)
    p.add_argument("--jobs", type=int, default=14)
    a = p.parse_args()
    if a.test and a.truth:
        raise ValueError("No reference labels for test scans")
    t = time.monotonic()
    dev = set(archive.development(a.source)) if a.truth else set()
    JOB.update(a=a, dev=dev)
    st.init("test" if a.test else "train")
    keys = archive.ids(a.source)
    keys.sort(key=lambda k: -(a.source / (k + ".npz")).stat().st_size)
    paths(np.zeros((N, 10), np.float32), np.zeros((N, 10), np.float32))
    result = []
    existing = []
    with w.fork().Pool(a.jobs) as pool:
        for i, (v, q) in enumerate(pool.imap(one, keys, chunksize=1), 1):
            result.extend(v)
            existing.extend(q)
            if i % 100 == 0 or i == len(keys):
                print(
                    i, len(result), len(existing), round(time.monotonic() - t, 1), "s"
                )
    pd.DataFrame(result).to_parquet(a.save, index=False)
    d = pd.DataFrame(
        existing, columns="id ya slot movement inner focus broad wide hot upper".split()
    )
    d.to_parquet(a.save.with_suffix(".own.parquet"), index=False)


if __name__ == "__main__":
    main()
