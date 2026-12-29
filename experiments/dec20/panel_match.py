"""Compare interval-level count predictions with a set of traced pens.

Evaluate spatial support in three neighbourhoods at the same depths as the
image model. A candidate can share ink with other pens. The residual subtracts
the occupancy of all the other pens present in the current reconstruction.
"""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from numba import njit

import agreement
import archive
import track_data
import wells as w
from read_panels import H, W, marked

JOB = {}
KEYS = ["id", "ya", "region"]
IDS = KEYS + ["view", "slot"]
FIELDS = tuple(
    "valid fraction support available free strong faint isolated many need unique left".split()
)
WINDOWS = (2, 5, 11)


def positions(grid, ya, slots):
    v = grid[slots, ya // 8 : ya // 8 + 2 * H]
    if v.shape[1] < 2 * H:
        v = np.pad(v, ((0, 0), (0, H * 2 - v.shape[1])), constant_values=-1.0e4)
    return v


@njit(cache=True)
def local(x, own, left_x, r, density):
    # One row of density comprises four depths. Densities are counts per row.
    n = len(x)
    u = np.full(x.shape, -1, np.int16)
    counts = np.zeros(n, np.int32)
    votes = np.zeros((H // 2, W // 2), np.float32)
    visible = 0
    whole = 0
    volume = 0
    ok = np.zeros(n, np.bool_)
    for i in range(n):
        present = 0
        for j in range(2 * H):
            v = x[i, j]
            if v <= -1000.0:
                continue
            present += 1
            if v < left_x - 9 or v > r + 9:
                continue
            counts[i] += 1
            u[i, j] = min(
                W // 2 - 1, max(0, int((v - left_x) * (W // 2) / (r - left_x)))
            )
        ok[i] = counts[i] >= 5 and counts[i] >= 0.6 * present
        if not ok[i] or not own[i]:
            continue
        if counts[i] >= 10:
            visible += 1
        if counts[i] > 94:
            whole += 1
        volume += counts[i]
        for j in range(2 * H):
            if u[i, j] >= 0:
                votes[j // 4, u[i, j]] += 0.25
    m = len(FIELDS)
    out = np.zeros((n, m * len(WINDOWS) + 3), np.float32)
    for i in range(n):
        out[i, -3] = visible
        out[i, -2] = whole
        out[i, -1] = volume / (2 * H)
        for k, radius in enumerate(WINDOWS):
            f = out[i, k * m : (k + 1) * m]
            for j in range(2 * H):
                index = u[i, j]
                if index < 0:
                    continue
                a = max(0, index - radius)
                b = min(index + radius + 1, W // 2)
                y = j // 4
                this = 0.0
                for h in range(y * 4, y * 4 + 4):
                    if a <= u[i, h] < b:
                        this += 0.25
                existing = np.sum(votes[y, a:b])
                if ok[i] and own[i]:
                    existing = max(0.0, existing - this)
                density_here = np.sum(density[y, a:b])
                needed = (density_here - existing) / this
                f[2] += density_here
                f[3] += max(-1.0, min(2.0, needed))
                f[4] += max(0.0, min(1.0, needed))
                f[5] += needed > 0.66
                f[6] += needed < 0.25
                f[7] += existing < 0.08
                f[8] += existing > 1.56
                f[9] += max(0.0, min(1.0, density_here / this))
                f[10] += existing < 0.08 and needed > 0.58
                f[11] += existing < 0.08 and needed < 0.25
            f[0] = ok[i]
            f[1] = counts[i] / (2 * H)
            f[2:] /= max(1, counts[i])
    return out


def fields(key):
    c = JOB["a"]
    g = JOB["by_id"][key].reset_index(drop=True)
    own = g.view == 0
    height = int(g.height.max())
    grids = {}
    for source in g.view.unique():
        root = c.source if source == 0 else c.views / agreement.VIEWS[source - 1]
        curves = archive.load(root, key, allow_empty=False)
        grids[source] = track_data.chart(curves, height)
    rows = np.empty((len(g), len(WINDOWS) * len(FIELDS) + 3), np.float32)
    extra = []
    compare = key in JOB["dev"]
    if compare:
        true = archive.load(c.truth, key, True)[0]
        truth = track_data.chart(true, height)
    array = JOB["maps"]
    for idx in g.groupby("tile", sort=False).indices.values():
        first = g.iloc[idx[0]]
        v = g.iloc[idx]
        ya = int(first.ya)
        points = np.empty((len(v), H * 2), np.float32)
        for u, indices in v.groupby("view", sort=False).indices.items():
            points[indices] = positions(grids[u], ya, v.slot.to_numpy()[indices])
        rows[idx] = local(
            points,
            own.values[idx],
            first.l,
            first.r,
            array[first.tile].astype(np.float32),
        )
        if compare:
            val = marked(truth, ya, first.l, first.r)
            counts = (val >= 0).sum(1)
            extra.append(
                (
                    first.tile,
                    (counts >= 10).sum(),
                    (counts > 94).sum(),
                    counts.sum() / (H * 2),
                )
            )
    names = [f"area{r}_{f}" for r in WINDOWS for f in FIELDS] + [
        "current",
        "steady",
        "amount",
    ]
    df = pd.concat([g[IDS + ["tile"]], pd.DataFrame(rows, columns=names)], axis=1)
    return df, extra


def presentation(m):
    m = m.copy()
    for prefix, value in [("v", "current"), ("n", "steady")]:
        prob = m[[prefix + str(j) for j in range(10)]].values
        num = m[value].values.astype(int)
        sid = np.arange(10)
        m[prefix + "mean"] = prob @ sid
        m[prefix + "best"] = np.argmax(prob, axis=1)
        m[prefix + "peak"] = np.max(prob, axis=1)
        m[prefix + "here"] = (prob * (sid == num[:, None])).sum(1)
        m[prefix + "lower"] = (prob * (sid < num[:, None])).sum(1)
        m[prefix + "higher"] = (prob * (sid > num[:, None])).sum(1)
    deltas = m.groupby(["id", "region"])[["vmean", "nmean", "expected"]].transform(
        "median"
    )
    return pd.concat([m, deltas.add_suffix("_baseline")], axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["source", "views", "features", "pred", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--truth", type=Path)
    p.add_argument("--jobs", type=int, default=16)
    a = p.parse_args()
    t = time.monotonic()
    d = pd.read_parquet(a.features, columns=IDS + ["height"])
    m = pd.read_parquet(a.pred.with_suffix(".parquet")).reset_index(drop=True)
    m["tile"] = np.arange(len(m))
    x = d.merge(m[KEYS + ["l", "r", "tile"]], on=KEYS, validate="m:1")
    groups = dict(list(x.groupby("id", sort=True)))
    dev = set(archive.development(a.source)) if a.truth else set()
    JOB.update(
        a=a,
        by_id=groups,
        dev=dev,
        maps=np.load(a.pred.with_suffix(".npy"), mmap_mode="r"),
    )
    local(
        np.zeros((1, H * 2), np.float32),
        np.ones(1, bool),
        0.0,
        500.0,
        np.zeros((H // 2, W // 2), np.float32),
    )
    with w.fork().Pool(a.jobs) as pool:
        raw = pool.map(
            fields, sorted(groups, key=lambda k: -len(groups[k])), chunksize=1
        )
    y = pd.concat([q for q, _ in raw], ignore_index=True)
    panels = y[["tile", "current", "steady", "amount"]].drop_duplicates("tile")
    r = presentation(panels.merge(m, on="tile", validate="1:1"))
    z = y.merge(
        r.drop(
            columns=KEYS
            + [
                "index",
                "l",
                "r",
                "top",
                "bot",
                "p0",
                "p1",
                "current",
                "steady",
                "amount",
            ]
        ),
        on="tile",
        validate="m:1",
    )
    z.to_parquet(a.out, index=False)
    if a.truth:
        lab = pd.DataFrame(
            [v for _, labels in raw for v in labels],
            columns=["tile", "actual", "full", "real"],
        )
        r = r.merge(lab, on="tile", validate="1:1")
        print(
            r.groupby("mode")
            .apply(
                lambda v: pd.Series(
                    {
                        "n": len(v),
                        "visible": (v.current == v.actual).mean(),
                        "vnet": (v.vbest == v.actual).mean(),
                        "steady": (v.steady == v.full).mean(),
                        "nnet": (v.nbest == v.full).mean(),
                        "mae": abs(v.amount - v.real).mean(),
                        "error": abs(v.expected - v.real).mean(),
                    }
                ),
                include_groups=False,
            )
            .round(4)
        )
        r.to_parquet(a.out.with_suffix(".dev.parquet"), index=False)
    print(
        len(r),
        "panels",
        len(z),
        "curves",
        z.id.nunique(),
        "wells",
        round(time.monotonic() - t, 1),
        "s",
    )


if __name__ == "__main__":
    main()
