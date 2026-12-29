"""Use the well's own paint colours for logs with seven or eight distinct inks."""

from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn

import dense
import groupnet as net
import groups
import pen_net


def codebook(hist):
    """First reserve the black, red, blue, green and yellow channels when present."""
    rgb = dense.palette().astype(float) / 255.0
    score = hist * np.ptp(rgb, axis=1) ** 1.4
    score[0] = max(1, hist[0])
    # Other shades near the background often come from antialiasing.
    top = [int(k) for k in np.argsort(-score) if score[k] > 0.011 * score.sum()][:8]
    names = [0, 100, 4, 20, 120]
    preferred = [k for k in names if k in top]
    order = preferred + sorted(set(top) - set(preferred))
    lut = np.full(125, 8, np.uint8)
    for i, k in enumerate(order):
        lut[k] = i
    return lut


@njit(cache=True)
def signature(image, y):
    """Count pixels in the image within a few pixels of the labelled trace."""
    n, channels, depth = y.shape
    scores = np.zeros((channels, 8), np.float64)
    weight = np.zeros(channels)
    for i in range(n):
        for j in range(channels):
            for t in range(depth):
                v = y[i, j, t]
                if not np.isfinite(v) or abs(v) > groups.HALF - 5:
                    continue
                d = 6.0
                for k in range(channels):
                    if k != j and np.isfinite(y[i, k, t]):
                        d = min(d, abs(y[i, k, t] - v))
                w = 0.01 + (d / 6.0) ** 2
                q = v + groups.HALF
                h = np.zeros(8)
                for x in range(int(q) - 3, int(q) + 5):
                    color = image[i, t, x, 1]
                    if color < 8:
                        h[color] = max(h[color], np.exp(-0.5 * ((x - q) / 1.5) ** 2))
                scores[j] += w * h
                weight[j] += w
        # All windows contribute to one assignment.
    return scores / np.maximum(1.0, weight[:, None])


def data(folder, limit):
    xs, ys, blocks, ids = [], [], [], set()
    n = 0
    for p in sorted(Path(folder).glob("*.npz"))[:limit]:
        with np.load(p) as z:
            if str(z["tag"]) not in [f"b{i:02d}" for i in range(1, 12)]:
                raise ValueError("Unexpected training batch")
            if pen_net.purity(z["hist"]) >= 0.91:
                continue
            table = codebook(z["hist"])
            image = table[np.load(p.with_suffix(".npy"))]
            slots, labels = z["slots"], z["labels"]
        for group in np.unique(slots, axis=0):
            active = group >= 0
            if active.sum() not in (7, 8):
                continue
            ix = np.flatnonzero((slots == group).all(1))
            if len(ix) < 3:
                continue
            x = image[ix]
            target = labels[ix][:, active]
            match = signature(x, target)
            # If an eighth line is invisible the remaining output channel
            # is allowed to infer it from the others.
            channel = linear_sum_assignment(-match)[1]
            y = np.full_like(labels[ix], np.nan)
            y[:, channel] = target
            xs.append(x)
            ys.append(y)
            ids.add(p.stem)
            blocks.append(np.arange(n, n + len(ix)))
            n += len(ix)
    return (
        torch.from_numpy(np.concatenate(xs)),
        torch.from_numpy(np.concatenate(ys)),
        blocks,
        sorted(ids),
    )


class Model(net.Net):
    def __init__(self, width):
        super().__init__(width, True)
        self.register_buffer("lookup", torch.eye(9)[:, :8])
        self.inp = nn.Sequential(net.layer(32, width), net.layer(width, width))

    def forward(self, x, style=None):
        b, h = x.shape[:2]
        m = self.lookup[x.long()].reshape(b, h, net.WIDTH, 32).permute(0, 3, 1, 2)
        e0 = self.inp(m)
        e1 = self.d1(e0)
        e2 = self.d2(e1)
        e3 = self.d3(e2)
        v = self.u0(self.u1(self.u2(e3, e2), e1), e0)
        return self.head(v), self.count(e3)
