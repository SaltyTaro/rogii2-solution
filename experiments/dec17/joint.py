"""Align the paths from an image strip to the submitted curves in a window."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import convolve1d, gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, logsumexp, softmax

import bundle
from groups import N, H, STEP
import wells as w


WIDTH = 48
XX = np.arange(WIDTH, dtype=np.float32) * 2.0 - WIDTH + 0.5
JOB = {}


def load(key, group, model):
    with np.load(group / (key + ".npz")) as z:
        prior, slots, center, info = z["prior"], z["slots"], z["center"], z["info"]
    with np.load(model / (key + ".npz")) as z:
        logits = z["raw"].astype(np.float32)
        count = z["count"]
    if not np.isfinite(logits).all() or not np.isfinite(count).all():
        raise ValueError(key)
    if prior.shape != logits.shape[:-1] or len(prior) != len(count):
        raise ValueError(key)
    seen = expit(logsumexp(logits, -1) - np.float32(np.log(WIDTH)))
    prob = softmax(logits, -1)
    return prior, slots, center, info, seen, prob, count


def decode(prob):
    # Probability of landing within four pixels of the annotation.
    risk = convolve1d(prob, [0.03, 0.50, 0.97, 1.0, 0.97, 0.50, 0.03], axis=-1, mode="constant")
    risk = gaussian_filter1d(risk, 0.52, axis=-1)
    best = risk.argmax(-1)
    idx = best.clip(1, WIDTH - 2)[..., None] + np.array([-1, 0, 1])
    left, mid, right = np.moveaxis(np.take_along_axis(risk, idx, -1), -1, 0)
    adjust = ((right - left) / np.maximum(2 * mid - left - right, 1e-6)).clip(-1.0, 1.0)
    return XX[best] + adjust, mid


def align(prior, coord, seen):
    # One assignment for the whole window, without switching identities at crossings.
    delta = np.nan_to_num(prior[:, :, None, :] - coord[:, None, :, :], nan=100.0) ** 2
    score = (0.7 * np.exp(delta * (-1.0 / 32)) + 0.3 * np.exp(delta * (-1.0 / 260))) * seen[:, None, :, :]
    score = score.sum(-1) / np.maximum(np.isfinite(prior).sum(-1)[..., None], 1)
    col = np.array([linear_sum_assignment(-block)[1] for block in score])
    row = np.arange(len(prior))[:, None]
    return row, col, score[row, np.arange(N), col]


def gt_profiles(key, sol, center, info):
    gt = w.metric._parse_curves(sol.at[key, "curves"], ValueError, key)
    x = bundle.info(gt)[-1]
    truth = []
    for c, (ya, *_) in zip(center, info):
        start = int(ya) + STEP // 2
        stop = min(start + w.W, x.shape[1])
        y = np.full((len(x), H), np.nan, np.float32)
        r = x[:, start:stop:STEP]
        y[:, : r.shape[1]] = r
        y -= c[None, :]
        y[~np.isfinite(y)] = np.nan
        truth.append(y[(np.abs(y) < 90.0).sum(1) > 0.35 * H])
    return truth


def matching(x, y):
    if not len(x) or not len(y):
        return 0.0
    d = np.abs(x[:, None, :] - y[None, :, :])
    valid = np.isfinite(x).sum(-1)[:, None] + np.isfinite(y).sum(-1)[None, :]
    score = 2 * (d <= 4.0).sum(2) / np.maximum(1, valid)
    return score[linear_sum_assignment(-score)].sum() / max(len(x), len(y))


def diagnose(key):
    group, model = JOB["args"].group, JOB["args"].model
    prior, s, center, info, seen, prob, count = load(key, group, model)
    truth = gt_profiles(key, JOB["gt"], center, info)
    coord, quality = decode(prob)
    row, col, agree = align(prior, coord, seen)
    shift = coord[row, col] - prior
    use = np.nan_to_num(shift).clip(-12.0, 12.0)
    aligned = prior + use * (seen[row, col] > 0.25)
    keep = seen.mean(-1)
    coord[seen < 0.22] = np.nan
    data = []
    for i, y in enumerate(truth):
        n = (s[i] >= 0).sum()
        selected = np.argsort(-keep[i])
        a = matching(prior[i, :n], y)
        joint = matching(coord[i, selected[:n]], y)
        estimated = matching(coord[i, selected[: count[i].argmax()]], y)
        oracle_n = matching(coord[i, selected[: len(y)]], y)
        aligned_all = matching(aligned[i, :n], y)
        blend = matching(0.5 * (aligned[i, :n] + prior[i, :n]), y)
        data.append(
            (
                key,
                i,
                n,
                len(y),
                count[i, 7],
                count[i, 8],
                count[i].argmax(),
                keep[i, selected[7]],
                a,
                joint,
                estimated,
                oracle_n,
                aligned_all,
                blend,
            )
        )
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--save", type=Path, required=True)
    a = parser.parse_args()
    gt = w.truth()
    r = w.roster(gt.index)
    keys = [k for k in r[~r.reserved].index if (a.group / (k + ".npz")).exists()]
    JOB.update(args=a, gt=gt)
    with w.fork().Pool(a.jobs) as pool:
        parts = pool.map(diagnose, keys, chunksize=1)
    data = pd.DataFrame(
        [v for group in parts for v in group],
        columns="id index n truth p7 p8 predicted c8 prior joint estimated oracle_n aligned blend".split(),
    )
    data.to_csv(a.save, index=False)
    print("Approximate horizontal agreement on the development set")
    print(data.groupby("n").mean(numeric_only=True).round(3).to_string())
    print(pd.crosstab(data.truth, data.predicted))
    print(data.groupby("truth").mean(numeric_only=True).round(3).to_string())
    print(data.mean(numeric_only=True).round(4))


if __name__ == "__main__":
    main()
