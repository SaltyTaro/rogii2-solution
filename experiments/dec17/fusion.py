"""Combine a trajectory's colour and map profile with independent sector traces."""

import argparse
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import convolve1d

import groups
import joint
import sector
import strips as st
import wells as w


JOB = {}


def sample(z, grid):
    u = (grid - joint.XX[0]) * 0.5
    left = np.floor(u).astype(np.int32).clip(0, joint.WIDTH - 2)
    x = (u - left).clip(0.0, 1.0)
    return np.take_along_axis(z, left, 2) * (1.0 - x) + np.take_along_axis(z, left + 1, 2) * x


def make(key, paths, strip, models, reference=None):
    data = paths / key
    meta = np.load(data / "meta.npy")
    pred = []
    for model in models:
        prior, s, center, info, seen, prob, count = joint.load(key, strip, model)
        if not pred:
            out = sector.mapped(meta, s, info[:, 0].astype(int))
            use = ((s >= 0).sum(1) >= 6) & (count[:, 7:9].sum(1) > 0.4)
            active = (s >= 0) & use[:, None]
            if reference is not None:
                ref_path = reference / key / "meta.npy"
                if not ref_path.exists():
                    return None
                selected = np.load(ref_path)
                active = np.isin(out, selected)
                if not np.array_equal(selected, out[active]):
                    raise ValueError("Fusion profile indices are inconsistent")
            ids = out[active]
            if not len(ids):
                return None
            rows = np.nonzero(active)[0]
            a = prior[active]
            grid = np.nan_to_num(a).round()[..., None] + np.arange(
                -st.RADIUS, st.RADIUS + 1, dtype=np.float32
            )
            raw = np.load(strip / (key + ".npy"), mmap_mode="r")
            rgb = raw[
                rows[:, None, None],
                np.arange(joint.H)[None, :, None],
                (grid + groups.HALF).astype(np.int32).clip(0, groups.WD - 1),
            ]
            features = np.load(data / "input.npy", mmap_mode="r")[ids]
            assert np.all((features[:, :, 0] > 0) == np.isfinite(a))
        coord, quality = joint.decode(prob)
        r, c, sim = joint.align(prior, coord, seen)
        chosen = prob[r, c][active]
        weight = seen[r, c][active]
        mass = sample(chosen, grid)
        wide = sample(convolve1d(chosen, [0.5, 1.0, 1.0, 1.0, 0.5], axis=-1, mode="constant"), grid)
        density = sample((prob * seen[..., None]).sum(1)[rows], grid)
        loc = coord[r, c][active][..., None]
        good = sim[active][:, None, None]
        vis = weight[..., None]
        aligned = np.exp(-0.5 * ((grid - loc) / 2.5) ** 2)
        extra = np.concatenate(
            (
                mass * 1.75,
                wide,
                mass * vis * 1.75,
                aligned * good,
                density * 0.65,
                np.broadcast_to(vis, mass.shape),
                np.broadcast_to(good, mass.shape),
            ),
            axis=-1,
        )
        pred.append(extra.astype(np.float32))
    joint_features = (np.mean(pred, 0) * 255.0).clip(0, 255).astype(np.uint8)
    extras = np.concatenate((np.moveaxis(rgb, -1, 2).reshape(len(ids), joint.H, -1), joint_features), axis=-1)
    extras[~np.isfinite(a)] = 0
    return ids, np.concatenate((features, extras), axis=-1)


def process(key):
    a = JOB["args"]
    q = make(key, a.paths, a.group, a.models, a.reference)
    if q is None:
        return 0
    ids, x = q
    folder = a.dest / key
    folder.mkdir(parents=True, exist_ok=True)
    if not a.test:
        np.save(folder / "distance.npy", np.load(a.paths / key / "distance.npy")[ids])
    np.save(folder / "input.npy", x)
    np.save(folder / "meta.npy", ids)
    return len(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path)
    parser.add_argument("group", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--reference", type=Path, help="Match the row ordering of a previous fusion model")
    parser.add_argument("--jobs", type=int, default=14)
    a = parser.parse_args()
    start = time.time()
    keys = sorted(p.stem for p in a.group.glob("*.npz"))
    JOB.update(args=a)
    with w.fork().Pool(a.jobs) as pool:
        result = pool.map(process, keys, chunksize=1)
    print(
        f"Wrote {sum(result)} sector profiles in {np.count_nonzero(result)} wells, {time.time() - start:.1f}s"
    )


if __name__ == "__main__":
    main()
