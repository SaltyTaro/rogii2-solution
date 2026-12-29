"""Re-score final ZIPs on all 415 wells and check every test row before upload."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import wells as w


def compare(args):
    gt = w.truth().reset_index()
    gt["Usage"] = "Public"
    frame = w.roster(pd.Index(gt.id))
    for name in args.files:
        sub = pd.DataFrame(w.read_zip(name), columns=["id", "curves"])
        if set(gt.id) != set(sub.id):
            raise ValueError(f"{name} incomplete validation set")
        score = w.metric.score_per_well(gt, sub, "id", n_jobs=args.jobs)
        frame[name] = pd.Series(score)
        print(f"{name}  {frame[name].mean():.8f}/{w.mixed(frame[name], frame['mode']):.8f}", flush=True)
    w.report(frame, args.files[1:], args.files[0], True)
    frame.to_csv(args.save)


def check_cell(task, lateral=False):
    key, cell = task
    curves = w.parse(cell)
    if not curves:
        raise ValueError(f"Empty prediction for {key}")
    part_sizes = [len(a) for c in curves for a in c]
    bins = set()
    for c in curves:
        for a in c:
            y = a[:, 1]
            bins.update(range(int(y.min() // w.W), int(y.max() // w.W) + 1))
    row = key, len(curves), len(part_sizes), sum(part_sizes), sorted(bins)
    return (*row, *position_fingerprints(curves)) if lateral else row


def position_fingerprints(curves):
    """Protect all depth coordinates, curve boundaries and part endpoints."""
    points, lengths, owners = w.metric._flat(curves)
    ends = np.cumsum(lengths)
    starts = ends - lengths
    fixed = hashlib.sha256()
    for array in (lengths, owners, points[:, 1], points[starts, 0], points[ends - 1, 0]):
        fixed.update(np.ascontiguousarray(array))
    horizontal = hashlib.sha256(np.ascontiguousarray(points[:, 0]))
    return fixed.hexdigest(), horizontal.hexdigest()


def check_lateral(task):
    return check_cell(task, lateral=True)


def validate(args):
    ids = pd.read_csv(w.DATA / "sample_submission.csv", dtype=str).id
    if len(ids) != 1000 or not ids.is_unique:
        raise ValueError("Unexpected sample ID set")
    manifest = {}
    reference = None
    columns = ["id", "curves", "parts", "points", "windows"]
    if args.lateral:
        columns += ["fixed", "horizontal"]
    check = check_lateral if args.lateral else check_cell
    for name in args.files:
        path = w.zip_path(name, test=True)
        with w.fork().Pool(args.jobs) as pool:
            results = list(pool.imap_unordered(check, w.read_zip(name, True), chunksize=1))
        s = pd.DataFrame(results, columns=columns).set_index("id")
        if not s.index.is_unique or set(ids) != set(s.index):
            raise ValueError(f"{name} has missing, duplicated, or unknown IDs")
        s = s.reindex(ids)
        if reference is None:
            reference = s
        lost = {k: sorted(set(reference.windows[k]) - set(s.windows[k])) for k in ids}
        ratio = s.points / reference.points
        summary = dict(
            sha256=w.digest(path),
            bytes=path.stat().st_size,
            wells=len(s),
            max_curves=int(s.curves.max()),
            max_points=int(s.points.max()),
            points=int(s.points.sum()),
            empty=int((s.points == 0).sum()),
            windows_lost={k: v for k, v in lost.items() if v},
            point_retention_min=float(ratio.min()),
            point_retention_max=float(ratio.max()),
        )
        if args.lateral:
            if not s.fixed.equals(reference.fixed):
                raise ValueError(f"{name} changed depths, curve structure or part endpoints")
            summary["changed_wells"] = int((s.horizontal != reference.horizontal).sum())
            summary["lateral_only"] = True
        print(name, summary, flush=True)
        manifest[name] = summary
    Path(args.save).write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["compare", "validate"])
    p.add_argument("files", nargs="+")
    p.add_argument("--save", required=True)
    p.add_argument("--jobs", type=int, default=24)
    p.add_argument("--lateral", action="store_true", help="Require only interior x coordinates to change")
    a = p.parse_args()
    (compare if a.mode == "compare" else validate)(a)
