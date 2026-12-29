"""Compare sector count corrections, using evidence from the entire scan."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import joint
import sector
import wells as w


OPTIONS = {
    "add8": {"add"},
    "drop7": {"seven"},
    "drop9": {"nine"},
    "drop5": {"five"},
    "limit": {"add", "nine", "seven"},
    "reduce": {"add", "nine", "five"},
    "consensus": {"add", "nine", "five", "seven"},
    "relaxed": {"add", "nine", "five", "broad"},
}


def missing(a, i, y0, center):
    # Add a line only when the image model sees a distinct, consistent stroke
    # across the four views and there is no long gap in the evidence.
    seen = a["visible"][i]
    s = a["extra"][i]
    support = (seen > 0.4) & (a["spread"][i] < 7.0)
    reliable = np.flatnonzero(support)
    if len(reliable) < joint.H * 0.63 or np.diff(reliable).max() > 25:
        return None
    prior = a["prior"][i]
    if np.max((np.abs(prior - s) < 1.0).sum(-1) / np.maximum(1, np.isfinite(prior).sum(-1))) > 0.93:
        return None
    start, stop = reliable[0], reliable[-1] + 1
    path = center[i] + s
    y = np.arange(len(s)) * joint.STEP + joint.STEP // 2 + y0
    return np.column_stack((path.round(2), y))[start:stop]


def edits(model, op, style8, family):
    slots, ya, _, valid, _, _, (_, _, _, center, _), a = model
    flags = OPTIONS[op]
    count = a["count"]
    n = (slots >= 0).sum(-1)
    # Demand evidence both from the scan as a whole and from the window.
    confidence = count.mean(0)
    vote7 = np.mean(n == 7)
    sector7 = style8 < 0.5 and confidence[7] > 0.50 and vote7 >= 0.10 and len(ya) >= 10
    if "broad" in flags:
        sector7 = style8 < 0.5 and confidence[7] > 0.45 and len(ya) >= 10
    small = family[0] + family[1] > 0.65 and confidence[5] > 0.6
    limit = 5 if family[1] > 0.6 else 6
    for i, k in enumerate(n):
        requested = k
        if "five" in flags and small and k > limit and count[i, 5] > 0.5:
            requested = limit
        if "nine" in flags and k == 9 and count[i, 7:9].sum() > 0.7:
            requested = 8
        if ("seven" in flags or "broad" in flags) and sector7 and k == 8 and count[i, 7] > 0.40:
            requested = 7
        if requested < k:
            # When a channel has no counterpart in the image it gets low
            # visibility across all views. Retain channels with support.
            quality = 0.6 * a["support"][i, :k] + 0.4 * a["agreement"][i, :k]
            for j in quality.argsort()[: k - requested]:
                if quality[j] > 0.76 or valid[i, j].mean() < 0.58:
                    continue
                yield i, requested, slots[i, j], None
        # The binary 7/8 model has no smaller class. Reject proposals outside
        # its domain unless the independent five-class model supports eight.
        if (
            "add" in flags
            and k == 7
            and style8 > 0.65
            and family[4] > 0.65
            and confidence[8] > 0.5
            and count[i, 8] > 0.45
        ):
            if a["visible"][i].mean() < 0.55:
                continue
            line = missing(a, i, ya[i], center)
            if line is not None:
                yield i, 8, -1, line


def apply(curves, model, op, style8, family):
    extras = []
    remove = [set() for _ in curves]
    for i, _, slot, line in edits(model, op, style8, family):
        if slot < 0:
            extras.append((model[-1]["visible"][i].mean(), [line]))
        else:
            remove[slot].add(model[1][i] // w.W)
    new = [line for _, line in sorted(extras, key=lambda r: -r[0])]
    return sector.rebuild(curves, remove, [[] for _ in curves], new)


JOB = {}


def audit(key):
    args, modes, style, family = JOB["args"], JOB["mode"], JOB["style"], JOB["family"]
    model = sector.match(key, args.root / "group" / JOB["tag"], [args.root / p for p in args.models])
    records = []
    for i, desired, slot, line in edits(
        model, args.operation, style.get(key, 0.5), family.loc[key].to_numpy()
    ):
        name = "new" if slot < 0 else f"limit{desired}"
        records.append((key, modes[key], name, i, len(model[0]), slot))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tables", type=Path)
    parser.add_argument("--operation", default="consensus", choices=list(OPTIONS))
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--jobs", type=int, default=18)
    parser.add_argument("--save", required=True, type=Path)
    a = parser.parse_args()
    tag = "test" if a.test else "validation"
    if not a.models:
        a.models = ["jointTEST" if a.test else "jointVAL"] + [tag + v for v in ("reflect", "reverse", "both")]
    family = pd.read_csv(a.tables / "family.csv", dtype={"id": str})
    family = family[family.tag == tag].set_index("id")[["p4", "p5", "p6", "p7", "p8"]]
    style = pd.read_csv(a.tables / "sector.csv", dtype={"id": str})
    style = style[(style.tag == tag) & (style.windows >= 4)].set_index("id").p8.to_dict()
    if a.test:
        modes = pd.read_csv(w.DATA / "test_modes.csv", dtype=str).set_index("id")["mode"]
    else:
        group = w.roster(family.index)
        modes = group[~group.reserved]["mode"]
    JOB.update(tag=tag, args=a, mode=modes.to_dict(), style=style, family=family)
    keys = sorted(set(modes.index) & set(family.index))
    with w.fork().Pool(a.jobs) as pool:
        out = pool.map(audit, keys, chunksize=1)
    results = pd.DataFrame(
        [r for z in out for r in z], columns="id mode operation index windows slot".split()
    )
    print(f"Changes in {results.id.nunique()} of {len(keys)} wells with close curves")
    print(results.groupby(["operation", "mode"]).agg({"id": ["size", "nunique"]}).to_string())
    results.to_csv(a.save, index=False)


if __name__ == "__main__":
    main()
