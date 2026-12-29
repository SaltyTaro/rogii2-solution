"""Combine independently fitted corrections, evaluate them or write a complete ZIP."""

import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

import bundle
import cardinality
import peak_apply
import polish
import project
import sector
import vertical
import wells as w


JOB = {}


def parse(spec):
    out = {
        "base": None,
        "peaks": None,
        "fusion": 0.0,
        "sector": None,
        "count": False,
        "y": None,
        "projection": None,
    }
    for item in spec.split("+"):
        if item in polish.OPTIONS:
            out["base"] = item
        elif item in sector.MODES:
            out["sector"] = item
        elif item in peak_apply.TESTS:
            out["peaks"] = item
        elif item in vertical.OPTIONS:
            out["y"] = item
        elif item in project.OPTIONS:
            out["projection"] = item
        elif item.startswith("f") and item[1:].isnumeric():
            out["fusion"] = int(item[1:]) / 100.0
        elif item == "count":
            out["count"] = item
        elif item in cardinality.OPTIONS:
            out["count"] = item
        else:
            raise ValueError(f"Unknown option {item}")
    if out["base"] is None or not 0 <= out["fusion"] <= 1:
        raise ValueError(spec)
    return out


def average(paths, key):
    value = None
    for path in paths:
        y = np.load(path / (key + ".npy")).astype(np.float32)
        if value is None:
            value = y
        else:
            value += y
    if value is None or not np.isfinite(value).all():
        raise ValueError(f"Invalid localization scores for {key}")
    return value / len(paths)


def candidates(key, curves):
    a = JOB["args"]
    root = a.root
    cfg = JOB["config"]
    tag = "test" if a.test else "validation"
    suffix = "t" if a.test else ""
    pts, sizes, sid = w.metric._flat(curves)
    lim = np.r_[0, np.cumsum(sizes)]
    path = root / ("test1" if a.test else "swap1") / key
    meta = np.load(path / "meta.npy")
    feat = np.load(path / "input.npy", mmap_mode="r")
    scores = average([root / ("loc" + str(i) + suffix) for i in a.local], key)
    if scores.shape[:2] != feat.shape[:2]:
        raise ValueError(key)
    peaks = {}
    for method in {q["peaks"] for q in cfg.values()} - {None}:
        data = SimpleNamespace(
            folder=root / ("peakstest" if a.test else "peaks"), pred=root / ("tip1" + suffix)
        )
        ix, d, p = peak_apply.inputs(key, data)
        allow = peak_apply.reliable(pts, lim, ix, key, a.test)
        after, _, _ = peak_apply.correct(pts, ix, d, p, method, allow)
        peaks[method] = ix, after[ix, 0] - pts[ix, 0]
    in_domain = not a.family_gate or (key in JOB["family"] and JOB["family"][key][3:].sum() > 0.5)
    use_model = (
        key in JOB["style"]
        and any(q["sector"] or q["count"] or q["projection"] for q in cfg.values())
        or key in JOB["family"]
        and any(q["count"] in cardinality.OPTIONS for q in cfg.values())
    )
    if use_model:
        model = sector.match(key, root / "group" / tag, [root / m for m in a.models])
        ids = sector.mapped(meta, model[0], model[1])
        geometry = model
        if a.geometry_models and in_domain:
            geometry = sector.match(key, root / "group" / tag, [root / m for m in a.geometry_models])
    fuse_path = root / ("fuse" + suffix) / key / "meta.npy"
    fuse = in_domain and any(q["fusion"] for q in cfg.values()) and fuse_path.is_file()
    if fuse:
        pick = np.load(fuse_path)
        extra = average([root / ("loc" + str(i) + suffix) for i in a.fused], key)
        if extra.shape != scores[pick].shape:
            raise ValueError("Incorrect sector array size")
    y_methods = {q["y"] for q in cfg.values()} - {None}
    ys = {}
    if y_methods:
        points, output = vertical.load(root, key, a.test, a.vertical)
        for method in y_methods:
            ys[method] = vertical.adjust(pts[:, 1], points, output, method)
    indices = {}
    cache = {}
    for spec, q in cfg.items():
        name = q["base"]
        weight = q["fusion"] if fuse else 0.0
        label = name, weight
        if label not in cache:
            if weight:
                mixed = scores.copy()
                mixed[pick] = scores[pick] * (1.0 - weight) + extra * weight
            else:
                mixed = scores
            cache[label] = polish.estimate(feat, mixed, name)
        field = cache[label]
        if in_domain and use_model and key in JOB["style"] and q["sector"]:
            field = sector.adjust(field, geometry, ids, q["sector"])
        all_slopes = name in ("follow", "fluid")
        if all_slopes not in indices:
            indices[all_slopes] = polish.index_rows(pts, lim, sid, meta, all_slopes)
        dest = sector.with_points(pts, indices[all_slopes], field)
        if q["peaks"]:
            ix, d = peaks[q["peaks"]]
            dest[ix, 0] = (dest[ix, 0] + d).round(2)
        if q["y"]:
            dest[:, 1] = ys[q["y"]]
        if in_domain and use_model and key in JOB["style"] and q["projection"]:
            dest = project.move(dest, indices[all_slopes], geometry, ids, q["projection"])
        c = bundle.split(dest, lim, sid, len(curves))
        if use_model and q["count"] == "count" and key in JOB["style"]:
            c = sector.redraw(c, model, "count", JOB["style"][key])
        elif use_model and q["count"] in cardinality.OPTIONS:
            c = cardinality.apply(
                c, model, q["count"], JOB["style"].get(key, 0.5), JOB["family"].get(key, np.zeros(5))
            )
        yield spec, c


def measure(key):
    labels = JOB["truth"]
    gt = w.metric._parse_curves(labels.at[key, "curves"], ValueError, "truth")
    zone = np.asarray(json.loads(labels.at[key, "zone"]))
    c = w.parse(JOB["pred"][key])
    row = {"id": key, "base": w.measure(gt, c, zone)}
    for spec, curves in candidates(key, c):
        row[spec] = w.measure(gt, curves, zone)
    return row


def write(row):
    key, cell = row
    [(_, c)] = candidates(key, w.parse(cell))
    return key, w.pack(c)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("root", type=Path)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--local", nargs="+", default=["1", "2"])
    parser.add_argument("--fused", nargs="+", default=["3"])
    parser.add_argument("--vertical", nargs="+", default=["y"])
    parser.add_argument("--models", nargs="+")
    parser.add_argument(
        "--geometry-models",
        nargs="+",
        help="Keep the original sector count decisions when comparing geometry models",
    )
    parser.add_argument("--sector", type=Path, required=True)
    parser.add_argument("--family", type=Path)
    parser.add_argument(
        "--family-gate", action="store_true", help="Limit sector geometry corrections to recognized formats"
    )
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--jobs", type=int, default=24)
    parser.add_argument("--save", type=Path, required=True)
    a = parser.parse_args()
    if a.test and not a.write:
        parser.error("Test predictions can only be written to disk")
    tag = "test" if a.test else "validation"
    if not a.models:
        a.models = ["jointTEST" if a.test else "jointVAL"] + [tag + q for q in ("reflect", "reverse", "both")]
    sector_table = pd.read_csv(a.sector, dtype={"id": str})
    style = sector_table[(sector_table.tag == tag) & (sector_table.windows >= 4)].set_index("id").p8
    start = time.time()
    JOB.update(config={name: parse(name) for name in a.methods}, args=a, style=style.to_dict())
    JOB["family"] = {}
    if a.family_gate or any(q["count"] in cardinality.OPTIONS for q in JOB["config"].values()):
        family = pd.read_csv(a.family or a.sector.with_name("family.csv"), dtype={"id": str})
        JOB["family"] = {
            k: g
            for k, g in zip(
                family[family.tag == tag].id,
                family.loc[family.tag == tag, ["p4", "p5", "p6", "p7", "p8"]].to_numpy(),
            )
        }
    if any(q["y"] for q in JOB["config"].values()):
        vertical.constrain(np.arange(4.0), np.array([1, 2], np.int32), np.zeros(2))
    if a.write:
        if len(a.methods) != 1:
            parser.error("Choose one method for the submission")
        with w.fork().Pool(a.jobs) as pool:
            w.dump_zip(pool.imap(write, w.read_zip(a.name, a.test), chunksize=1), a.save)
    else:
        truth = w.truth()
        frame = w.roster(truth.index)
        if not a.all:
            frame = frame[~frame.reserved]
        pred = {k: v for k, v in w.read_zip(a.name) if k in frame.index}
        JOB.update(truth=truth, pred=pred)
        keys = sorted(frame.index, key=lambda k: -len(pred[k]))
        print(f"Scoring {len(keys)} wells in {time.time() - start:.1f}s", flush=True)
        with w.fork().Pool(a.jobs) as pool:
            raw = pool.map(measure, keys, chunksize=1)
        scores = frame.join(pd.DataFrame(raw).set_index("id"))
        scores.to_csv(a.save)
        w.report(scores, a.methods, bootstrap=a.all)
    print(f"Saved {a.save} in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
