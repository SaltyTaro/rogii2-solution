"""Attach a single supported transfer between scale borders to the corresponding pen."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import screen
import scale_value


# Confidence, more restrictive geometry, strength of the second row estimate.
SETTINGS = {
    "sure": (0.65, 1, 0.0),
    "clear": (0.57, 1, 0.0),
    "solid": (0.50, 1, 0.0),
    "loose": (0.44, 1, 0.0),
    "mixed": (0.51, 0, 0.0),
    "refine": (0.51, 0, 0.40),
    "keep": (0.57, 0, 0.40),
    "sparse": (0.56, 2, 0.32),
    "extend": (0.46, 0, 0.32),
    "color_safe": (0.61, 1, 0.32),
    "color": (0.53, 1, 0.32),
    "color_wide": (0.46, 1, 0.32),
    "color_mixed": (0.515, 0, 0.32),
    "color_page": (0.49, 1, 0.32),
    "color_match": (0.48, 1, 0.32),
    "color_blend": (0.49, 1, 0.32),
    "color_dry": (0.49, 1, 0.0),
}


def filter_rows(d, setting):
    threshold, level, amount = SETTINGS[setting]
    keep = d.solid & (d.prob >= threshold)
    if level:
        keep &= (
            (d.n_dist < 6.0)
            & (d.u_outer < 0.28)
            & (d.risk < 0.25)
            & (d.linep > 0.68)
            & (d.u_inside > 0.91)
        )
        keep &= (d.joint > 0.31) | (d.fresh > 0.40)
    if level == 2:
        keep &= (
            (d.u_length > 720)
            & (d.u_span > 205)
            & (d.n_dist < 4.5)
            & (d.risk < 0.20)
            & (d.pc > 0.77)
        )
    if setting.startswith("color"):
        keep &= d["mode"] >= 2
    if setting == "color_page":
        keep &= (d.page > 0) | (d.prevlink < 240.0)
    if setting == "color_match":
        keep &= (d.fresh > 0.16) | (d.prob > 0.66)
    if setting in ("color_blend", "color_dry"):
        keep &= (d.page > 0) | (d.prevlink < 240.0) | (d.prob > 0.60) | (d.fresh > 0.32)
    t = d.loc[keep].copy()
    s = amount * np.clip(t.fresh * 3.0, 0.0, 1.0)
    t.yl += s * np.clip(t.freshLshift, -3.8, 3.8)
    t.yr += s * np.clip(t.freshRshift, -3.8, 3.8)
    t["y"] = (t.yl + t.yr) * 0.5
    t["quality"] = t.prob + 0.075 * t.joint + 0.045 * t.fresh - 0.009 * t.n_dist
    return t[
        (np.minimum(t.yl, t.yr) >= t.ya + 0.9)
        & (np.maximum(t.yl, t.yr) <= t.ya + 1598.0)
    ]


def plan(d):
    # All proposed transfers of the same pen between changes of scale are
    # mutually exclusive within a narrow row. Several pens can also propose
    # an explanation for the same observed ink. Give it to at most one.
    out = {}
    for key, q in d.sort_values("quality", ascending=False, kind="stable").groupby(
        "id"
    ):
        chosen = {}
        for t in q.itertuples():
            prev = chosen.setdefault(t.ya, [])
            if any(
                abs(t.y - y) < 6.8
                and (
                    t.slot == i
                    or min(t.r, r) - max(t.l, left_x)
                    > 0.51 * min(t.r - t.l, r - left_x)
                )
                for y, left_x, r, i, p in prev
            ):
                continue
            prev.append((t.y, t.l, t.r, t.slot, scale_value.line(t.l, t.r, t.yl, t.yr)))
        out[key] = [
            (i, p)
            for ya in sorted(chosen)
            for _, _, _, i, p in sorted(chosen[ya], key=lambda x: x[0])
        ]
    return out


def read(a, key, curves):
    return {name: rows.get(key, []) for name, rows in a.plans.items()}


def apply(curves, inputs, name):
    if not inputs[name]:
        return curves, 0
    updated = [list(c) for c in curves]
    touched = set()
    for slot, line in inputs[name]:
        updated[slot].append(line)
        touched.add(slot)
    for i in touched:
        updated[i].sort(key=lambda p: p[0, 1])
    return updated, len(inputs[name])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.add_argument("table", type=Path)
    p.set_defaults(variants=list(SETTINGS))
    a = p.parse_args()
    d = pd.read_parquet(a.table)
    a.plans = {name: plan(filter_rows(d, name)) for name in a.variants}
    screen.execute(a, read, apply)
