"""Window-disjoint slot packing: the 300-curve cap without losing curves (audit 2026-12-01; run on the VM).

The metric scores every 1,600-row window on its own. In a window a submitted curve is the union of its runs of
>= 50 px (MIN_LEN) there, whatever physical curve each part traces, and parts joined by null are never connected.
So two curves that are never both present in the same window can share ONE submitted curve (one slot) and every
window's score stays exactly the same. The cap of 300 curves per well is then a cap of 300 pieces per WINDOW.
Our stages write one slot per pool curve that keeps a piece, per added piece, per switched block..., so a physical
curve traced by different sources in different windows uses up to 10 slots, and wells with many curves hit the cap:
the selector keeps "the 300 curves with the most vertices" (selector.cap_cells), set-aware / r1 drop additions,
r7 reverts blocks or the whole well, r8 reverts adds (p14e logs: b12 531 + 157 adds capped, 1,488 blocks reverted,
11 wells fell back; test 740 + 336, 2,490, 22).

  pack(curves)                          curves = list of curves, a curve = list of (n, 2) parts -> same format, fewer slots
  python experiments/slotpack.py selector POOL-cnn     b12: the deployed selector rule from its cached OOF, written
                                                       (a) with cap_cells (as now) and (b) uncapped + packed
  python experiments/slotpack.py check NAME [NAME..]   b12 evals: pack and score; the score must not change
  python experiments/slotpack.py count PATH [..]       slots before / after packing for any submission file
"""
import json
import os
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
DATA = os.environ.get("ROGII_DATA", "/data/rogii")
sys.path.insert(0, DATA)
import metric as M  # noqa: E402

W = M.WINDOW
SAFE_LEN = 40      # a curve "is present" in a window from a 40-px run on (the metric needs 50: a margin)


def parse(cell):
    out = []
    for c in json.loads(cell) if isinstance(cell, str) else []:
        parts, cur = [], []
        for p in c + [None]:
            if p is None:
                if len(cur) > 1:
                    parts.append(np.asarray(cur, float))
                cur = []
            else:
                cur.append(p)
        if parts:
            out.append(parts)
    return out


def to_cell(curves):
    out = []
    for parts in curves:
        c = []
        for k, a in enumerate(parts):
            if k:
                c.append(None)
            c.extend(a.astype(int).tolist() if np.all(a == np.rint(a)) else a.tolist())   # values as they came
        out.append(c)
    return json.dumps(out, separators=(",", ":"))


def windows_of(parts):
    """Windows in which a curve has a run of >= SAFE_LEN resampled points (closed row range, as the metric clips)."""
    pts, part = M._sample_curve(parts)
    y = pts[:, 1]
    out = set()
    for w in range(int(np.floor(y.min() / W)) - 1, int(np.floor(y.max() / W)) + 1):
        idx = np.flatnonzero((y >= w * W) & (y <= (w + 1) * W))
        if len(idx) < SAFE_LEN:
            continue
        brk = np.flatnonzero((np.diff(idx) != 1) | (part[idx][1:] != part[idx][:-1]))
        if np.diff(np.concatenate([[0], brk + 1, [len(idx)]])).max() >= SAFE_LEN:
            out.add(w)
    return out


def pack(curves, cap=None, guard=0):
    """First-fit packing, long curves first: a curve joins the first slot none of whose curves shares a window with
    it (guard = g: nor a window within g of one of its windows, so that a stage looking at a curve's neighbouring
    windows still sees one physical curve). Returns (packed curves, slots before, slots after). With cap, slots
    beyond it are dropped (fewest points)."""
    wins = [windows_of(p) for p in curves]
    order = sorted(range(len(curves)), key=lambda i: (-len(wins[i]), i))
    slots, used = [], []
    for i in order:
        if not wins[i]:
            continue          # nothing the metric would keep
        wide = wins[i] if not guard else {w + g for w in wins[i] for g in range(-guard, guard + 1)}
        for k in range(len(slots)):
            if not (used[k] & wide):
                slots[k].append(i)
                used[k] |= wins[i]
                break
        else:
            slots.append([i])
            used.append(set(wins[i]))
    out = [[a for i in sorted(s) for a in curves[i]] for s in slots]
    if cap and len(out) > cap:
        out = sorted(out, key=lambda parts: -sum(len(a) for a in parts))[:cap]
    return out, len(curves), len(slots)


PACK = os.environ.get("ROGII_PACK", "1") != "0"   # stages write every curve and pack instead of capping


def fit_cell(cell, cap=M.MAX_CURVES, guard=1):
    """A curves cell (JSON string) that the metric accepts: unchanged if it has at most `cap` curves, else slot-packed
    (with the guard if that fits, without it otherwise; only if even that exceeds the cap are slots dropped)."""
    if not isinstance(cell, str) or len(json.loads(cell)) <= cap:
        return cell
    curves = parse(cell)
    out, _, n = pack(curves, None, guard)
    if n > cap and guard:
        out, _, n = pack(curves, None, 0)
    if n > cap:
        out = sorted(out, key=lambda parts: -sum(len(a) for a in parts))[:cap]
    return to_cell(out)


def fit_json(curves, cap=M.MAX_CURVES, guard=1):
    """fit_cell for curves already in JSON form (lists of [x, y] / None)."""
    if len(curves) <= cap:
        return curves
    return json.loads(fit_cell(json.dumps(curves, separators=(",", ":")), cap, guard))


def _pack_cell(item):
    wid, cell, cap = item
    out, n0, n1 = pack(parse(cell), cap)
    return wid, to_cell(out), n0, n1


def pack_sub(sub, cap=M.MAX_CURVES, procs=60):
    """sub: dict / Series id -> cell. Returns (dict id -> packed cell, DataFrame id, before, after)."""
    with Pool(procs) as pool:
        res = pool.map(_pack_cell, [(w, c, cap) for w, c in sub.items()], chunksize=2)
    return {r[0]: r[1] for r in res}, pd.DataFrame([dict(id=r[0], before=r[2], after=r[3]) for r in res])


def score(cells, sol):
    s = sol.copy()
    s["Usage"] = "Public"
    sub = pd.DataFrame({"id": list(cells), "curves": list(cells.values())})
    return pd.Series(M.score_per_well(s, sub, "id")).dropna()


def mixed(per):
    mode = pd.read_csv(f"{DATA}/kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")["mode"]
    mix = pd.Series({"RGB": .569, "1": .192, "P": .184, "RGBA": .051})
    g = per.groupby(mode.reindex(per.index).values).mean()
    return float((g * mix.reindex(g.index)).sum() / mix.reindex(g.index).sum())


def slots_line(n):
    return (f"slots before: >= 300 in {(n.before >= 300).sum()} wells, max {n.before.max()}; after packing: > 300 in "
            f"{(n.after > 300).sum()} wells, max {n.after.max()}, median {n.after.median():.0f} (before {n.before.median():.0f})")


def cmd_check(names):
    sol = pd.read_csv(f"{DATA}/train_curves_b12.csv", dtype={"id": str})
    for name in names:
        sub = pd.read_csv(f"{DATA}/eval/{name}/submission.csv.zip", dtype={"id": str}).set_index("id").curves
        a = score(sub.to_dict(), sol)
        packed, n = pack_sub(sub)
        b = score(packed, sol)
        d = (b - a).abs()
        print(f"{name}: official {a.mean():.6f} -> packed {b.mean():.6f}; wells changed by > 1e-9: {(d > 1e-9).sum()} "
              f"(max {d.max():.2e}); {slots_line(n)}", flush=True)


def cmd_count(paths):
    for path in paths:
        p = path if os.path.exists(path) else f"{DATA}/subs/{path}/submission.csv.zip"
        sub = pd.read_csv(p, dtype={"id": str}).set_index("id").curves
        _, n = pack_sub(sub, cap=None)
        print(f"{path}: {len(n)} wells; {slots_line(n)}", flush=True)


def cmd_selector(name):
    """The deployed selector rule on b12 from the cached OOF models: capped as now vs uncapped + packed."""
    import rescore as R
    import selector as S
    sets, df, ql, pr, tag = S.load_sets([name])
    t0 = sets[0]
    root = t0["root"]
    rule = json.load(open(f"{DATA}/eval/{name}-sel/selector.json"))
    assert rule["dup"] == 1, rule
    oofc = pd.read_parquet(f"{root}/selector_oof.parquet")
    df["qh"] = oofc["q"].values
    x = S.pair_frame(df, pr)
    pdup = pd.read_parquet(f"{root}/selector_dup_oof.parquet").p.values
    assert len(pdup) == len(x), "stale duplicate cache"
    core = df[["id", "curve", "ya", "src", "pieces_in_window", "set"]]
    kp = S.select_keep(core, dict(q=oofc["q"].values, paired=np.zeros(len(df))), S.load_pairs(pr), "q", rule["thr"],
                       rule["ov"], 0, 1e9, pdup=S.dup_map(x, pdup))
    raw = R.apply_drop(t0["sub"], core.assign(keep=kp))            # no cap
    n_raw = pd.Series({w: len(json.loads(c)) if isinstance(c, str) else 0 for w, c in raw.items()})
    sol = t0["sol"]
    a = score(S.cap_cells(raw), sol)
    packed, n = pack_sub(raw)
    b = score(packed, sol)
    over = n_raw.index[n_raw > M.MAX_CURVES]
    print(f"{name} selector rule thr {rule['thr']} P(dup) {rule['ov']}: selected curves / well max {n_raw.max()}, over the cap "
          f"in {len(over)} wells")
    print(f"   capped (cap_cells, as deployed): b12 {a.mean():.6f}  test-mix {mixed(a):.6f}   (selector.json {rule['score']:.6f})")
    print(f"   uncapped + packed:               b12 {b.mean():.6f}  test-mix {mixed(b):.6f}   {slots_line(n)}")
    d = (b - a)
    print(f"   delta b12 {d.mean():+.6f}; wells better {(d > 1e-9).sum()}, worse {(d < -1e-9).sum()}; on the {len(over)} capped wells "
          f"{d.reindex(over).mean():+.4f} (their capped score {a.reindex(over).mean():.4f})")
    out = f"{DATA}/eval/{name}-sel-packed"
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(f"{out}/submission.csv.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission.csv", pd.DataFrame({"id": list(packed), "curves": list(packed.values())}).to_csv(index=False))


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "check":
        cmd_check(args)
    elif cmd == "count":
        cmd_count(args)
    elif cmd == "selector":
        cmd_selector(args[0])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
