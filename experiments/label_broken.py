"""Wells whose LABELS are broken, from a labelled pool alone: many strongly supported candidate pieces, none of which
matches an annotated curve (annotation shifted in depth, a traced line that is not the curve ...). They teach the
selector that a lone curve every source agrees on is bad (selector.py SEL_DROP leaves them out of the fits).

    python experiments/label_broken.py POOL [--pmin 170 --nmin 400 --cut 0.05 --min-strong 10] [--write FILE]

POOL = a pool with features and labels (eval/POOL: pieces_b12.parquet, qlab_b12.parquet), e.g. v4-pool14m-cnn.
Strong piece = labelled (inside the zone), mean map probability >= pmin, >= nmin points in its window. A well is
flagged when it has >= min-strong strong pieces and at most `cut` of them reach F >= 0.5 against any annotated curve.
Wells between cut and 0.25 are printed as quirks (the annotator traced a few of many curves): not flagged. VM.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline"))
import selector as S  # noqa: E402

DATA = os.environ.get("ROGII_DATA", "/data/rogii")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pool")
    ap.add_argument("--pmin", type=float, default=170)
    ap.add_argument("--nmin", type=int, default=400)
    ap.add_argument("--cut", type=float, default=0.05)
    ap.add_argument("--min-strong", type=int, default=10)
    ap.add_argument("--write")
    a = ap.parse_args()
    sets, df, ql, pr, tag = S.load_sets([a.pool])
    lab = (df.label >= 0).values
    df["good"] = (df.q.fillna(0).values >= 0.5).astype(float)
    strong = lab & (df.p_mean.values >= a.pmin) & (df.n.values >= a.nmin)
    g = df[strong].groupby("id").agg(strong=("good", "size"), good=("good", "mean"), p_mean=("p_mean", "mean"),
                                     windows=("ya", "nunique"))
    g["all_good"] = df[lab].groupby("id").good.mean().reindex(g.index)
    sol = sets[0]["sol"]
    import json
    g["gt"] = sol.set_index("id").curves.map(lambda c: len(json.loads(c))).reindex(g.index)
    crops = pd.read_csv(f"{DATA}/kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")
    g["mode"] = crops["mode"].reindex(g.index)
    g = g[g.strong >= a.min_strong].sort_values("good")
    flag = g[g.good <= a.cut]
    quirk = g[(g.good > a.cut) & (g.good <= 0.25)]
    num = ["good", "p_mean", "all_good"]
    print(f"{a.pool}: {len(g)} wells with >= {a.min_strong} strong pieces (P >= {a.pmin:g}, >= {a.nmin} points); "
          f"good share of strong pieces: median {g.good.median():.3f}, p05 {g.good.quantile(0.05):.3f}")
    print(f"FLAGGED (good share <= {a.cut:g}): {len(flag)} wells")
    print(flag.assign(**{c: flag[c].round(3) for c in num}).to_string())
    print(f"quirks ({a.cut:g} < good share <= 0.25): {len(quirk)} wells")
    print(quirk.assign(**{c: quirk[c].round(3) for c in num}).to_string())
    print("flagged by mode:", flag["mode"].value_counts().to_dict())
    if a.write:
        open(a.write, "w").write("\n".join(flag.index) + "\n")
        print("wrote", a.write)


if __name__ == "__main__":
    main()
