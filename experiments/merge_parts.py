"""Concatenate the curves of two submissions well by well (eval or subs); optional b12 score. VM.
A well that then exceeds the metric's 300 curves is slot-packed (experiments/slotpack.py; ROGII_PACK=0: left as is)."""
import json, os, sys
import pandas as pd
DATA = os.environ.get("ROGII_DATA", "/data/rogii")
kind, a, b, out = sys.argv[1:5]
A = pd.read_csv(f"{DATA}/{kind}/{a}/submission.csv.zip", dtype={"id": str}).set_index("id").curves
B = pd.read_csv(f"{DATA}/{kind}/{b}/submission.csv.zip", dtype={"id": str}).set_index("id").curves
cells = [json.dumps(json.loads(A[w]) + json.loads(B.get(w, "[]")), separators=(",", ":")) for w in A.index]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slotpack as SP  # noqa: E402
if SP.PACK:   # a well over the metric's 300 curves is slot-packed (same window scores), not rejected
    n_over = sum(len(json.loads(c)) > 300 for c in cells)
    cells = [SP.fit_cell(c) for c in cells]
    print(f"{out}: {n_over} wells over 300 curves slot-packed")
os.makedirs(f"{DATA}/{kind}/{out}", exist_ok=True)
pd.DataFrame({"id": A.index, "curves": cells}).to_csv(f"{DATA}/{kind}/{out}/submission.csv.zip", index=False,
                                                     compression={"method": "zip", "archive_name": "submission.csv"})
if kind == "eval":
    sys.path.insert(0, DATA); import metric as M
    sol = pd.read_csv(f"{DATA}/train_curves_b12.csv", dtype={"id": str}); sol["Usage"] = "Public"
    crops = pd.read_csv(f"{DATA}/kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")
    tm = pd.Series({"RGB": .569, "1": .192, "P": .184, "RGBA": .051})
    per = pd.Series(M.score_per_well(sol, pd.DataFrame({"id": A.index, "curves": cells}), "id")).dropna()
    g = per.groupby(crops["mode"].reindex(per.index).values).mean()
    print(f"{out}: b12 {per.mean():.5f}  test-mix {(g * tm).sum() / tm.sum():.5f}", g.round(4).to_dict())
else:
    print(f"wrote {DATA}/{kind}/{out}")
