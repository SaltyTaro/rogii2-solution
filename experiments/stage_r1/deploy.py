"""Deploy round 1's joint_marginal policy (experiments/stage_r1/port.py) on a chain (run on the VM).

With the chain's SETSEL_* environment (as pipeline/post_v7c.sh exports it, plus SETSEL_TEST_SEL / SETSEL_TEST_REF):
  python experiments/stage_r1/deploy.py test-extract DIR     # the test pool in the port's extract layout
  python experiments/stage_r1/deploy.py b12 EDITS NAME       # b12 rebuilt with EDITS/{add,withdraw}.parquet
                                                             # -> eval/NAME (+ -fixed, -extras), metric score
  python experiments/stage_r1/deploy.py test EDITS NAME      # test rebuilt with the edits -> subs/NAME (+ parts)
Then refine the extras and merge, as post_v7c.sh does (refine.py NAME-extras --occ NAME-fixed; merge_parts.py).
The port: python experiments/stage_r1/port.py --train <b12 extract> [--apply <test extract>] --out EDITS.
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import setsel_test as T  # noqa: E402

A, KEY, DATA = T.A, T.KEY, T.DATA


def edits(d):
    wd = pd.read_parquet(Path(d) / "withdraw.parquet")
    add = pd.read_parquet(Path(d) / "add.parquet")
    if "pred" not in add:
        add = add.assign(pred=1.0)   # the 300-curve cap then keeps additions in ascending curve id
    return wd[KEY].astype({"ya": int, "curve": int}), add.astype({"ya": int, "curve": int})


def write(out, root, name):
    d = root / name
    d.mkdir(exist_ok=True)
    z = {"method": "zip", "archive_name": "submission.csv"}
    out[["curves"]].reset_index().to_csv(d / "submission.csv.zip", index=False, compression=z)
    for part in ("fixed", "extras"):
        dp = root / f"{name}-{part}"
        dp.mkdir(exist_ok=True)
        out[[part]].rename(columns={part: "curves"}).reset_index().to_csv(dp / "submission.csv.zip", index=False,
                                                                          compression=z)


def cmd_test_extract(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    q_te, dp = T.test_scores()
    te, _ = T.test_pieces(q_te)
    te.to_parquet(out / "pieces.parquet", index=False)
    pr = pd.read_parquet(T.TEST_POOL / "pairs_test.parquet")
    pr = pr.merge(dp[["id", "ya", "i", "j", "p"]].rename(columns={"p": "p_dup"}), on=["id", "ya", "i", "j"], how="left")
    pr.to_parquet(out / "pairs.parquet", index=False)
    print(f"test extract {out}: pieces {len(te)} x {te.shape[1]}, pairs {len(pr)}, p_dup missing "
          f"{pr.p_dup.isna().mean():.4f}, kept {int(te.kept.sum())}")


def cmd_b12(d, name):
    df, _, _, _ = T.b12_frames()
    sub = lambda t: pd.read_csv(A.EVAL / t / "submission.csv.zip", dtype={"id": str}).set_index("id").curves  # noqa
    wd, add = edits(d)
    out, info = T.rebuild(sub(A.POOL_NAME), sub(A.SEL_NAME), sub(A.REF_NAME), df, wd, add)
    print(info)
    write(out, A.EVAL, name)
    sol = pd.read_csv(DATA / "train_curves_b12.csv", dtype={"id": str})
    sol["Usage"] = "Public"
    print(f"{name}: b12 {T.M.score(sol, out[['curves']].reset_index(), 'id'):.5f} (before refining the additions)")


def cmd_test(d, name):
    q_te, _ = T.test_scores()
    te, _ = T.test_pieces(q_te)
    wd, add = edits(d)
    sub = lambda p: pd.read_csv(p, dtype={"id": str}).set_index("id").curves  # noqa: E731
    out, info = T.rebuild(sub(T.TEST_POOL / "submission.csv.zip"), sub(DATA / "subs" / T.TEST_SEL / "submission.csv.zip"),
                          sub(DATA / "subs" / T.TEST_REF / "submission.csv.zip"), te, wd, add)
    print(info)
    write(out, DATA / "subs", name)
    print(f"wrote subs/{name} (+ -fixed, -extras)")


def main():
    cmd, *args = sys.argv[1:]
    {"test-extract": cmd_test_extract, "b12": cmd_b12, "test": cmd_test}[cmd](*args)


if __name__ == "__main__":
    main()
