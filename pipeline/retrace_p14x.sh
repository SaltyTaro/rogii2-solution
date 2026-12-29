#!/usr/bin/env bash
set -euo pipefail
cd ~/rogii
A=$ROGII_DATA/kaggle_outputs/aws
EMB=${EMB:-$A/rogii-infer-e9btlast-1129-0734}
LOCK=${LOCK:-$ROGII_DATA/rounds/lockbox-v4-pool8.txt}
S=$ROGII_DATA/subs
NEW=${NEW:-v4p14x-r9-s2}; OLD=${OLD:-v4p14m-r9-s2}; W=${W:-v4p14x-r9-s2-w}
BEST=${BEST:-rtbt-e-e}; OUT=${OUT:-rtbx-merged}
X=${X:-x}
PHASE=${PHASE:?prep, 1, 2, 3 or final}
export OMP_NUM_THREADS=32

subset() {   # subset NEW OLD OUT: the rows of NEW whose cell differs from OLD's; merge BASE PART OUT: PART's rows into BASE
python - "$@" <<'PY'
import os, sys
import pandas as pd
D = os.environ["ROGII_DATA"]
rd = lambda n: pd.read_csv(f"{D}/subs/{n}/submission.csv.zip", dtype={"id": str})
wr = lambda d, n: (os.makedirs(f"{D}/subs/{n}", exist_ok=True),
                   d.to_csv(f"{D}/subs/{n}/submission.csv.zip", index=False,
                            compression={"method": "zip", "archive_name": "submission.csv"}))
cmd, a, b, out = sys.argv[1:5]
x, y = rd(a), rd(b)
col = x.columns[-1]
if cmd == "subset":
    assert list(x.id) == list(y.id)
    diff = (x[col].values != y[col].values)
    wr(x[diff], out)
    print(f"subs/{out}: {int(diff.sum())} of {len(x)} wells of {a} differ from {b}")
else:
    assert set(y.id) <= set(x.id) and y.id.is_unique
    m = x.set_index("id")[col].copy()
    m.update(y.set_index("id")[col])
    z = x.assign(**{col: m.reindex(x.id).values})
    wr(z, out)
    print(f"subs/{out}: {len(z)} wells = {a} with {len(y)} wells from {b}; changed cells "
          f"{int((z[col].values != x[col].values).sum())}; empty cells {int((z[col].str.replace(' ', '') == '[]').sum())}")
PY
}

case $PHASE in
prep)
  subset subset $NEW $OLD $W
  ;;
1)
  : "${RUN1:?run dir with the rt_test_*.zip masks of rt1_p14x}"
  python experiments/retrace_edit.py extract $RUN1 $W --out rt1${X}t-e --tag test --thr 160 --emb $EMB --jobs 48
  python experiments/retrace_edit.py gate sx-x9-p14mr9 rt1-x-emb --thr 0.55 --wells $LOCK --oof rt1-emb-g \
    --test $W rt1${X}t-e --test-out rt1${X}t-e-e | tail -n 14
  ;;
2)
  : "${RUN1:?}" "${RUN2:?run dir with the masks of rt1_p14x_r2}"
  python experiments/retrace_edit.py extract $RUN2 rt1${X}t-e-e --out rt2x${X}t-e --tag test --thr 160 --emb $EMB --jobs 48 \
    --prev $RUN1 $W
  python experiments/retrace_edit.py gate rt1-emb-g rt2-x-emb --thr 0.5 --wells $LOCK --oof rt2-emb-g \
    --test rt1${X}t-e-e rt2x${X}t-e --test-out rt2x${X}t-e-e | tail -n 14
  ;;
3)
  : "${RUN1:?}" "${RUN2:?}" "${RUN3:?run dir with the masks of rtb_p14x_r3}"
  python experiments/retrace_edit.py extract $RUN3 rt2x${X}t-e-e --out rtb${X}t-e --tag test --thr 160 --emb $EMB --jobs 48 \
    --prev $RUN2 rt1${X}t-e-e --prev $RUN1 $W --base $W
  python experiments/retrace_edit.py gate rt2x-emb-g rtb-x-emb --thr 0.5 --wells $LOCK --oof rtb-emb-g \
    --test rt2x${X}t-e-e rtb${X}t-e --test-out rtb${X}t-e-e | tail -n 14
  ;;
final)
  subset merge $BEST rtb${X}t-e-e $OUT
  python experiments/boundary_fix.py $S/$OUT/submission.csv.zip --out $S/$OUT-bf/submission.csv.zip
  python experiments/check_sub.py $S/$OUT-bf/submission.csv.zip
  ;;
*) echo "PHASE must be prep, 1, 2, 3 or final"; exit 2 ;;
esac
echo "== RETRACE_P14X $PHASE DONE $(date -u +%H:%M) UTC"
