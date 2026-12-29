#!/usr/bin/env bash
set -euo pipefail
cd ~/rogii
: "${RUN:?run dir with the rt_b12_*.zip masks}" "${B:?b12 eval name}" "${T:?test sub name}" "${TAG:?output tag}"
A=$ROGII_DATA/kaggle_outputs/aws
RUNT=${RUNT:-$RUN}
EMB=${EMB:-$A/rogii-infer-e9btlast-1129-0734}
LOCK=${LOCK:-$ROGII_DATA/rounds/lockbox-v4-pool8.txt}
WELLS=${WELLS:-$ROGII_DATA/rounds/x9_all415/wells.csv}
REF=${REF:-rt2-emb-g}
CUT=${CUT:-0.55}
PHASE=${PHASE:-all}
G=${G:-$TAG-emb-g}
TO=${TO:-${TAG}t-e-e}
case $PHASE in all|b12|test) ;; *) echo "PHASE must be all, b12 or test"; exit 2 ;; esac
PVB=""; PVT=""; XTR=""
if [ -n "${PREVRUN:-}" ]; then PVB="--prev $PREVRUN ${PREVB:?}"; PVT="--prev ${PREVRUNT:-$PREVRUN} ${PREVT:?}"; fi
if [ -n "${PREV2RUN:-}" ]; then
  PVB="$PVB --prev $PREV2RUN ${PREV2B:?}"; PVT="$PVT --prev ${PREV2RUNT:-$PREV2RUN} ${PREV2T:?}"
fi
if [ -n "${BASEB:-}" ]; then PVB="$PVB --base $BASEB"; PVT="$PVT --base ${BASET:?}"; fi
if [ -n "${EXTRA:-}" ]; then XTR="--extra $EXTRA"; fi
for f in $ROGII_DATA/eval/$B/submission.csv.zip $ROGII_DATA/subs/$T/submission.csv.zip $WELLS $LOCK; do
  test -s $f || { echo "STOP: no $f"; exit 1; }
done
export OMP_NUM_THREADS=32

if [ "$PHASE" != test ]; then
  if [ ! -s $ROGII_DATA/eval/$TAG-x-emb/edits.parquet ]; then
    ls $RUN/rt_b12_*.zip > /dev/null || { echo "STOP: no b12 masks in $RUN"; exit 1; }
    echo "== RETRACE $TAG: b12 intervals ($B) $(date -u +%H:%M) UTC"
    python experiments/retrace_edit.py extract $RUN $B --out $TAG-x-emb --thr 160 --emb $EMB --jobs 48 $PVB
  fi
  echo "== RETRACE $TAG: b12 gate -> eval/$G (cut-off $CUT${EXTRA:+, extra rows of $EXTRA}) $(date -u +%H:%M) UTC"
  python experiments/retrace_edit.py gate $B $TAG-x-emb --thr $CUT --wells $LOCK --out $G $XTR
  echo "== OFFICIAL ALL 415: $REF vs $B vs $G"
  python experiments/score_wells.py $WELLS $REF $B $G
  echo "== OFFICIAL LOCK-BOX"
  python experiments/score_wells.py $LOCK $REF $B $G
  python experiments/compare_modes.py $REF $G || true
  # border-row strokes that the metric counts as a curve of their own in the window above (boundary_fix.py);
  # later passes read eval/$G (same curve indices), the score to quote is eval/$G-bf
  python experiments/boundary_fix.py $ROGII_DATA/eval/$G/submission.csv.zip --out $ROGII_DATA/eval/$G-bf/submission.csv.zip
  python experiments/score_wells.py $WELLS $G $G-bf
  python experiments/score_wells.py $LOCK $G $G-bf
fi

if [ "$PHASE" != b12 ]; then
  if [ ! -s $ROGII_DATA/subs/${TAG}t-e/edits.parquet ]; then
    ls $RUNT/rt_test_*.zip > /dev/null || { echo "STOP: no test masks in $RUNT"; exit 1; }
    echo "== RETRACE $TAG: test intervals ($T) $(date -u +%H:%M) UTC"
    python experiments/retrace_edit.py extract $RUNT $T --out ${TAG}t-e --tag test --thr 160 --emb $EMB --jobs 48 $PVT
  fi
  echo "== RETRACE $TAG: test gate -> subs/$TO $(date -u +%H:%M) UTC"
  python experiments/retrace_edit.py gate $B $TAG-x-emb --thr $CUT --wells $LOCK --oof $G --out $G $XTR \
    --test $T ${TAG}t-e --test-out $TO
  python experiments/boundary_fix.py $ROGII_DATA/subs/$TO/submission.csv.zip --out $ROGII_DATA/subs/$TO-bf/submission.csv.zip
  python experiments/check_sub.py $ROGII_DATA/subs/$TO-bf/submission.csv.zip
  python - $ROGII_DATA/subs/$T/submission.csv.zip $ROGII_DATA/subs/$TO-bf/submission.csv.zip <<'PY'
import sys
import pandas as pd
for f in sys.argv[1:]:
    d = pd.read_csv(f)
    c = d[d.columns[-1]].astype(str).str.replace(" ", "")
    print(f"{f.split('/')[-2]}: {len(d)} wells, {int((c == '[]').sum())} empty cells")
PY
fi
echo "== RETRACE $TAG $PHASE DONE $(date -u +%H:%M) UTC: submit subs/$TO-bf only if eval/$G beats $REF on all 415 and the lock-box"
