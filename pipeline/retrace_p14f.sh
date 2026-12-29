#!/usr/bin/env bash
set -euo pipefail
cd ~/rogii
export ROGII_DATA=/data/rogii_f
D=$ROGII_DATA
EMB=$D/kaggle_outputs/aws/rogii-infer-e9btlast-1129-0734   # full-scan tables for b12 (emb_b12_full_*), test's own
LOCK=${LOCK:-/data/rogii/rounds/lockbox-v4-pool8.txt}
B0=${B0:-sx-x9-p14fr9}; T0=${T0:-v4p14f-r9-s2}
PHASE=${PHASE:?b1, 1, b2, 2, b3, 3 or final}
JOBS=${JOBS:-32}
export OMP_NUM_THREADS=32
for t in rt1-x-emb rt2-x-emb rtb-x-emb; do   # pool14m's crop tables (the deployed gates' training rows)
  [ -e $D/eval/$t ] || ln -s /data/rogii/eval/$t $D/eval/$t
done

# ext B12NAME TESTNAME OUT RUN [extract args ...]: the b12 table eval/<OUT>-x-emb (unless it exists) and, unless the
# phase is b-only, the test table subs/<OUT>t-e, side by side
ext() {
  local bn=$1 tn=$2 out=$3 run=$4; shift 4
  local pb=() pt=()
  while [ $# -gt 0 ]; do   # --prev RUN NAME pairs come as "--prev RUN B12NAME TESTNAME", --base as "--base B12 TEST"
    case $1 in
      --prev) pb+=(--prev "$2" "$3"); pt+=(--prev "$2" "$4"); shift 4 ;;
      --base) pb+=(--base "$2"); pt+=(--base "$3"); shift 3 ;;
      *) echo "ext: unknown $1"; exit 2 ;;
    esac
  done
  local pids=()
  if [ ! -f $D/eval/$out-x-emb/edits.parquet ]; then
    python experiments/retrace_edit.py extract $run $bn --out $out-x-emb --mask-tag b12full --thr 160 --emb $EMB \
      --jobs $JOBS "${pb[@]}" > $D/logs_${out}_b12.txt 2>&1 &
    pids+=($!)
  fi
  if [ "${PHASE#b}" = "$PHASE" ]; then
    python experiments/retrace_edit.py extract $run $tn --out ${out}t-e --tag test --thr 160 --emb $EMB \
      --jobs $JOBS "${pt[@]}" > $D/logs_${out}_test.txt 2>&1 &
    pids+=($!)
  fi
  local rc=0
  for p in "${pids[@]}"; do wait $p || rc=1; done
  tail -n 4 $D/logs_${out}_b12.txt 2>/dev/null || true
  [ "${PHASE#b}" = "$PHASE" ] && tail -n 4 $D/logs_${out}_test.txt
  [ $rc = 0 ] || { echo "STOP: an extract failed (logs $D/logs_${out}_*.txt)"; exit 1; }
}

# gates P B12NAME TESTNAME CROPTABLE THR: versions F and C of pass P (the two fits in parallel, 32 threads each)
gates() {
  local p=$1 bn=$2 tn=$3 ct=$4 thr=$5
  local tf=() tc=()
  if [ "${PHASE#b}" = "$PHASE" ]; then
    tf=(--test $tn ${p}ft-e --test-out ${p}ft-e-e); tc=(--test $tn ${p}ft-e --test-out ${p}fct-e-e)
  fi
  # after PHASE=b<n>: reuse its fold predictions (only the test fit is left)
  [ -f $D/eval/${p}f-emb-g/edits_oof.parquet ] && tf+=(--oof ${p}f-emb-g)
  [ -f $D/eval/${p}fc-emb-g/edits_oof.parquet ] && tc+=(--oof ${p}fc-emb-g)
  python experiments/retrace_edit.py gate $bn ${p}f-x-emb --thr $thr --wells $LOCK --out ${p}f-emb-g "${tf[@]}" \
    > $D/logs_${p}_gateF.txt 2>&1 &
  local a=$!
  python experiments/retrace_edit.py gate $bn ${p}f-x-emb --thr $thr --wells $LOCK --extra $ct --extra-only 1 \
    --out ${p}fc-emb-g "${tc[@]}" > $D/logs_${p}_gateC.txt 2>&1 &
  local b=$!
  local rc=0
  wait $a || rc=1; wait $b || rc=1
  echo "== pass $p, F (gate fitted on the full-scan table)"; tail -n 32 $D/logs_${p}_gateF.txt
  echo "== pass $p, C (the crop table's gate, cross-fitted)"; tail -n 32 $D/logs_${p}_gateC.txt
  [ $rc = 0 ] || { echo "STOP: a gate failed (logs $D/logs_${p}_gate*.txt)"; exit 1; }
  echo "== pass $p: C vs F on b12 (all 415, then the lock-box)"
  python experiments/compare_modes.py $bn ${p}fc-emb-g ${p}f-emb-g || true
  python experiments/score_wells.py $LOCK ${p}fc-emb-g ${p}f-emb-g || true
}

case $PHASE in
b1|1)
  : "${RUN1:?run dir with the rt_b12full_*.zip / rt_test_*.zip masks of rt1_p14f}"
  ext $B0 $T0 rt1f $RUN1
  gates rt1 $B0 $T0 rt1-x-emb 0.55
  ;;
b2|2)
  : "${RUN1:?}" "${RUN2:?run dir of rt1_p14f_r2}" "${V1:?f or fc, the version of pass 1}"
  ext rt1${V1}-emb-g rt1${V1}t-e-e rt2f $RUN2 --prev $RUN1 $B0 $T0
  gates rt2 rt1${V1}-emb-g rt1${V1}t-e-e rt2-x-emb 0.5
  ;;
b3|3)
  : "${RUN1:?}" "${RUN2:?}" "${RUN3:?run dir of rtb_p14f_r3}" "${V1:?}" "${V2:?f or fc, the version of pass 2}"
  ext rt2${V2}-emb-g rt2${V2}t-e-e rtbf $RUN3 --prev $RUN2 rt1${V1}-emb-g rt1${V1}t-e-e --prev $RUN1 $B0 $T0 \
    --base $B0 $T0
  gates rtb rt2${V2}-emb-g rt2${V2}t-e-e rtb-x-emb 0.5
  ;;
final)
  : "${V3:?f or fc, the version of pass 3}"
  python experiments/boundary_fix.py $D/eval/rtb${V3}-emb-g/submission.csv.zip --out $D/eval/p14f-rt${V3}-bf/submission.csv.zip
  python experiments/compare_modes.py $B0 rtb${V3}-emb-g p14f-rt${V3}-bf || true
  python experiments/score_wells.py $LOCK $B0 p14f-rt${V3}-bf || true
  python experiments/boundary_fix.py $D/subs/rtb${V3}t-e-e/submission.csv.zip --out $D/subs/p14f-rt${V3}-bf/submission.csv.zip
  python experiments/check_sub.py $D/subs/p14f-rt${V3}-bf/submission.csv.zip
  mkdir -p /data/rogii/subs/p14f-rt${V3}-bf
  cp $D/subs/p14f-rt${V3}-bf/submission.csv.zip /data/rogii/subs/p14f-rt${V3}-bf/
  ;;
*) echo "PHASE must be b1, 1, b2, 2, b3, 3 or final"; exit 2 ;;
esac
echo "== RETRACE_P14F $PHASE DONE $(date -u +%H:%M) UTC"
