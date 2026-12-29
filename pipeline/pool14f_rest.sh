#!/usr/bin/env bash
set -euo pipefail
cd ~/rogii
MAIN=/data/rogii
export ROOT=/data/rogii_f FULL=1 WELLS=b12 MS=40
V=${V:?f or fl}
P=v4-pool14$V; TS=v4p14${V}cnn; N=14$V
START=${START:-setsel}
case $START in setsel|stack) ;; *) echo "START must be setsel or stack"; exit 2 ;; esac
if [ "$V" = fl ]; then
  export LOCALF=1 SEL_PAIRSWAP=${SEL_PAIRSWAP-len_share:lshare_300,pieces_in_window:piw_300}
  ln -sfn $ROOT/eval/v4-pool14f $ROOT/eval/$P    # the pool's curves (--pool $P of the later stages): the same pool
fi
test -e $ROOT/eval/$P-cnn-sel/selector.json || { echo "STOP: no eval/$P-cnn-sel in $ROOT"; exit 1; }
test -e $ROOT/subs/$TS-ref6/submission.csv.zip || { echo "STOP: no subs/$TS-ref6 in $ROOT"; exit 1; }

if [ "$START" = setsel ]; then
  P=$P TS=$TS START=setsel STOP=chain bash pipeline/pool14h.sh
fi

echo "== STACK p$N in $ROOT $(date -u +%H:%M) UTC"
for n in sx-v4-pool14m-r1-r3 sx-v4-pool14e-r1-r3 sx-v4-pool12-r1-r3 sx-v4-pool11-r1-r3 sx-x9-p14mr9; do
  test -e $MAIN/eval/$n/submission.csv.zip || { echo "STOP: no eval/$n in $MAIN"; exit 1; }
  ln -sfn $MAIN/eval/$n $ROOT/eval/$n
done
for n in v4p14ecnn-r1x-r3 v4p12cnn-r1x-r3 v4p11cnn-r1x-r3 short2-ref6; do
  test -e $MAIN/subs/$n/submission.csv.zip || { echo "STOP: no subs/$n in $MAIN"; exit 1; }
  ln -sfn $MAIN/subs/$n $ROOT/subs/$n
done
ln -sfn $MAIN/subs/v19l-split-ms $ROOT/subs/v19lms-split
ln -sfn $MAIN/subs/v15-split-ms $ROOT/subs/v15ms-split
for n in v19lb12-split v15b12-split sx-$P-r1-r3 $P; do
  test -e $ROOT/eval/$n/submission.csv.zip || { echo "STOP: no eval/$n in $ROOT"; exit 1; }
done
export ROGII_DATA=$ROOT OMP_NUM_THREADS=32
NOGATE=1 N=$N PREV=14m \
B="sx-$P-r1-r3 sx-v4-pool14e-r1-r3 sx-v4-pool12-r1-r3 sx-v4-pool11-r1-r3 v19lb12-split v15b12-split" \
T="$TS-r1x-r3 v4p14ecnn-r1x-r3 v4p12cnn-r1x-r3 v4p11cnn-r1x-r3 v19lms-split v15ms-split" \
bash experiments/stack_pool.sh
python experiments/short_wells.py merge v4p$N-r9 short2-ref6 v4p$N-r9-s2
python experiments/check_sub.py $ROOT/subs/v4p$N-r9-s2/submission.csv.zip
for n in v4p$N-r9-s2 v4p$N-r9 $TS-r1x-r3 $TS-ref6; do
  mkdir -p $MAIN/subs/$n
  cp $ROOT/subs/$n/submission.csv.zip $MAIN/subs/$n/
done
df -h /data | tail -1
echo "== POOL14F REST ($V) DONE $(date -u +%H:%M) UTC"
