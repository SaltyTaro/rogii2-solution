#!/usr/bin/env bash
set -euo pipefail
cd ~/rogii
A=$ROGII_DATA/kaggle_outputs/aws
V=$A/rogii-infer-e9btlast-1129-0734       # v19l (embed9bt last.pt): maps, counts, embedding tables
SRC=v4-pool14m; SRCTS=v4p14mcnn
P=v4-pool14n; TS=v4p14ncnn; N=14n
E=$ROGII_DATA/eval; S=$ROGII_DATA/subs
: "${REF_ARGS:?refine.py settings, e.g. --thr 224 --wide 3 --same 1 --h 0 --snap 1}"
export REF_ARGS OMP_NUM_THREADS=32 SWAP_CUTOFF=0 QUICK=1 NOCNN=1 EMB=$V REFMAP=$V
export SEL_GBM="max_iter=1500,learning_rate=0.03,max_leaf_nodes=127,min_samples_leaf=40"
export SETSEL_GBM="max_iter=400,learning_rate=0.05,max_leaf_nodes=31,min_samples_leaf=40"
START=${START:-refine}
case $START in refine|setsel|chain|stack) ;; *) echo "START must be refine, setsel, chain or stack"; exit 2 ;; esac

for d in "" -cnn -cnn-sel; do
  test -d $E/$SRC$d || { echo "STOP: no eval/$SRC$d"; exit 1; }
  [ -e $E/$P$d ] || ln -s $E/$SRC$d $E/$P$d
done
for d in $SRC:$P $SRC-cnn:$P-cnn $SRCTS:$TS; do
  test -d $S/${d%%:*} || { echo "STOP: no subs/${d%%:*}"; exit 1; }
  [ -e $S/${d##*:} ] || ln -s $S/${d%%:*} $S/${d##*:}
done
read T OV DUP B <<< $(python -c "import json; j=json.load(open('$E/$P-cnn-sel/selector.json')); print(j['thr'], j['ov'], j['dup'], round(j['score'], 4))")
[ "$DUP" = "1" ] || { echo "STOP: selector rule is not P(dup) NMS"; exit 1; }
echo "== POOL$N: selector thr $T P(dup) $OV, b12 $B; refine.py $REF_ARGS"

if [ "$START" = refine ]; then
echo "== POOL$N refine stage $(date -u +%H:%M) UTC"
python experiments/refine.py $P-cnn-sel --map $V $REF_ARGS --out $P-cnnsel-ref6 | tail -2
python experiments/compare_modes.py $SRC-cnnsel-ref6 $P-cnnsel-ref6 || true
python experiments/refine.py $TS --map $V $REF_ARGS --split test --out $TS-ref6 | tail -2
python experiments/check_sub.py $S/$TS-ref6/submission.csv.zip
fi

if [ "$START" = refine ] || [ "$START" = setsel ]; then
echo "== POOL$N set-aware $(date -u +%H:%M) UTC"
bash pipeline/post_v7c.sh $P $TS
python experiments/compare_modes.py sx-$SRC-merged-ref6 sx-$P-merged-ref6 || true
fi

if [ "$START" != stack ]; then
P=$P TS=$TS TAG=p$N INC=sx-$SRC-r1-r3 bash pipeline/chain_r1r3.sh
echo "== POOL$N chain done $(date -u +%H:%M) UTC"
python experiments/compare_modes.py sx-$SRC-r1-r3 sx-$P-r1-r3 || true
fi

B="sx-$P-r1-r3 sx-v4-pool14e-r1-r3 sx-v4-pool12-r1-r3 sx-v4-pool11-r1-r3 v19lb12-split v15b12-split" \
T="${TS}-r1x-r3 v4p14ecnn-r1x-r3 v4p12cnn-r1x-r3 v4p11cnn-r1x-r3 v19l-split v15-split" \
OLD="x8p14m_all415 x8p14m_all415a x8p14m_lockbox x9p14m_all415 x9p14m_all415a x9p14m_lockbox" \
N=$N PREV=14m bash experiments/stack_pool.sh
python experiments/short_wells.py merge v4p$N-r9 short2-ref6 v4p$N-r9-s2
python experiments/check_sub.py $S/v4p$N-r9-s2/submission.csv.zip
echo "== POOL$N DONE $(date -u +%H:%M) UTC"
