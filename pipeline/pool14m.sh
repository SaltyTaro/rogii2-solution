#!/usr/bin/env bash
set -euo pipefail
cd ~/rogii
A=$ROGII_DATA/kaggle_outputs/aws
V=$A/rogii-infer-e9btlast-1129-0734       # v19l (embed9bt last.pt): maps, counts, embedding tables
P=${P:-v4-pool14m}; TS=${TS:-v4p14mcnn}; N=${N:-14m}; SRCP=v4-pool14e
E=$ROGII_DATA/eval; S=$ROGII_DATA/subs
export OMP_NUM_THREADS=32 SWAP_CUTOFF=0 QUICK=1 NOCNN=1 EMB=$V REFMAP=$V
export SEL_GBM="max_iter=1500,learning_rate=0.03,max_leaf_nodes=127,min_samples_leaf=40"
export SETSEL_GBM="max_iter=400,learning_rate=0.05,max_leaf_nodes=31,min_samples_leaf=40"
START=${START:-test}
case $START in test|setsel|chain|stack) ;; *) echo "START must be test, setsel, chain or stack"; exit 2 ;; esac

# the refine stage of this chain is the one on v19l's maps
if [ -d $E/$P-cnnsel-ref6v ]; then
  [ -d $E/$P-cnnsel-ref6 ] && mv $E/$P-cnnsel-ref6 $E/$P-cnnsel-ref6d4
  mv $E/$P-cnnsel-ref6v $E/$P-cnnsel-ref6
fi
for f in $P/pieces_b12.parquet $P-cnn/selector_oof.parquet $P-cnn/selector_dup_oof.parquet $P-cnn-sel/selector.json \
         $P-cnnsel-ref6/submission.csv.zip; do
  test -e $E/$f || { echo "STOP: no eval/$f"; exit 1; }
done
read T OV DUP B <<< $(python -c "import json; j=json.load(open('$E/$P-cnn-sel/selector.json')); print(j['thr'], j['ov'], j['dup'], round(j['score'], 4))")
[ "$DUP" = "1" ] || { echo "STOP: selector rule is not P(dup) NMS"; exit 1; }
echo "== POOL$N: selector thr $T P(dup) $OV, b12 $B; refine stage:"
python experiments/compare_modes.py $SRCP-cnnsel-ref6 $P-cnnsel-ref6 || true

if [ "$START" = test ]; then
echo "== POOL$N test side $(date -u +%H:%M) UTC"
mkdir -p $S/$P
for f in submission.csv.zip n_a.csv pairs_test.parquet; do ln -sf $S/$SRCP/$f $S/$P/$f; done
python pipeline/rescore.py features $P --split test --probs $V | tail -2
python experiments/embfeat.py $P $P-cnn --split test --emb $V | tail -2
k=2
for x in ${XEMB:-}; do
  python experiments/embfeat.py $P-cnn $P-cnn --split test --emb $x --suffix $k | tail -2
  k=$((k + 1))
done
python pipeline/selector.py apply $P-cnn $P-cnn --key q --thr $T --dthr $OV --out $TS | tail -2
python experiments/refine.py $TS --map $V --thr 160 --wide 6 --h 2 --split test --out $TS-ref6 | tail -2
python experiments/check_sub.py $S/$TS-ref6/submission.csv.zip
fi

if [ "$START" = test ] || [ "$START" = setsel ]; then
echo "== POOL$N set-aware $(date -u +%H:%M) UTC"
bash pipeline/post_v7c.sh $P $TS
python experiments/compare_modes.py sx-$SRCP-merged-ref6 sx-$P-merged-ref6 || true
fi

if [ "$START" != stack ]; then
P=$P TS=$TS TAG=p$N INC=sx-$SRCP-r1-r3 bash pipeline/chain_r1r3.sh
echo "== POOL$N chain done $(date -u +%H:%M) UTC"
python experiments/compare_modes.py sx-$SRCP-r1-r3 sx-$P-r1-r3 || true
fi

B="sx-$P-r1-r3 sx-$SRCP-r1-r3 sx-v4-pool12-r1-r3 sx-v4-pool11-r1-r3 v19lb12-split v15b12-split" \
T="${TS}-r1x-r3 v4p14ecnn-r1x-r3 v4p12cnn-r1x-r3 v4p11cnn-r1x-r3 v19l-split v15-split" \
OLD="x8p14e_all415 x8p14e_all415a x8p14e_lockbox x9p14e_all415 x9p14e_all415a x9p14e_lockbox x10_all415 x10_lockbox x10_search" \
N=$N PREV=14e bash experiments/stack_pool.sh
python experiments/short_wells.py merge v4p$N-r9 short2-ref6 v4p$N-r9-s2
python experiments/check_sub.py $S/v4p$N-r9-s2/submission.csv.zip
echo "== POOL$N DONE $(date -u +%H:%M) UTC"
