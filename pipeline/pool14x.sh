#!/usr/bin/env bash
set -euo pipefail
cd ~/rogii
A=$ROGII_DATA/kaggle_outputs/aws
V=$A/rogii-infer-e9btlast-1129-0734       # v19l (embed9bt last.pt): maps, counts, embedding tables
P=${P:-v4-pool14x}; TS=${TS:-v4p14xcnn}; BP=${BP:-v4-pool14m}; SFX=${SFX:--split-ms}
E=$ROGII_DATA/eval; S=$ROGII_DATA/subs
export OMP_NUM_THREADS=32 SWAP_CUTOFF=0 QUICK=1 NOCNN=1 EMB=$V REFMAP=$V
export SEL_GBM="max_iter=1500,learning_rate=0.03,max_leaf_nodes=127,min_samples_leaf=40"
SRC=""
for d in v13 v14 v15 v16 v17 v18; do
  test -e $S/$d$SFX/submission.csv.zip || { echo "STOP: no subs/$d$SFX"; exit 1; }
  SRC="$SRC $d$SFX"
done
read T OV DUP <<< $(python -c "import json; j=json.load(open('$E/$BP-cnn-sel/selector.json')); print(j['thr'], j['ov'], j['dup'])")
[ "$DUP" = "1" ] || { echo "STOP: selector rule is not P(dup) NMS"; exit 1; }
echo "== $P test side $(date -u +%H:%M) UTC: sources$SRC; selector fitted on eval/$BP-cnn, thr $T P(dup) $OV"
python pipeline/pool_curves.py v4-plain v4-layers $P --split test --b-modes RGB --extra v3 v3-layers $SRC --cap 1000
python pipeline/rescore.py features $P --split test --probs $V | tail -2
python pipeline/selector.py prep $P --split test | tail -2
python experiments/embfeat.py $P $P-cnn --split test --emb $V | tail -2
echo "== selector $(date -u +%H:%M) UTC"
python pipeline/selector.py apply $BP-cnn $P-cnn --key q --thr $T --dthr $OV --out $TS | tail -3
python experiments/refine.py $TS --map $V --thr 160 --wide 6 --h 2 --split test --out $TS-ref6 | tail -2
python experiments/check_sub.py $S/$TS-ref6/submission.csv.zip
echo "== $P REFINE STAGE DONE $(date -u +%H:%M) UTC"
