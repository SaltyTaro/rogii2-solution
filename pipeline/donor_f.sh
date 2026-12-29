#!/usr/bin/env bash
set -euo pipefail
cd ~/rogii
MAIN=/data/rogii
export ROGII_DATA=${ROOT:-/data/rogii_f}
R=$ROGII_DATA
K=$R/kaggle_outputs
V=$K/aws/rogii-infer-e9btlast-1129-0734
P=${P:?pool name}; TS=${TS:?test selector name}
FEATMAP=$K/${FEATMAP:-aws/rogii-infer-e9btlast-1129-0734}
REFMAP=$K/${REFMAP:-aws/rogii-infer-e9btlast-1129-0734}
ORDER="pool sel setsel chain"
START=${START:-pool}; STOP=${STOP:-chain}
idx() { local i=0; for s in $ORDER; do [ "$s" = "$1" ] && { echo $i; return; }; i=$((i + 1)); done; echo "bad step $1" >&2; exit 2; }
on() { [ "$(idx "$1")" -ge "$(idx "$START")" ] && [ "$(idx "$1")" -le "$(idx "$STOP")" ]; }
export OMP_NUM_THREADS=${THREADS:-32} SWAP_CUTOFF=0 QUICK=1 NOCNN=1
export SEL_GBM="max_iter=1500,learning_rate=0.03,max_leaf_nodes=127,min_samples_leaf=40"
export SETSEL_GBM="max_iter=400,learning_rate=0.05,max_leaf_nodes=31,min_samples_leaf=40"
export SEL_DROP=$R/sel_drop.txt
echo "== DONOR $P ($TS) in $R: features $FEATMAP, refine map $REFMAP $(date -u +%H:%M) UTC"

if on pool; then
  mkdir -p $R/eval/$P $R/subs/$P
  if [ -n "${COPY:-}" ]; then   # the same pieces as another pool of this root (b12) and of the main root (test)
    cp $R/eval/$COPY/submission.csv.zip $R/eval/$COPY/n_a.csv $R/eval/$P/
    cp $MAIN/subs/$COPYT/submission.csv.zip $MAIN/subs/$COPYT/n_a.csv $R/subs/$P/
  else
    : "${SRCB:?b12 sources after v4-plain v4-layers (eval/ of this root)}" "${SRCT:?test sources (subs/ of the main root)}"
    for s in v4-plain v4-layers $SRCT; do   # the main root's test decodes, read-only links
      [ -e $R/subs/$s ] || ln -s $MAIN/subs/$s $R/subs/$s
    done
    python pipeline/pool_curves.py v4-plain v4-layers $P --b-modes RGB --extra $SRCB --cap 1000
    python pipeline/pool_curves.py v4-plain v4-layers $P --split test --b-modes RGB --extra $SRCT --cap 1000
  fi
  python pipeline/rescore.py features $P --probs $FEATMAP | tail -2
  python pipeline/selector.py prep $P | tail -2
  python experiments/embfeat.py $P $P-cnn --split b12 --emb $V | tail -2
  python pipeline/rescore.py features $P --split test --probs $FEATMAP | tail -2
  python pipeline/selector.py prep $P --split test | tail -2
  python experiments/embfeat.py $P $P-cnn --split test --emb $V | tail -2
fi

if on sel; then
  echo "== SELECTOR cv + refine, test apply + refine $(date -u +%H:%M) UTC"
  EMB=$V REFMAP=$REFMAP bash pipeline/post_v7b_sel.sh $P $TS
  python experiments/score_wells.py $R/wells_b12.txt v4-pool14f-cnnsel-ref6 $P-cnnsel-ref6 || true
fi

if on setsel; then
  echo "== SET-AWARE $(date -u +%H:%M) UTC"
  EMB=$V REFMAP=$REFMAP bash pipeline/post_v7c.sh $P $TS
fi

if on chain; then
  echo "== CHAIN r1 + r3 $(date -u +%H:%M) UTC"
  START=r1 STOP= P=$P TS=$TS TAG=${TAG:-$(echo $P | sed 's/v4-pool/p/')} INC=sx-v4-pool14f-r1-r3 EMB=$V REFMAP=$REFMAP \
    bash pipeline/chain_r1r3.sh
  python experiments/score_wells.py $R/wells_b12.txt sx-v4-pool14f-r1-r3 sx-$P-r1-r3 || true
fi
echo "== DONOR $P DONE through $STOP $(date -u +%H:%M) UTC"
