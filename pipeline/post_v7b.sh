#!/usr/bin/env bash
set -euo pipefail
cd ~/rogii
O=$ROGII_DATA/kaggle_outputs/rogii-unet
D4=$O/20261120T115526Z
P=${1:-v4-pool5g}
SRC=${2:-v7-group}
TS=${3:-v4p5gcnn}

# B12_ONLY=1: a b12 screen of a pool (no test pool, no test file; NOCNN path only): selector + refine on b12
SPLITS="b12 test"; [ -n "${B12_ONLY:-}" ] && SPLITS="b12"
if [ -n "${B12_ONLY:-}" ] && [ -z "${NOCNN:-}" ]; then echo "B12_ONLY needs NOCNN=1"; exit 1; fi
# test pool in the b12 pool's source order, features, pairs
if [ -z "${B12_ONLY:-}" ]; then
python pipeline/pool_curves.py v4-plain v4-layers $P --split test --b-modes RGB --extra v3 v3-layers $SRC --cap ${CAP:-1000}
python pipeline/rescore.py features $P --split test --probs $D4 | tail -2
python pipeline/selector.py prep $P --split test | tail -2
fi

if [ -n "${NOCNN:-}" ]; then   # no strip CNN feature: $P-cnn = the plain pool (+ identity features with EMB)
  [ -n "${EMB:-}" ] || { echo "NOCNN=1 needs EMB (identity features)"; exit 1; }
  for s in $SPLITS; do python experiments/embfeat.py $P $P-cnn --split $s --emb $EMB; done
  if [ -n "${EMB2:-}" ]; then   # a second model's tables: identity features e_cov2 ... emb_dz2 next to the first's
    for s in $SPLITS; do python experiments/embfeat.py $P-cnn $P-cnn --split $s --emb $EMB2 --suffix 2; done
  fi
else
  # strip CNN feature (b11 strips of v5b11-uplain exist from the 4-source chain)
  python experiments/strips.py $P --probs $D4 --split b12
  python experiments/strips.py $P --probs $D4 --split test
  python experiments/stripcnn.py cv --train $P:b12 v5b11-uplain:b11 --epochs 4 --folds 5 --procs 5
  python experiments/stripcnn.py fit --train $P:b12 v5b11-uplain:b11 --test $P --epochs 4
  CX=$P-cnn
  if [ -n "${EMB:-}" ]; then CX=$P-cnnx; fi   # EMB: + identity features from DIR's embedding tables -> $P-cnn
  python experiments/addfeat.py $P $CX --split b12 --feat eval/$P/cnn_oof.parquet
  python experiments/addfeat.py $P $CX --split test --feat subs/$P/cnn_test.parquet
  if [ -n "${EMB:-}" ]; then
    for s in b12 test; do python experiments/embfeat.py $CX $P-cnn --split $s --emb $EMB; done
  fi
fi

# selector (b12 OOF), refinement, the test file (post_v7b_sel.sh)
bash pipeline/post_v7b_sel.sh $P $TS

echo "== b12 by scan mode: 4-source chain vs 5-source chain (both CNN selector + refine)"
python experiments/compare_modes.py cnnsel-ref6 $P-cnnsel-ref6 || true
python pipeline/diag_b12.py cnnsel-ref6 $P-cnnsel-ref6 | grep -E "==|score|pairs|missed|spurious|pair_f|^1 |^2 |^3-4|^5-8|^9-16|^17" || true
echo "== POST_V7B DONE"
