#!/usr/bin/env bash
set -euo pipefail
cd ~/rogii
P=${1:-v4-pool5g}
TS=${2:-v4p5gcnn}
D4=$ROGII_DATA/kaggle_outputs/rogii-unet/20261120T115526Z
REFMAP=${REFMAP:-$D4}   # the map refine.py routes on
REF_ARGS=${REF_ARGS:-"--thr 160 --wide 6 --h 2"}
read T OV DUP <<< $(python -c "import json; j=json.load(open('$ROGII_DATA/eval/$P-cnn-sel/selector.json')); print(j['thr'], j['ov'], j['dup'])")
if [ "$DUP" != "1" ]; then echo "selector rule for $P is not P(dup) NMS (dup=$DUP): the set models assume it"; exit 1; fi
export SETSEL_POOL=$P-cnn SETSEL_SEL=$P-cnn-sel SETSEL_REF=$P-cnnsel-ref6 SETSEL_TAG=-$P${RUNTAG:-} SETSEL_THR=$T SETSEL_DTHR=$OV
export SETSEL_TEST_SEL=$TS SETSEL_TEST_REF=$TS-ref6
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
echo "== $P: selector thr $T, P(dup) $OV"

python experiments/setsel_test.py prep
python experiments/setmodels/residual.py --workers 48 2>&1 | grep -E "^b12|^test mix|^serialized|Error|Traceback"
python experiments/setmodels/withdraw.py 2>&1 | grep -E "^b12|^test mix|serialized|weighted|Error|Traceback"

# b12: rebuild from the OOF decisions, then refine the additions with the fixed part as occupancy
S=sx-$P${RUNTAG:-}
TO=$TS${RUNTAG:-}   # RUNTAG: a second set-aware run on the same pool (e.g. other SETSEL_GBM) under new names
python experiments/setsel_test.py check --split-out $S 2>&1 | tail -2
python experiments/refine.py $S-extras --map $REFMAP $REF_ARGS --occ $S-fixed --out $S-extras-ref6 | tail -1
python experiments/merge_parts.py eval $S-fixed $S-extras-ref6 $S-merged-ref6

# test
python experiments/setsel_test.py test --out $TO-ref6-setsel 2>&1 | tail -4
python experiments/refine.py $TO-ref6-setsel-extras --map $REFMAP $REF_ARGS --split test \
    --occ $TO-ref6-setsel-fixed --out $TO-ref6-setsel-extras-ref6 | tail -1
python experiments/merge_parts.py subs $TO-ref6-setsel-fixed $TO-ref6-setsel-extras-ref6 $TO-setsel-ref6x
python experiments/check_sub.py $ROGII_DATA/subs/$TO-setsel-ref6x/submission.csv.zip

# IDT=DIR: identity de-overlap (experiments/idtrim.py) with DIR's embedding tables, swept on b12, then on test with
# the best setting -> eval/$S-merged-ref6-idt, subs/$TS-setsel-ref6x-idt (checked, not submitted)
if [ -n "${IDT:-}" ]; then
  python experiments/idtrim.py $S-merged-ref6 --emb $IDT --out $S-merged-ref6-idt --gate 0.5 1.0 --margin 0 0.25 0.5 \
      --min-seg 10 30
  read IG IM IN <<< $(python -c "import json; j=json.load(open('$ROGII_DATA/eval/$S-merged-ref6-idt/idtrim.json')); print(j['gate'], j['margin'], j['min_seg'])")
  python experiments/idtrim.py $TO-setsel-ref6x --split test --emb $IDT --out $TO-setsel-ref6x-idt --gate $IG \
      --margin $IM --min-seg $IN
  python experiments/check_sub.py $ROGII_DATA/subs/$TO-setsel-ref6x-idt/submission.csv.zip
fi

echo "== b12 by scan mode: best 4-source chain (sx-merged-ref6, public 0.8084) vs $S-merged-ref6"
python experiments/compare_modes.py sx-merged-ref6 $S-merged-ref6 || true
python pipeline/diag_b12.py sx-merged-ref6 $S-merged-ref6 | grep -E "==|score|pairs|missed|spurious|pair_f|^1 |^2 |^3-4|^5-8|^9-16|^17" || true
echo "== POST_V7C DONE"
