#!/usr/bin/env bash
# The selector half of post_v7b.sh, for a pool whose CNN-feature pools exist (eval/POOL-cnn for b12, subs/POOL-cnn
# for test): selector cv (b12 OOF) -> eval/POOL-cnn-sel, spike refinement -> eval/POOL-cnnsel-ref6; the same selector
# on test -> subs/TESTSEL, refined -> subs/TESTSEL-ref6 (checked, not submitted). post_v7c.sh continues from there.
#   bash pipeline/post_v7b_sel.sh POOL TESTSEL
set -euo pipefail
cd ~/rogii
P=${1:?pool}
TS=${2:?test selector name}
D4=$ROGII_DATA/kaggle_outputs/rogii-unet/20261120T115526Z
REFMAP=${REFMAP:-$D4}   # the map refine.py routes on
REF_ARGS=${REF_ARGS:-"--thr 160 --wide 6 --h 2"}

python pipeline/selector.py cv $P-cnn --keys q --thr ${SEL_THR-0.5 0.55 0.6 0.65} --ov ${SEL_OV-0.5} --cross 0 \
    --dthr ${SEL_DTHR-0.4 0.5 0.6} --write $P-cnn-sel 2>&1 | grep -v "^key"
# selector.json: thr, and ov = the P(dup) cut-off when dup is 1 (else the plain overlap NMS cut-off)
read T OV DUP B <<< $(python -c "import json; j=json.load(open('$ROGII_DATA/eval/$P-cnn-sel/selector.json')); print(j['thr'], j['ov'], j['dup'], round(j['score'], 4))")
if [ "$DUP" = "1" ]; then NMS="--dthr $OV"; else NMS="--ov $OV"; fi
echo "best thr $T dup $DUP ov $OV b12 $B"
python experiments/refine.py $P-cnn-sel --map $REFMAP $REF_ARGS --out $P-cnnsel-ref6 | tail -2

# test submission file (not submitted); B12_ONLY=1 (a b12 screen) stops here
if [ -n "${B12_ONLY:-}" ]; then echo "== B12_ONLY: no test file"; exit 0; fi
python pipeline/selector.py apply $P-cnn $P-cnn --key q --thr $T $NMS --out $TS | tail -2
python experiments/refine.py $TS --map $REFMAP $REF_ARGS --split test --out $TS-ref6 | tail -2
python experiments/check_sub.py $ROGII_DATA/subs/$TS-ref6/submission.csv.zip
