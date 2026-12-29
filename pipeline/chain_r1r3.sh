#!/usr/bin/env bash
set -euo pipefail
cd ~/rogii
: "${P:?pool name}" "${TS:?test selector name}" "${TAG:?short tag for rounds dirs}" "${EMB:?embedding run dir}"
D=$ROGII_DATA/rounds
D4=$ROGII_DATA/kaggle_outputs/rogii-unet/20261120T115526Z
REFMAP=${REFMAP:-$D4}   # the map refine.py routes on (2026-12-02: v19l's maps beat v4's at the refine stage)
REF_ARGS=${REF_ARGS:-"--thr 160 --wide 6 --h 2"}
LOCK=${LOCK:-$D/lockbox-v4-pool8.txt}
INC=${INC:-sx-v4-pool8-r1-r3}
read T OV DUP <<< $(python -c "import json; j=json.load(open('$ROGII_DATA/eval/$P-cnn-sel/selector.json')); print(j['thr'], j['ov'], j['dup'])")
[ "$DUP" = "1" ] || { echo "STOP: selector rule for $P is not P(dup) NMS"; exit 1; }
echo "== $P: selector thr $T, P(dup) $OV; refine map $REFMAP"
export SETSEL_POOL=$P-cnn SETSEL_SEL=$P-cnn-sel SETSEL_REF=$P-cnnsel-ref6 SETSEL_TAG=-$P SETSEL_THR=$T SETSEL_DTHR=$OV
export SETSEL_TEST_SEL=$TS SETSEL_TEST_REF=$TS-ref6 OMP_NUM_THREADS=8
START=${START:-r1}
case $START in r1|r1test|r3|r3port) ;; *) echo "START must be r1, r1test, r3 or r3port"; exit 2 ;; esac

if [ "$START" = r1 ]; then
echo "== r1 (joint_marginal) on $P"
python experiments/stage_extract.py $D/all415_$TAG --all-wells
python experiments/stage_r1/port.py --train $D/all415_$TAG --out $D/r1_all415_$TAG
python experiments/stage_verify.py $D/all415_$TAG $LOCK --add $D/r1_all415_$TAG/add.parquet \
  --withdraw $D/r1_all415_$TAG/withdraw.parquet --name joint_marginal_$TAG
python experiments/stage_r1/deploy.py b12 $D/r1_all415_$TAG sx-$P-r1
python experiments/refine.py sx-$P-r1-extras --map $REFMAP $REF_ARGS --occ sx-$P-r1-fixed \
  --out sx-$P-r1-extras-ref6 | tail -1
python experiments/merge_parts.py eval sx-$P-r1-fixed sx-$P-r1-extras-ref6 sx-$P-r1-merged-ref6
python experiments/compare_modes.py sx-v4-pool8-r1-merged-ref6 sx-$P-r1-merged-ref6 || true
fi

if [ "$START" = r1 ] || [ "$START" = r1test ]; then
echo "== r1 test"
python experiments/stage_r1/deploy.py test-extract $D/test_$TAG
python experiments/stage_r1/port.py --train $D/all415_$TAG --apply $D/test_$TAG --out $D/r1_test_$TAG
python experiments/stage_r1/deploy.py test $D/r1_test_$TAG $TS-r1
python experiments/refine.py $TS-r1-extras --map $REFMAP $REF_ARGS --split test --occ $TS-r1-fixed \
  --out $TS-r1-extras-ref6 | tail -1
python experiments/merge_parts.py subs $TS-r1-fixed $TS-r1-extras-ref6 $TS-r1x
python experiments/check_sub.py $ROGII_DATA/subs/$TS-r1x/submission.csv.zip
fi
if [ "${STOP:-}" = r1 ]; then echo "== CHAIN_R1R3 STOP after r1 ($P)"; exit 0; fi

if [ "$START" != r3port ]; then
echo "== r3 geometry extracts"
python experiments/stage_geom.py extract sx-$P-r1-merged-ref6 $D/geom_all415_$TAG --pool $P --emb $EMB --probs $D4 \
  --fixed sx-$P-r1-fixed --wells $D/all415_$TAG/wells.csv --jobs 24
python experiments/stage_geom.py extract $TS-r1x $D/geom_test_$TAG --split test --pool $P --emb $EMB --probs $D4 \
  --fixed $TS-r1-fixed --jobs 24
fi
echo "== r3 curve tables (final + pool curves of the extracts' wells)"
python experiments/stage_geom.py curves sx-$P-r1-merged-ref6 $D/geom_all415_$TAG --pool $P
python experiments/stage_geom.py curves $TS-r1x $D/geom_test_$TAG --pool $P --split test
S=/dev/shm/r3_$TAG
mkdir -p $S $D/r3_all415_$TAG $D/r3_test_$TAG
echo "== r3 port on b12 (all 415, OOF) + lock-box report"
python experiments/stage_r3/port.py --train $D/geom_all415_$TAG --out $S/all415
cp $S/all415/cut.parquet $D/r3_all415_$TAG/cut.parquet
python experiments/stage_geom.py verify $D/geom_all415_$TAG $LOCK $D/r3_all415_$TAG/cut.parquet --name r3_$TAG
python experiments/stage_geom.py apply sx-$P-r1-merged-ref6 $D/r3_all415_$TAG/cut.parquet sx-$P-r1-r3
python experiments/compare_modes.py $INC sx-$P-r1-r3 || true
echo "== r3 test"
python experiments/stage_r3/port.py --train $D/geom_all415_$TAG --apply $D/geom_test_$TAG --out $S/test
cp $S/test/cut.parquet $D/r3_test_$TAG/cut.parquet
python experiments/stage_geom.py apply $TS-r1x $D/r3_test_$TAG/cut.parquet $TS-r1x-r3 --split test
python experiments/check_sub.py $ROGII_DATA/subs/$TS-r1x-r3/submission.csv.zip
rm -rf $S
df -h / | tail -1
echo "== CHAIN_R1R3 DONE ($P): compare $INC vs sx-$P-r1-r3 above; submit subs/$TS-r1x-r3 if better"
