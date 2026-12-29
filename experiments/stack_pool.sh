#!/usr/bin/env bash
set -euo pipefail
: "${N:?new pool number}" "${PREV:?previous pool number}"
D=$ROGII_DATA/rounds; LOCK=$D/lockbox-v4-pool8.txt; WELLS=$D/x9_all415/wells.csv; S=$D/tmp_p$N
C0=sx-v4-pool$N-r1-r3; T0=v4p${N}cnn-r1x-r3
B=${B:-"$C0 sx-v4-pool$PREV-r1-r3 sx-v4-pool11-r1-r3 sx-v4-pool10-r1-merged-ref6 v15b12-split v16b12-split"}
T=${T:-"$T0 v4p${PREV}cnn-r1x-r3 v4p11cnn-r1x-r3 v4p10cnn-r1x v15-split v16-split"}
POOL=v4-pool$N
B12_ONLY=${B12_ONLY:-}; TAGX=${TAGX:-}
[ -z "$B12_ONLY" ] || [ -n "$TAGX" ] || { echo "STOP: B12_ONLY needs TAGX (the screen's name)"; exit 1; }
POOLN=$N; N=$N$TAGX; S=$D/tmp_p$N
OLD=${OLD:-}
export JOBS=16
echo "== STACK p$N (prev p$PREV); b12 chains: $B"
echo "   test chains: $T"
[ "$(echo $B | wc -w)" = 6 ] || { echo "STOP: need 6 b12 chains"; exit 1; }
[ -n "$B12_ONLY" ] || [ "$(echo $T | wc -w)" = 6 ] || { echo "STOP: need 6 test chains"; exit 1; }

FREED=""
avail() { df --output=avail -BG /data | tail -1 | tr -dc 0-9; }
space() {
  local f
  f=$(avail)
  if [ "$f" -lt "$1" ] && [ -z "$FREED" ] && [ -n "$OLD" ]; then
    echo "under $1 GB free: deleting superseded intermediates: $OLD"
    for d in $OLD; do rm -rf "${D:?}/$d"; done
    FREED=1
    f=$(avail)
  fi
  echo "disk free ${f} GB"
  if [ "$f" -lt "$1" ]; then echo "STOP: under $1 GB free"; exit 1; fi
}

if [ -n "${WAIT_FOR:-}" ]; then while tmux has-session -t "=$WAIT_FOR" 2>/dev/null; do sleep 60; done; fi
mkdir -p $S
if [ -z "$B12_ONLY" ]; then
for f in eval/$C0 subs/$T0; do
  [ -f "$ROGII_DATA/$f/submission.csv.zip" ] || { echo "STOP: no $f"; exit 1; }
done
python experiments/check_sub.py $ROGII_DATA/subs/$T0/submission.csv.zip
echo "== GATE pool$N-r1-r3 vs pool$PREV-r1-r3 (all 415, official)"
python experiments/score_wells.py $WELLS sx-v4-pool$PREV-r1-r3 $C0 | tee $S/gate.txt
echo "-- lock-box"
python experiments/score_wells.py $LOCK sx-v4-pool$PREV-r1-r3 $C0 || true
# NOGATE=1: report only (a chain fitted on full-scan b12 pools scores below a crop-fitted one on b12 by
# construction: its verdict is the board)
if [ -z "${NOGATE:-}" ]; then python experiments/gate_check.py $S/gate.txt; fi
fi

echo "== STAGE 1: WINDOW CHOICE (round 7 port)"; space 12
python experiments/winextract.py $D/win${N}_all415 --chains $B
python experiments/winextract.py $D/win${N}_lockbox --chains $B --wells $LOCK
python -B experiments/stage_r7/port.py --train $D/win${N}_all415 --out $S/w_all415
mkdir -p $D/r7p${N}_all415; cp $S/w_all415/choice.parquet $D/r7p${N}_all415/
echo "== WIN ALL 415 vs chain 0"; python experiments/stage_win_score.py --data $D/win${N}_all415 $D/r7p${N}_all415/choice.parquet
echo "== WIN LOCK-BOX vs chain 0"; python experiments/stage_win_score.py --data $D/win${N}_lockbox $D/r7p${N}_all415/choice.parquet
python experiments/winassemble.py sx-v4-p$N-r7win --chains $B --choice $D/r7p${N}_all415/choice.parquet
if [ -z "$B12_ONLY" ]; then
python experiments/winextract.py $D/win${N}_test --split test --chains $T
python -B experiments/stage_r7/port.py --train $D/win${N}_all415 --apply $D/win${N}_test --out $S/w_test
mkdir -p $D/r7p${N}_test; cp $S/w_test/choice.parquet $D/r7p${N}_test/
python experiments/winassemble.py v4p$N-r7win --split test --chains $T --choice $D/r7p${N}_test/choice.parquet
python experiments/check_sub.py $ROGII_DATA/subs/v4p$N-r7win/submission.csv.zip
fi
rm -rf $D/win${N}_test $D/win${N}_all415 $D/win${N}_lockbox

echo "== STAGE 2: CURVE EDITS (round 8 before-cap port)"; space 10
python experiments/xchain_extract.py $D/x8p${N}_all415 --base sx-v4-p$N-r7win --chains $B --jobs 40
python experiments/xchain_subset.py $D/x8p${N}_all415 $D/x8p${N}_lockbox --wells $LOCK
bash experiments/stage_r9/mklinks.sh $D/x8p${N}_all415 $D/x8p${N}_all415a b12 > /dev/null
time python -B experiments/stage_r8/port_before_cap.py --train $D/x8p${N}_all415a --out $S/e_all415
mkdir -p $D/r8p${N}_all415; cp $S/e_all415/edits.parquet $D/r8p${N}_all415/
echo "== R8 ALL 415"; python experiments/stage_x8_score.py $D/r8p${N}_all415/edits.parquet --data $D/x8p${N}_all415
echo "== R8 LOCK-BOX"; python experiments/stage_x8_score.py $D/r8p${N}_all415/edits.parquet --data $D/x8p${N}_lockbox
python experiments/xchain_assemble.py sx-x8-p${N}r8 --base sx-v4-p$N-r7win --chains $B \
  --edits $D/r8p${N}_all415/edits.parquet --merge
if [ -z "$B12_ONLY" ]; then
python experiments/xchain_extract.py $D/x8p${N}_test --split test --base v4p$N-r7win --chains $T --jobs 32
bash experiments/stage_r9/mklinks.sh $D/x8p${N}_test $D/x8p${N}_testa test > /dev/null
time python -B experiments/stage_r8/port_before_cap.py --train $D/x8p${N}_all415a --apply $D/x8p${N}_testa --out $S/e_test
mkdir -p $D/r8p${N}_test; cp $S/e_test/edits.parquet $D/r8p${N}_test/
python experiments/xchain_assemble.py v4p$N-r8 --split test --base v4p$N-r7win --chains $T \
  --edits $D/r8p${N}_test/edits.parquet --merge
python experiments/check_sub.py $ROGII_DATA/subs/v4p$N-r8/submission.csv.zip
rm -rf $D/x8p${N}_test $D/x8p${N}_testa
fi

echo "== STAGE 3: CURVE EDITS (round 9 localized port, $POOL tracings)"; space 18
export R9_POOL=$POOL
python experiments/xchain_extract.py $D/x9p${N}_all415 --base sx-x8-p${N}r8 --chains $B $POOL --jobs 40
python experiments/xchain_subset.py $D/x9p${N}_all415 $D/x9p${N}_lockbox --wells $LOCK
bash experiments/stage_r9/mklinks.sh $D/x9p${N}_all415 $D/x9p${N}_all415a b12 > /dev/null
if [ -z "$B12_ONLY" ]; then
python experiments/xchain_extract.py $D/x9p${N}_test --split test --base v4p$N-r8 --chains $T $POOL --jobs 32
bash experiments/stage_r9/mklinks.sh $D/x9p${N}_test $D/x9p${N}_testa test > /dev/null
fi
( time python experiments/stage_r9/port_localized.py --train $D/x9p${N}_all415a --out $D/r9p${N}_all415 ) \
  > $D/r9p${N}_all415.log 2>&1 &
P1=$!
S1=0; S2=1
if [ -z "$B12_ONLY" ]; then
( time python experiments/stage_r9/port_localized.py --train $D/x9p${N}_all415a --apply $D/x9p${N}_testa \
    --out $D/r9p${N}_test ) > $D/r9p${N}_test.log 2>&1 &
P2=$!
S2=0
wait $P2 || S2=$?
fi
wait $P1 || S1=$?
for f in r9p${N}_all415 r9p${N}_test; do echo "-- $f"; grep -E "Wrote|Traceback|Error|^real" $D/$f.log 2>/dev/null || true; done
C9="$B $POOL"; T9="$T $POOL"
if [ $S1 = 0 ]; then
  echo "== R9 ALL 415"; python experiments/stage_x8_score.py $D/r9p${N}_all415/edits.parquet --data $D/x9p${N}_all415
  echo "== R9 LOCK-BOX"; python experiments/stage_x8_score.py $D/r9p${N}_all415/edits.parquet --data $D/x9p${N}_lockbox
  python experiments/xchain_assemble.py sx-x9-p${N}r9 --base sx-x8-p${N}r8 --chains $C9 \
    --edits $D/r9p${N}_all415/edits.parquet --merge
  echo "== OFFICIAL LOCK-BOX: previous stack (sx-x9-p${PREV}r9) vs the p$N stack"
  python experiments/score_wells.py $LOCK sx-x9-p${PREV}r9 sx-v4-p$N-r7win sx-x8-p${N}r8 sx-x9-p${N}r9 || true
  echo "== OFFICIAL ALL 415"
  python experiments/score_wells.py $WELLS sx-x9-p${PREV}r9 sx-v4-p$N-r7win sx-x8-p${N}r8 sx-x9-p${N}r9 || true
else
  tail -n 20 $D/r9p${N}_all415.log
fi
if [ $S2 = 0 ]; then
  python experiments/xchain_assemble.py v4p$N-r9 --split test --base v4p$N-r8 --chains $T9 \
    --edits $D/r9p${N}_test/edits.parquet --merge
  python experiments/check_sub.py $ROGII_DATA/subs/v4p$N-r9/submission.csv.zip
elif [ -z "$B12_ONLY" ]; then
  tail -n 20 $D/r9p${N}_test.log
fi
rm -rf $D/r9p${N}_all415/curve-fit-* $D/r9p${N}_test/curve-fit-* $D/x9p${N}_testa $D/x9p${N}_test
if [ -n "$B12_ONLY" ] && [ -z "${KEEP_X:-}" ]; then
  rm -rf $D/x8p${N}_all415 $D/x8p${N}_all415a $D/x8p${N}_lockbox $D/x9p${N}_all415 $D/x9p${N}_all415a $D/x9p${N}_lockbox
fi
echo "STACK p$N DONE"
