#!/usr/bin/env bash
set -euo pipefail
cd ~/rogii
MAIN=/data/rogii
ROOT=${ROOT:?the alternative root, e.g. /data/rogii_h}
WELLS=${WELLS:-both}
P=${P:-v4-pool14h}; TS=${TS:-v4p14hcnn}; MS=${MS:-0}
A=$MAIN/kaggle_outputs/aws; O=$MAIN/kaggle_outputs/rogii-unet
declare -A Z=(
  [v4]=$O/20261120T115526Z [v3]=$O/20261120T024622Z
  [v13]=$A/rogii-embed6c-1126-0027 [v14]=$A/rogii-embed7c-1126-1602 [v15]=$A/rogii-embed7ct-1127-0652
  [v16]=$A/rogii-embed8s-1127-0656 [v17]=$A/rogii-embed9st-1128-1220 [v18]=$A/rogii-embed8b-1128-1302
  [v19l]=$A/rogii-infer-e9btlast-1129-0734
)
ORDER="root decode pool sel test setsel chain export"
START=${START:-root}; STOP=${STOP:-sel}
XP=${XP:-$P}; XT=${XT:-$TS}   # the names the export gives this root's files in the main root
TP=${TP:-v4-pool14x}          # the main root's test pool (grp_ms=40 decodes of the deployed models)
LOCALF=${LOCALF:-0}
EXTRA=${EXTRA:-"v3-thr160 v3-layers v13b12-split v14b12-split v15b12-split v16b12-split v17b12-split v18b12-split"}
if [ "$LOCALF" = 1 ]; then TPC=${TPC:-v4-pool14xl-cnn}; export SEL_NOFEAT=pieces_in_window,len_rank,len_share; fi
TPC=${TPC:-$TP-cnn}           # ... and its table with the embedding features (subs/$TPC)
idx() { local i=0; for s in $ORDER; do [ "$s" = "$1" ] && { echo $i; return; }; i=$((i + 1)); done; echo "bad step $1" >&2; exit 2; }
on() { [ "$(idx "$1")" -ge "$(idx "$START")" ] && [ "$(idx "$1")" -le "$(idx "$STOP")" ]; }
idx "$START" > /dev/null; idx "$STOP" > /dev/null
K=$ROOT/kaggle_outputs
V=$K/aws/rogii-infer-e9btlast-1129-0734
export OMP_NUM_THREADS=32 SWAP_CUTOFF=0 QUICK=1 NOCNN=1
export SEL_GBM="max_iter=1500,learning_rate=0.03,max_leaf_nodes=127,min_samples_leaf=40"
export SETSEL_GBM="max_iter=400,learning_rate=0.05,max_leaf_nodes=31,min_samples_leaf=40"

if on root; then
  echo "== ROOT $ROOT ($WELLS) $(date -u +%H:%M) UTC"
  python pipeline/hx_root.py build $ROOT --wells $WELLS ${FULL:+--full}
  for k in "${!Z[@]}"; do
    hx="HX_$k"; hx=${!hx:-}
    if [ "$WELLS" != b12 ] && [ -z "$hx" ]; then
      if [ "${PARTIAL:-0}" = 1 ]; then echo "PARTIAL: no HX_$k yet"; continue; fi
      echo "STOP: HX_$k (the held-out run's folder) is not set"; exit 1
    fi
    fu="FULL_$k"; fu=${!fu:-}
    if [ -n "${FULL:-}" ] && [ -z "$fu" ]; then
      if [ "${PARTIAL:-0}" = 1 ]; then echo "PARTIAL: no FULL_$k yet"; continue; fi
      echo "STOP: FULL_$k (the full-frame run's folder) is not set"; exit 1
    fi
    python pipeline/hx_root.py maps $ROOT "${Z[$k]#$MAIN/kaggle_outputs/}" --b12 "${Z[$k]}" ${hx:+--hx "$hx"}       ${fu:+--full "$fu"}
  done
  for n in v4-pool14m-cnn-sel v4-pool14m-cnnsel-ref6 sx-v4-pool14m-merged-ref6 sx-v4-pool14m-r1-merged-ref6 \
           sx-v4-pool14m-r1-r3; do
    ln -sfn $MAIN/eval/$n $ROOT/eval/ref-$n
  done
fi
export ROGII_DATA=$ROOT

if on decode; then
  echo "== DECODE (grp_ms $MS) $(date -u +%H:%M) UTC"
  G="method=group emb_w=5 emb_gate=1.5 emb_split=1 grp_gate=1.5 grp_dy=128 grp_rgate=1.5 grp_fill=100 grp_ms=$MS"
  dec() {   # source key, output name, map dir (relative to kaggle_outputs), eval_b12.py arguments
    local k=$1 n=$2 d=$3 hx="HX_$1" fu="FULL_$1"; shift 3
    if [ "$WELLS" != b12 ] && [ -z "${!hx:-}" ]; then echo "PARTIAL: $n waits for HX_$k"; return; fi
    if [ -n "${FULL:-}" ] && [ -z "${!fu:-}" ]; then echo "PARTIAL: $n waits for FULL_$k"; return; fi
    if [ -f $ROOT/eval/$n/submission.csv.zip ]; then echo "$n: exists, skipped"; return; fi
    # DEC_WORKERS: fewer decode processes (default 62; full scans take ~1.7 GB each: 100+ GB at 62)
    python pipeline/eval_b12.py probs "$K/$d" --thr 160 --name $n ${DEC_WORKERS:+--workers $DEC_WORKERS} "$@" | sed -n '1,1p'
  }
  dec v4 v4-plain rogii-unet/20261120T115526Z
  dec v4 v4-layers rogii-unet/20261120T115526Z --set layers=1
  dec v3 v3-thr160 rogii-unet/20261120T024622Z
  dec v3 v3-layers rogii-unet/20261120T024622Z --set layers=1
  for d in v13 v14 v15 v16 v17 v18 v19l; do
    X=""; case $d in v14|v19l) ;; *) X="split_gate=1.0" ;; esac   # each decoder's own best config (post_v8.sh)
    dec $d ${d}b12-split "${Z[$d]#$MAIN/kaggle_outputs/}" --emb --set $G $X
  done
fi

if on pool; then
  echo "== POOL $P $(date -u +%H:%M) UTC"
  python pipeline/pool_curves.py v4-plain v4-layers $P --b-modes RGB --extra $EXTRA --cap 1000
  python pipeline/rescore.py features $P --probs $V | tail -2
  python pipeline/selector.py prep $P | tail -2
  python experiments/embfeat.py $P $P-cnn --split b12 --emb $V | tail -2
  if [ "$LOCALF" = 1 ]; then python experiments/localfeat.py $P-cnn $P-cnn | tail -1; fi
  python experiments/label_broken.py $P-cnn --write $ROOT/sel_drop.txt
fi
if [ "${DROP:-1}" = 1 ] && [ -s $ROOT/sel_drop.txt ]; then
  export SEL_DROP=$ROOT/sel_drop.txt
  echo "SEL_DROP: $(wc -w < $SEL_DROP) wells with broken labels stay out of the fits"
fi

if on sel; then
  echo "== SELECTOR cv + refine $(date -u +%H:%M) UTC"
  B12_ONLY=1 EMB=$V REFMAP=$V bash pipeline/post_v7b_sel.sh $P $TS
  echo "== the 415 b12 wells: pool14m (main root) vs $P ($WELLS) at the selector and at the refine stage"
  python experiments/score_wells.py $ROOT/wells_b12.txt ref-v4-pool14m-cnn-sel $P-cnn-sel
  python experiments/score_wells.py $ROOT/wells_b12.txt ref-v4-pool14m-cnnsel-ref6 $P-cnnsel-ref6
  echo "-- lock-box"
  python experiments/score_wells.py $ROOT/rounds/lockbox-v4-pool8.txt ref-v4-pool14m-cnnsel-ref6 $P-cnnsel-ref6
fi

if on test; then
  echo "== TEST side: pool $TP of the main root as $P $(date -u +%H:%M) UTC"
  for d in "" -cnn; do
    mkdir -p $ROOT/subs/$P$d
    if [ -z "$d" ]; then T_=$TP; else T_=$TPC; fi
    chmod a-w $MAIN/subs/$T_/* 2>/dev/null || true   # nothing here may write through a link into the main root
    # the inputs only: selector_test_q.parquet and dup_pairs.parquet there are caches of the main root's b12 fit
    # (experiments/setsel_test.py test_scores reuses them when they exist)
    for f in submission.csv.zip n_a.csv pieces_test.parquet pairs_test.parquet; do
      ln -sfn "$(readlink -f $MAIN/subs/$T_/$f)" $ROOT/subs/$P$d/$f
    done
  done
  read T OV DUP <<< $(python -c "import json; j=json.load(open('$ROOT/eval/$P-cnn-sel/selector.json')); print(j['thr'], j['ov'], j['dup'])")
  [ "$DUP" = "1" ] || { echo "STOP: selector rule is not P(dup) NMS"; exit 1; }
  python pipeline/selector.py apply $P-cnn $P-cnn --key q --thr $T --dthr $OV --out $TS | tail -2
  python experiments/refine.py $TS --map $V --thr 160 --wide 6 --h 2 --split test --out $TS-ref6 | tail -2
  python experiments/check_sub.py $ROOT/subs/$TS-ref6/submission.csv.zip
fi

if on setsel; then
  echo "== SET-AWARE $(date -u +%H:%M) UTC"
  # experiments/setmodels/residual.py reads the root's scored windows (wells x 1,600-row windows with an annotated curve:
  # from the annotation alone) from eval/v4-pool4c/levers_windows.parquet, which experiments/levers.py writes
  if [ ! -f $ROOT/eval/v4-pool4c/levers_windows.parquet ]; then
    python experiments/levers.py $P-cnn-sel > /dev/null
    mkdir -p $ROOT/eval/v4-pool4c
    cp $ROOT/eval/$P-cnn-sel/levers_windows.parquet $ROOT/eval/v4-pool4c/
  fi
  EMB=$V REFMAP=$V bash pipeline/post_v7c.sh $P $TS
  python experiments/score_wells.py $ROOT/wells_b12.txt ref-sx-v4-pool14m-merged-ref6 sx-$P-merged-ref6
fi

if on chain; then
  echo "== CHAIN r1 + r3 $(date -u +%H:%M) UTC"
  # chain_r1r3.sh has its own START / STOP (r1, r1test, r3, r3port): never hand it this script's
  START=${CHAIN_START:-r1} STOP= P=$P TS=$TS TAG=p14h INC=ref-sx-v4-pool14m-r1-r3 EMB=$V REFMAP=$V bash pipeline/chain_r1r3.sh
  echo "== the 415 b12 wells: pool14m (main root) vs $P ($WELLS) after r1 and after r1 + r3"
  python experiments/score_wells.py $ROOT/wells_b12.txt ref-sx-v4-pool14m-r1-merged-ref6 sx-$P-r1-merged-ref6
  python experiments/score_wells.py $ROOT/wells_b12.txt ref-sx-v4-pool14m-r1-r3 sx-$P-r1-r3
  echo "-- lock-box"
  python experiments/score_wells.py $ROOT/rounds/lockbox-v4-pool8.txt ref-sx-v4-pool14m-r1-r3 sx-$P-r1-r3
fi

if on export; then
  echo "== EXPORT to the main root as $XP / $XT $(date -u +%H:%M) UTC"
  for n in "" -cnn-sel -cnnsel-ref6; do python pipeline/hx_root.py export $ROOT $P$n $XP$n; done
  for n in merged-ref6 r1-merged-ref6 r1-fixed r1-r3; do python pipeline/hx_root.py export $ROOT sx-$P-$n sx-$XP-$n; done
  for n in "" -ref6 -setsel-ref6x -r1x -r1-fixed -r1x-r3; do
    mkdir -p $MAIN/subs/$XT$n
    cp $ROOT/subs/$TS$n/submission.csv.zip $MAIN/subs/$XT$n/
  done
fi
echo "== POOL14H ($ROOT, $WELLS) DONE through $STOP $(date -u +%H:%M) UTC"
