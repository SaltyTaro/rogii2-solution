# Sourced by every stage. The scripts were written against fixed locations, so keep them (see the Dockerfile):
#   code in ~/rogii, competition data and all outputs in /data/rogii, the full-scan twin of batch 12 in /data/rogii_f
set -euo pipefail
cd ~/rogii
export ROGII_DATA=/data/rogii ROGII_MAIN=/data/rogii FULL_ROOT=/data/rogii_f
export K=$ROGII_DATA/kaggle_outputs A=$ROGII_DATA/kaggle_outputs/aws KIN=$ROGII_DATA/kin
export D3=$K/rogii-unet/20261120T024622Z       # maps "v3" (ResNet-34, one class)
export D4=$K/rogii-unet/20261120T115526Z       # maps "v4" (+ curve-count classes)
export V=$A/rogii-infer-e9btlast-1129-0734     # maps, counts, embedding tables of the best model (v19l)
export LOCK=$ROGII_DATA/rounds/lockbox-v4-pool8.txt WELLS=$ROGII_DATA/rounds/x9_all415/wells.csv
# hyper-parameters of the gradient-boosted selectors, the same for every pool in this package
export SEL_GBM="max_iter=1500,learning_rate=0.03,max_leaf_nodes=127,min_samples_leaf=40"
export SETSEL_GBM="max_iter=400,learning_rate=0.05,max_leaf_nodes=31,min_samples_leaf=40"
export SWAP_CUTOFF=0 QUICK=1 NOCNN=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-32}
export PYTHONPATH="$PWD:$PWD/pipeline:$PWD/experiments:$ROGII_DATA${PYTHONPATH:+:$PYTHONPATH}"
E=$ROGII_DATA/eval; S=$ROGII_DATA/subs
have() { [ -s "$1" ]; }                         # a finished output is not made again
sub() { echo "$1/submission.csv.zip"; }
# gpu_in DIR name=path ...: a private input folder of links (the networks look their inputs up by file name)
gpu_in() {
  local d=$1; shift; mkdir -p "$d"
  ln -sfn $ROGII_DATA/kaggle_ds/train-zone "$d/rogii-train-zone"
  ln -sfn $ROGII_DATA/kaggle_ds/train-count "$d/rogii-train-count"
  ln -sfn $KIN/test "$d/rogii-test"; ln -sfn $KIN/b12full "$d/b12full"
  local x; for x in "$@"; do ln -sfn "${x#*=}" "$d/${x%%=*}"; done
}
# a crashed run must not look finished: the next start then continues from its last checkpoint
failed() { rm -f "$2/infer_stats.json"; echo "run $1 failed, see $2/run.log"; exit 1; }
# SUPPLIED=/data/rogii/supplied: use our checkpoints (WEIGHTS.csv) and only infer; unset: train
export SUPPLIED=${SUPPLIED:-}
keep() { local d="${@: -1}" f; for f in "${@:1:$#-1}"; do [ -e "$d/$(basename "$f")" ] || cp "$f" "$d/"; done; }   # copy, never overwrite
given() { [ -n "$SUPPLIED" ] && have "$SUPPLIED/$1"; }
take() { if given "$1" && ! have "$2"; then mkdir -p "$(dirname "$2")"; cp "$SUPPLIED/$1" "$2"; fi; }   # supplied file -> its place
# unet RUN OUTDIR [name=path ...]: one run of kernels/unet/unet.py on one GPU (24+ GB; we used an L40S, 48 GB)
unet() {
  local run=$1 out=$2 py=${UNET_PY:-kernels/unet/unet.py} n x=(); n=$(basename "$2"); shift 2
  if have "$out/infer_stats.json"; then echo "$run: done"; return; fi
  gpu_in "$KIN/in_$run" "$@"; mkdir -p "$out"
  if given $n/best.pt; then
    keep $SUPPLIED/$n/*.pt "$out"
    case $run in full|holdout|embed|embed9bt) echo '{}' > "$out/infer_stats.json"; return ;; esac   # only their weights are used
    ln -sfn "$out/best.pt" "$KIN/in_$run/supplied.pt"; x=(ROGII_WEIGHTS=supplied.pt)
    if [ -n "${UNET_PY:-}" ]; then ln -sfn "$out/best.pt" "$KIN/in_$run/best.pt"; x=(ROGII_RUN=infer); fi
  fi
  env ROGII_ENV=aws ROGII_SESSION_H=${ROGII_SESSION_H:-9.1} ROGII_RUN=$run "${x[@]}" KAGGLE_INPUT=$KIN/in_$run KAGGLE_OUT=$out \
    python $py 2>&1 | tee "$out/run.log" || failed $run "$out"
}
# retrace RUN OUTDIR name=path ...: one run of kernels/retrace/retrace.py on one GPU
retrace() {
  local run=$1 out=$2 n x=(); n=$(basename "$2"); shift 2
  if have "$out/infer_stats.json"; then echo "$run: done"; return; fi
  gpu_in "$KIN/in_rt_$run" "$@"; mkdir -p "$out"
  if given $n/last.pt; then
    keep $SUPPLIED/$n/*.pt "$out"; ln -sfn "$out/last.pt" "$KIN/in_rt_$run/supplied.pt"; x=(RETRACE_WEIGHTS=supplied.pt)
  fi
  env ROGII_ENV=aws ROGII_SESSION_H=${ROGII_SESSION_H:-10} RETRACE_RUN=$run "${x[@]}" KAGGLE_INPUT=$KIN/in_rt_$run KAGGLE_OUT=$out \
    python kernels/retrace/retrace.py 2>&1 | tee "$out/run.log" || failed $run "$out"
}
