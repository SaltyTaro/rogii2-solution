#!/usr/bin/env bash
# Fit three folds on development wells or replay their held-out predictions.
set -euo pipefail
net=$1
src=$2
tag=$3
threads=$4
shift 4
mode=${FIT_MODE:-fit}
case "$mode" in fit|replay) ;; *) exit 2 ;; esac
pids=()
for i in 0 1 2; do
    python "$net" "$src" "$T/$tag" --mode "$mode" --fold "$i" --threads "$threads" --models "$U/$tag-$i.pt" "$@" &
    pids+=($!)
done
for i in "${pids[@]}"; do wait "$i"; done
python "$net" "$src" "$T/$tag" --mode reserve --threads 17 --models "$U/$tag-"{0,1,2}.pt "$@"
test "$(find "$T/$tag" -name '*.npy' | wc -l)" = "${FOLD_COUNT:-415}"
