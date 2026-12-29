#!/usr/bin/env bash
# Recreate the intermediate traces from the two Spectrum archives.
set -euo pipefail
mode=${1:?Pass fit or replay}
out=$(realpath -m "${2:?Pass a new output directory}")
models=$(realpath "${3:?Pass a model directory}")
spectrum=$(realpath "${4:?Pass the Spectrum output directory}")
case "$mode" in fit|replay) ;; *) exit 2 ;; esac
mkdir "$out"
cd "$(dirname "$0")/../.."
code=experiments/dec18
data=${ROGII_DATA:-/data/rogii}
export PYTHONPATH="$PWD/$code:$PWD/experiments/dec17:$PWD/experiments:$data:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
scratch=$(mktemp -d "${CACHE_PARENT:-/dev/shm}/apices.XXXXXXXXX")
echo "Apex scratch space in $scratch"
for split in validation test; do
    date -u
    echo "$split"
    src="$scratch/$split"
    probs="$scratch/$split-scores"
    labels=()
    opts=()
    if [[ $split = validation ]]; then
        file=validation.zip
        inference=reserved
        if [[ $mode = fit ]]; then
            python "$code/pairs.py" "$spectrum/$file" "$out/pairs" --jobs 15
            labels=(--pairs "$out/pairs")
        fi
    else
        file=submission.csv.zip
        inference=test
        opts=(--test)
    fi
    python "$code/apices.py" "$spectrum/$file" "$src" --jobs 15 "${labels[@]}" "${opts[@]}"
    if [[ $split = validation ]]; then
        for k in 0 1 2; do
            python "$code/apex_net.py" "$src" "$probs" --models "$models/a1-$k.pt" \
                --mode "$mode" --fold "$k" --threads 11 > "$out/fold-$k.log" 2>&1 &
            pid[$k]=$!
            if [[ ${SERIAL_FOLDS:-0} = 1 ]]; then wait "${pid[$k]}"; fi
        done
        if [[ ${SERIAL_FOLDS:-0} != 1 ]]; then
            for k in 0 1 2; do wait "${pid[$k]}"; done
        fi
    fi
    python "$code/apex_net.py" "$src" "$probs" --models "$models/a1-"{0,1,2}.pt --mode "$inference" --threads 16
    python "$code/apex_apply.py" "$spectrum/$file" "$src" "$probs" --policies strict \
        --jobs 15 --write --save "$out/$file" "${opts[@]}"
    sha256sum "$out/$file" | tee -a "$out/outputs.sha256"
    python - "$scratch" "$src" "$probs" <<'PY'
import sys
from pathlib import Path
root=Path(sys.argv[1]).resolve(strict=True)
for item in sys.argv[2:]:
    folder=Path(item).resolve(strict=True)
    if folder.parent!=root:
        raise ValueError(folder)
    for p in folder.rglob("*.npy"):
        if p.resolve()!=p or not p.is_file() or len(p.relative_to(folder).parts)>2:
            raise ValueError(p)
        p.unlink()
PY
done
date -u
echo "Completed apex predictions in $out"
