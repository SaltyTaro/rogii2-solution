#!/usr/bin/env bash
# Fit or replay the second coverage model on the two intermediate traces.
set -euo pipefail
mode=${1:?Pass fit or replay}
out=$(realpath -m "${2:?Pass a new output directory}")
models=$(realpath "${3:?Pass a model directory}")
apex=$(realpath "${4:?Pass the output of apex.sh}")
spectrum=$(realpath "${5:?Pass the output of spectrum.sh}")
cache=$(realpath "$(cat "$spectrum/scratch.txt")")
test -d "$cache/style1/test"
test -d "$cache/pens1/validation"
case "$mode" in fit|replay) ;; *) exit 2 ;; esac
mkdir "$out"
cd "$(dirname "$0")/../.."
code=experiments/dec18
data=${ROGII_DATA:-/data/rogii}
export PYTHONPATH="$PWD/$code:$PWD/experiments/dec17:$PWD/experiments:$data:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
scratch=$(mktemp -d "${CACHE_PARENT:-/dev/shm}/crest.XXXXXXXXX")
echo "Crest scratch space in $scratch"
recipe=conservative
labels=()
if [[ $mode = fit ]]; then
    python "$code/pairs.py" "$apex/validation.zip" "$out/pairs" --jobs 21
    labels=(--pairs "$out/pairs")
fi
for split in validation test; do
    date -u
    opts=()
    input="$scratch/$split/index"
    pred="$scratch/$split/pred"
    if [[ $split = validation ]]; then
        file=validation.zip
        python "$code/history.py" "$apex/$file" "$input" "${labels[@]}" --jobs 17
        for k in 0 1 2; do
            python "$code/contour_net.py" "$input" "$pred" --history --models "$models/c2-$k.pt" \
                --mode "$mode" --fold "$k" --threads 14 --width 96 --batch 104 --epochs 10 \
                --gamma .65 --seed 45277 --partition 7413 > "$out/fold-$k.log" 2>&1 &
            pid[$k]=$!
            if [[ ${SERIAL_FOLDS:-0} = 1 ]]; then wait "${pid[$k]}"; fi
        done
        if [[ ${SERIAL_FOLDS:-0} != 1 ]]; then
            for k in 0 1 2; do wait "${pid[$k]}"; done
        fi
        python "$code/contour_net.py" "$input" "$pred" --history --mode reserved \
            --models "$models/c2-"{0,1,2}.pt --threads 16 --batch 112
    else
        file=submission.csv.zip
        opts=(--test)
        bash "$code/history_test.sh" "$apex/$file" "$scratch/$split" "$models" "$out"
    fi
    python "$code/contour_apply.py" "$apex/$file" "$input" "$pred" --recipes "$recipe" \
        --jobs 20 --write --save "$scratch/$file" "${opts[@]}"
    sha256sum "$scratch/$file" | tee -a "$out/geometry.sha256"
    python "$code/pen_apply.py" "$scratch/$file" "$cache/pen$split" "$cache/style1/$split" \
        "$cache/pens1/$split" --purity .98 --recipes pickup --jobs 20 --write \
        --save "$out/$file" "${opts[@]}"
    sha256sum "$out/$file" | tee -a "$out/outputs.sha256"
    python - "$scratch" "$split" <<'PY'
import sys
from pathlib import Path
root=Path(sys.argv[1]).resolve(strict=True)
folder=root/sys.argv[2]
if folder.parent!=root or folder.resolve()!=folder:
    raise ValueError(folder)
for p in folder.rglob("*.npy"):
    if p.resolve()!=p or not p.is_file() or len(p.relative_to(folder).parts)>3:
        raise ValueError(p)
    p.unlink()
PY
done
date -u
echo "Completed crest predictions in $out"
