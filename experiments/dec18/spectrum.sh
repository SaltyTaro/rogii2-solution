#!/usr/bin/env bash
# Continue from sector.sh using its prediction cache and both parent ZIPs.
set -euo pipefail
mode=${1:?Pass fit or replay}
out=$(realpath -m "${2:?Pass a new output directory}")
models=$(realpath "${3:?Pass a model directory}")
sector=$(realpath "${4:?Pass the sector output directory}")
case "$mode" in fit|replay) ;; *) exit 2 ;; esac
mkdir "$out"
cd "$(dirname "$0")/../.."
code=experiments/dec18
data=${ROGII_DATA:-/data/rogii}
export PYTHONPATH="$PWD/$code:$PWD/experiments/dec17:$PWD/experiments:$data:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
scratch=$(realpath "$(cat "$sector/scratch.txt")")
test -f "$sector/pens/validation.zip"
test -f "$sector/pens/submission.csv.zip"
test -d "$scratch/high/test"
test -d "$scratch/paired/validation"
echo "Sector files in $scratch"
# Keep the original files intact, including caches supplied to a replay.
work=$(mktemp -d "${CACHE_PARENT:-/dev/shm}/spectrum.XXXXXXXXX")
echo "$work" > "$out/scratch.txt"
for name in group high old paired pens1 penvalidation pentest; do
    ln -s "$scratch/$name" "$work/$name"
done

if [[ $mode = fit ]]; then
    python "$code/style_net.py" "$scratch/pen" "$models/style1.pt"
    python "$code/style_net.py" "$scratch/pen" "$models/prism.pt" --prism \
        --width 16 --batch 15 --threads 11 --rows 304 --steps 7600 --seed 37222
    python "$code/pairs.py" "$sector/pens/validation.zip" "$out/audit"
fi
for tag in validation test; do
    date -u
    if [[ $tag = validation ]]; then
        opts=()
        name=validation.zip
        infer=reserved
        style_threads=22
        labels=(--features-only)
        if [[ $mode = fit ]]; then labels=(--audit "$out/audit"); fi
    else
        opts=(--test)
        name=submission.csv.zip
        infer=test
        style_threads=15
        labels=(--features-only)
    fi
    for model in style1 prism; do
        threads=$style_threads
        if [[ $model = prism ]]; then threads=11; fi
        python "$code/style_net.py" "$work/high" "$work/$model/$tag" --model "$models/$model.pt" \
            --tag "$tag" --threads "$threads"
    done
    for model in f1 f2; do
        context=()
        src="$work/$tag/$model-profiles"
        dest="$work/$tag/$model"
        params=(--width 96 --batch 56 --epochs 16)
        if [[ $model = f1 ]]; then
            params+=(--outer 0.24 --seed 51495 --partition 1837)
        else
            context=(--context "$work/style1")
            params+=(--outer 0.04 --seed 8976 --partition 3387)
        fi
        python "$code/focus.py" "$sector/pens/$name" "$work" "$src" --before "$sector/ribbon/$name" \
            "${opts[@]}" "${context[@]}" "${labels[@]}" --jobs 13
        args=("$code/ribbon_net.py" "$src" "$dest" --focus)
        if [[ $tag = validation ]]; then
            for k in 0 1 2; do
                python "${args[@]}" --mode "$mode" --models "$models/$model-$k.pt" --fold "$k" \
                    --threads 11 "${params[@]}" > "$out/$model-$k.log" 2>&1 &
                pid[$k]=$!
                if [[ ${SERIAL_FOLDS:-0} = 1 ]]; then wait "${pid[$k]}"; fi
            done
            if [[ ${SERIAL_FOLDS:-0} != 1 ]]; then
                for k in 0 1 2; do wait "${pid[$k]}"; done
            fi
        fi
        python "${args[@]}" --models "$models/$model-"{0,1,2}.pt --mode "$infer" --threads 16
    done
    python "$code/compose.py" "$sector/pens/$name" "$work" --ribbon "$sector/ribbon/$name" \
        --models style1 pens1 --fallback .98 --plans pickup+vote --prism toward --field fine \
        --folder "$work/$tag/f2-profiles" --probs "$work/$tag/f2" "$work/$tag/f1" \
        --jobs 18 --write "${opts[@]}" --save "$out/$name"
    sha256sum "$out/$name" | tee -a "$out/outputs.sha256"
    # Release only this run's intermediate prediction arrays.
    python - "$work" "$tag" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1]).resolve(strict=True)
tag = sys.argv[2]
if tag not in ("validation","test"):
    raise ValueError(tag)
for p in (root/tag).rglob("*.npy"):
    if p.resolve()!=p or not p.is_file() or len(p.relative_to(root).parts)>4:
        raise ValueError(p)
    p.unlink()
PY
done
date -u
echo "Completed spectrum predictions in $out"
