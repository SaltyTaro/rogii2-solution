#!/usr/bin/env bash
set -euo pipefail
mode=${1:?First argument must be fit or replay}
out=$(realpath -m "${2:?Provide a new output directory}")
case "$mode" in
    replay) models=$(realpath "${3:?Pass the saved model directory}") ;;
    fit) models="$out/models" ;;
    *) echo "Expected fit or replay" >&2; exit 2 ;;
esac
mkdir "$out"
if [[ $mode = fit ]]; then mkdir "$models"; fi
cd "$(dirname "$0")/../.."
code=experiments/dec18
prev=experiments/dec17
export ROGII_DATA=${ROGII_DATA:-/data/rogii}
export ROGII_MAIN=${ROGII_MAIN:-$ROGII_DATA}
export PYTHONPATH="$PWD/$code:$PWD/$prev:$PWD/experiments:$ROGII_DATA:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
CACHE_PARENT=$(realpath "${CACHE_PARENT:-/dev/shm}")
export CACHE_PARENT
# The full pipeline requires validation and test predictions.
export VALIDATION_ONLY=0
date -u
python "$prev/test_dec17.py"
python "$code/test_dec18.py"
bash "$code/contour.sh" "$mode" "$out/contour" "$models"
bash "$code/sector.sh" "$mode" "$out/sector" "$models" "$out/contour"
bash "$code/spectrum.sh" "$mode" "$out/spectrum" "$models" "$out/sector"
bash "$code/apex.sh" "$mode" "$out/apex" "$models" "$out/spectrum"
bash "$code/crest.sh" "$mode" "$out/crest" "$models" "$out/apex" "$out/spectrum"

python "$code/inventory.py" "$models" "$out/models.json" --folds c1 r1 r2 f1 f2 a1 c2 \
    --images coherent pens1 style1 prism \
    || echo "the record of the training wells was not written (no later step reads it)"
val=(d17-ink)
test=(d17-ink)
for stage in contour sector/ribbon sector/pens spectrum crest; do
    val+=("$out/$stage/validation.zip")
    test+=("$out/$stage/submission.csv.zip")
done
python "$prev/verify.py" compare "${val[@]}" --save "$out/validation.csv" --jobs 24
python "$prev/verify.py" validate "${test[@]}" --save "$out/test.json" --jobs 20
date -u
echo "Finished. Outputs in $out"
