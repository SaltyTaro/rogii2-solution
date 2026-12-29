#!/usr/bin/env bash
# Replay or refit the colour refinement on the persistent d17-dual and d17-align archives.
set -euo pipefail
mode=${1:?First argument must be fit or replay}
out=$(realpath -m "${2:?Supply a new output directory}")
source_models=$(realpath "${3:?Supply the directory with dense.pt and family.csv}")
case "$mode" in
    replay) models=$source_models ;;
    fit) models="$out/models" ;;
    *) echo "Expected fit or replay" >&2; exit 2 ;;
esac
mkdir "$out"
cd "$(dirname "$0")/../.."
export ROGII_DATA=${ROGII_DATA:-/data/rogii}
export ROGII_MAIN=${ROGII_MAIN:-$ROGII_DATA}
export PYTHONPATH="$PWD/experiments/dec17:$PWD/experiments:$PWD/pipeline:$ROGII_DATA${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
code=experiments/dec17
scratch=$(mktemp -d "${CACHE_PARENT:-/dev/shm}/ink.XXXXXXXXX")
cache=${ALIGN_CACHE:-$scratch/align}
echo "Using temporary files under $scratch"
family="$source_models/family.csv"
stems=(ink inkb)
sha256sum "$family" "$source_models/dense.pt" \
    "$ROGII_DATA"/{eval,subs}/{d17-dual,d17-align}/submission.csv.zip > "$out/inputs.sha256"
python "$code/test_dec17.py"
audit=$(basename "$scratch")
if [[ $mode = fit ]]; then
    mkdir "$models"
    python -u experiments/lossaudit.py table d17-align --out "$audit" --jobs 28 > "$out/anchor.log"
fi

for tag in validation test; do
    opts=()
    predict=()
    labels=(--features-only)
    if [[ $tag = validation ]]; then
        result="$out/validation.zip"
        predict=(--reserved)
        if [[ $mode = fit ]]; then labels=(--audit "$audit"); fi
    else
        opts=(--test)
        result="$out/submission.csv.zip"
    fi

    if [[ -z ${ALIGN_CACHE:-} ]]; then
        python -u "$code/groups.py" "$cache/group" --name d17-dual "${opts[@]}" --jobs 18
        python -u "$code/dense.py" "$cache/group" "$cache/high" --jobs 16 --tags "$tag"
        python -u "$code/views.py" "$cache/high" "$source_models/dense.pt" "$cache/$tag" \
            --tag "$tag" --offsets 0 --threads 22 --batch 16
    fi
    folder="$scratch/$tag"
    python -u "$code/ink.py" d17-align "$cache" "$cache/$tag" "$family" "$folder" \
        "${opts[@]}" "${labels[@]}" --jobs 16
    probs=()
    for name in "${stems[@]}"; do
        dest="$scratch/$tag-$name"
        probs+=("$dest")
        if [[ $tag = validation ]]; then
            if [[ $name = ink ]]; then
                params=(--width 96 --epochs 14 --partition 77117 --seed 7841)
            else
                params=(--width 80 --epochs 18 --partition 91101 --seed 8083)
            fi
            if [[ $mode = replay ]]; then params+=(--apply --replay); fi
            for fold in 0 1 2; do
                python -u "$code/localize.py" "$folder" "$dest" --models "$models/$name-$fold.pt" \
                    --fold "$fold" --threads 18 --batch 64 --sparse "${params[@]}"
            done
        fi
        python -u "$code/localize.py" "$folder" "$dest" --models "$models/$name-"{0,1,2}.pt \
            --threads 18 --batch 64 --apply "${predict[@]}"
    done
    python -u "$code/ink_apply.py" d17-align "$folder" "${probs[@]}" --jobs 18 \
        --methods wide --write --save "$result" "${opts[@]}"
done

python - "$scratch/validation" "$models" "$out/models.json" "${stems[@]}" <<'PY'
from pathlib import Path
import json
import sys
import checkpoints
import wells as w
roster = w.roster(w.truth().index)
available = {p.parent.name for p in Path(sys.argv[1]).glob("*/meta.npy")}
eligible = available & set(roster[~roster.reserved].index)
records = []
for stem in sys.argv[4:]:
    records.extend(checkpoints.cross_fit(Path(sys.argv[2]), stem, eligible))
Path(sys.argv[3]).write_text(json.dumps(records, indent=2)+"\n")
PY
python -u "$code/verify.py" compare d17-align "$out/validation.zip" --save "$out/comparison.csv" --jobs 18
python -u "$code/verify.py" validate d17-align "$out/submission.csv.zip" --lateral --save "$out/manifest.json" --jobs 18
python -u "$code/evidence.py" "$out/comparison.csv" d17-align "$out/validation.zip" \
    --manifest "$out/manifest.json" --test "$out/submission.csv.zip" --save "$out/evidence.json"
sha256sum "$out/validation.zip" "$out/submission.csv.zip" > "$out/outputs.sha256"
echo "Finished colour refinement in $out"
