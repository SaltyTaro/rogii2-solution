#!/usr/bin/env bash
# Apply the image-view correction to a pair of d17-dual archives.
set -euo pipefail
val=$(realpath "${1:?Supply the d17-dual validation ZIP}")
test=$(realpath "${2:?Supply the d17-dual test ZIP}")
family=$(realpath "${3:?Supply family.csv from run.sh}")
model=$(realpath "${4:?Supply the dense.pt checkpoint}")
out=$(realpath -m "${5:?Supply a new output directory}")
mkdir "$out"
cd "$(dirname "$0")/../.."
export ROGII_DATA=${ROGII_DATA:-/data/rogii}
export ROGII_MAIN=${ROGII_MAIN:-$ROGII_DATA}
export PYTHONPATH="$PWD/experiments/dec17:$PWD/experiments:$PWD/pipeline:$ROGII_DATA${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
code=experiments/dec17
scratch=$(mktemp -d "${CACHE_PARENT:-/dev/shm}/align.XXXXXXXXX")
echo "Using temporary files under $scratch"
sha256sum "$val" "$test" "$family" "$model" > "$out/inputs.sha256"
python "$code/test_dec17.py"

for tag in validation test; do
    if [[ $tag = validation ]]; then
        name=$val
        result="$out/validation.zip"
        opts=()
    else
        name=$test
        result="$out/submission.csv.zip"
        opts=(--test)
    fi
    python -u "$code/groups.py" "$scratch/group" --name "$name" "${opts[@]}" --jobs 18
    python -u "$code/dense.py" "$scratch/group" "$scratch/high" --jobs 16 --tags "$tag"
    python -u "$code/views.py" "$scratch/high" "$model" "$scratch/$tag" --tag "$tag" \
        --offsets 0 --threads 22 --batch 16
    python -u "$code/reconcile.py" "$name" "$scratch" "$scratch/$tag" "$family" --jobs 16 \
        --gain 2 --sigma 3 --threshold 1.6 --write --save "$result" "${opts[@]}"
done
python -u "$code/verify.py" compare "$val" "$out/validation.zip" --save "$out/comparison.csv" --jobs 18
python -u "$code/verify.py" validate "$test" "$out/submission.csv.zip" --lateral --save "$out/manifest.json" --jobs 18
python -u "$code/evidence.py" "$out/comparison.csv" "$val" "$out/validation.zip" \
    --manifest "$out/manifest.json" --test "$out/submission.csv.zip" --save "$out/evidence.json"
sha256sum "$out/validation.zip" "$out/submission.csv.zip" > "$out/outputs.sha256"
echo "Finished d17-align in $out"
