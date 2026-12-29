#!/usr/bin/env bash
# Rebuild the two updates following d18-contour. All outputs stay local.
set -euo pipefail
mode=${1:?Pass fit or replay}
out=$(realpath -m "${2:?Pass a new output directory}")
models=$(realpath "${3:?Pass a model directory}")
contour=$(realpath "${4:?Pass the output of contour.sh}")
case "$mode" in fit|replay) ;; *) exit 2 ;; esac
mkdir "$out"
mkdir "$out/ribbon" "$out/pens"
cd "$(dirname "$0")/../.."
data=${ROGII_DATA:-/data/rogii}
code=experiments/dec18
prev=experiments/dec17
export PYTHONPATH="$PWD/$code:$PWD/$prev:$PWD/experiments:$data:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
scratch=$(mktemp -d "${CACHE_PARENT:-/dev/shm}/sector.XXXXXXXXX")
echo "Sector scratch space in $scratch"
echo "$scratch" > "$out/scratch.txt"
base="$data/dec17/dense.pt"
test -f "$base"
test -f "$data/dec17/family.csv"
# This only releases training and prediction arrays created in our private
# scratch directory. Never follow a reused cache outside that directory.
release_arrays() {
    python - "$scratch" "$@" <<'PY'
from pathlib import Path
import sys
root=Path(sys.argv[1]).resolve(strict=True)
for entry in sys.argv[2:]:
    d=root/entry
    if d==root or d.resolve()!=d or not d.is_relative_to(root):
        raise ValueError(d)
    for p in d.rglob("*.np*"):
        if p.resolve()!=p or p.suffix not in {".npy",".npz"} or not p.is_file():
            raise ValueError(p)
        p.unlink()
PY
}

labels=(--features-only)
if [[ $mode = fit ]]; then
    if [[ -n ${INPUT_STRIPS:-} ]]; then echo "Use a fresh cache for fit" >&2; exit 2; fi
    python "$prev/groups.py" "$scratch/group"
    python "$prev/dense.py" "$scratch/group" "$scratch/high" --tags train
    python "$code/coherent.py" "$scratch" "$base" "$models/coherent.pt"
    cp "$scratch/group/train.csv" "$models/sector-training.csv"
    release_arrays group/b{01..11} high/b{01..11}
    python "$code/pens.py" "$scratch" "$scratch/pen" --jobs 25
    python "$code/coherent_roster.py" "$models" "$scratch/pen"
    python "$code/pen_net.py" "$scratch/pen" "$models/coherent.pt" "$models/pens1.pt"
    audit="$contour/audit"
    if [[ ! -f "$audit/pred.parquet" ]]; then
        audit="$out/audit"
        python "$code/pairs.py" d17-ink "$audit" > "$out/audit.log"
    fi
    labels=(--audit "$audit")
elif [[ -n ${INPUT_STRIPS:-} ]]; then
    input=$(realpath "$INPUT_STRIPS")
    for d in group high old; do
        test -d "$input/$d/test"
        test -d "$input/$d/validation"
        ln -s "$input/$d" "$scratch/$d"
    done
fi

for tag in validation test; do
    date -u
    echo "Building $tag"
    opts=()
    threads=22
    name=validation.zip
    if [[ $tag = test ]]; then
        opts=(--test)
        threads=13
        name=submission.csv.zip
    fi
    if [[ -z ${INPUT_STRIPS:-} ]]; then
        python "$prev/groups.py" "$scratch/group" --name d17-ink "${opts[@]}" --jobs 18
        python "$prev/dense.py" "$scratch/group" "$scratch/high" --jobs 15 --tags "$tag"
        for view in original reflect reverse both; do
            orient=()
            case "$view" in
                reflect) orient=(--reflect) ;;
                reverse) orient=(--reverse) ;;
                both) orient=(--reverse --reflect) ;;
            esac
            python "$prev/groupnet.py" "$scratch/high" "$base" --tag "$tag" --threads 16 --batch 16 \
                --out "$scratch/old/$tag/$view" "${orient[@]}"
        done
    fi
    python "$prev/views.py" "$scratch/high" "$models/coherent.pt" "$scratch/paired/$tag" --tag "$tag"
    python "$code/ribbons.py" d17-ink "$scratch" "$scratch/band" "${opts[@]}" "${labels[@]}" --jobs 14
    for model in r1 r2; do
        args=("$code/ribbon_net.py" "$scratch/band" "$scratch/$model")
        if [[ $tag = validation ]]; then
            params=()
            if [[ $model = r2 ]]; then
                params=(--width 96 --batch 56 --epochs 16 --outer 0.15 --seed 81631 --partition 3387)
            fi
            for k in 0 1 2; do
                python "${args[@]}" --models "$models/$model-$k.pt" --fold "$k" --threads 11 \
                    --mode "$mode" "${params[@]}" > "$out/ribbon/$model-$k.log" 2>&1 &
                pid[$k]=$!
            done
            for k in 0 1 2; do wait "${pid[$k]}"; done
            infer=reserved
        else
            infer=test
        fi
        python "${args[@]}" --mode "$infer" --models "$models/$model-"{0,1,2}.pt --threads 22
    done
    python "$code/ribbon_apply.py" "$contour/$name" "$scratch/band" "$scratch/r1" "$scratch/r2" \
        --anchor d17-ink --recipes reach --blends conditional --jobs 20 --write "${opts[@]}" \
        --save "$out/ribbon/$name"
    sha256sum "$out/ribbon/$name" | tee -a "$out/outputs.sha256"
    release_arrays band r1 r2
    python "$code/pens.py" "$scratch" "$scratch/pen$tag" "--$tag" --jobs 16
    python "$prev/views.py" "$scratch/high" "$models/pens1.pt" "$scratch/pens1/$tag" \
        --tag "$tag" --threads "$threads"
    python "$code/pen_apply.py" "$out/ribbon/$name" "$scratch/pen$tag" "$scratch/pens1/$tag" \
        --recipes toward --jobs 19 --write "${opts[@]}" --save "$out/pens/$name"
    sha256sum "$out/pens/$name" | tee -a "$out/outputs.sha256"
done
date -u
echo "Completed sector tracing in $out"
