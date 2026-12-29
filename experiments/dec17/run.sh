#!/usr/bin/env bash
set -euo pipefail
mode=${1:?First argument must be fit or replay}
out=${2:?Second argument must be a new output directory}
case "$mode" in
    replay) models=${3:?Supply the directory of saved models} ;;
    fit) models="$out/models" ;;
    *) echo "Expected fit or replay" >&2; exit 2 ;;
esac
out=$(realpath -m "$out")
models=$(realpath -m "$models")
mkdir "$out"
if [[ $mode = fit ]]; then
    mkdir "$models"
fi
cd "$(dirname "$0")/../.."
export ROGII_DATA=${ROGII_DATA:-/data/rogii}
export ROGII_MAIN=${ROGII_MAIN:-$ROGII_DATA}
export PYTHONPATH="$PWD/experiments/dec17:$PWD/experiments:$PWD/pipeline:$ROGII_DATA${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
code=experiments/dec17
scratch=$(mktemp -d "${CACHE_PARENT:-/dev/shm}/d17.XXXXXXXXX")
audit=$(basename "$scratch")
echo "Using temporary files under $scratch"
val=rtb4-b41fjswz-bfy
test=rtb4t-b41fjswz-bfy
method=follow+f100+half+advance+yfine+consensus

# Large patch arrays can be released after inference. Preserve the vertex indices.
release_features() {
    python - "$scratch" "$@" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1]).resolve(strict=True)
for name in sys.argv[2:]:
    sub = (root/name).resolve(strict=True)
    if sub.parent!=root or name not in {"peaks","peakstest","steep","steept","fuse","fuset"}:
        raise ValueError(name)
    for idx in ("index.npy","meta.npy"):
        for meta in sub.glob("*/"+idx):
            for filename in ("x.npy","y.npy","distance.npy","input.npy"):
                item = meta.with_name(filename)
                if item.is_file() and item.resolve().is_relative_to(sub):
                    item.unlink()
PY
}

python "$code/test_dec17.py"
sha256sum "$ROGII_DATA/eval/$val/submission.csv.zip" "$ROGII_DATA/subs/$test/submission.csv.zip" > "$out/inputs.sha256"
python -u experiments/lossaudit.py table "$val" --out "$audit" --jobs 32 > "$out/anchor.log"

# Keep the development folds disjoint. For the reserve and test sets use all
# three models of a given kind. The peak model is refitted on development.
local_fit() {
    local id=$1 folder=$2 threads=$3 width=$4 epochs=$5 partition=$6 seed=$7
    shift 7
    for k in 0 1 2; do
        local opts=()
        if [[ $mode = replay ]]; then opts=(--apply --replay); fi
        python -u "$code/localize.py" "$scratch/$folder" "$scratch/loc$id" \
            --models "$models/m$id-$k.pt" --threads "$threads" --fold "$k" \
            --width "$width" --epochs "$epochs" --partition "$partition" --seed "$seed" \
            "${opts[@]}" "$@"
    done
}

local_predict() {
    local id=$1 folder=$2 suffix=$3 threads=$4
    local opts=()
    if [[ -z $suffix ]]; then opts=(--reserved); fi
    python -u "$code/localize.py" "$scratch/$folder" "$scratch/loc$id$suffix" \
        --models "$models/m$id-"{0,1,2}.pt --apply --threads "$threads" "${opts[@]}"
}

python -u "$code/peak_data.py" "$val" "$scratch/peaks" --audit "$audit" --jobs 28
for k in 0 1 2; do
    opts=()
    if [[ $mode = replay ]]; then opts=(--apply --replay); fi
    python -u "$code/peak_fit.py" "$scratch/peaks" "$scratch/tip1" \
        --threads 16 --fold "$k" --model "$models/peak1-$k.pt" "${opts[@]}"
done
if [[ $mode = fit ]]; then
    python -u "$code/peak_fit.py" "$scratch/peaks" "$scratch/tip1" \
        --threads 16 --fold -1 --model "$models/peak-full.pt"
fi
python -u "$code/peak_fit.py" "$scratch/peaks" "$scratch/tip1" \
    --threads 16 --apply --reserved --model "$models/peak-full.pt"
release_features peaks
python -u "$code/peak_data.py" "$test" "$scratch/peakstest" --test --jobs 20
python -u "$code/peak_fit.py" "$scratch/peakstest" "$scratch/tip1t" \
    --threads 16 --apply --model "$models/peak-full.pt"
release_features peakstest

python -u "$code/steep.py" "$val" "$scratch/steep" --audit "$audit" --jobs 24
local_fit y steep 12 48 7 1118 2711 --vertical
local_fit z steep 12 80 11 2161 11113 --vertical
for id in y z; do local_predict "$id" steep "" 17; done
release_features steep
python -u "$code/steep.py" "$test" "$scratch/steept" --test --jobs 21
for id in y z; do local_predict "$id" steept t 17; done
release_features steept

python -u "$code/strips.py" "$val" "$scratch/swap1" --audit "$audit" --jobs 32
local_fit 1 swap1 18 48 7 1712 812
local_fit 2 swap1 12 80 12 1907 1933
for id in 1 2; do local_predict "$id" swap1 "" 16; done
python -u "$code/strips.py" "$test" "$scratch/test1" --test --jobs 23
for id in 1 2; do local_predict "$id" test1 t 16; done

python -u "$code/groups.py" "$scratch/group"
python -u "$code/groups.py" "$scratch/group" --name "$val" --jobs 20
python -u "$code/groups.py" "$scratch/group" --name "$test" --test --jobs 22
python -u "$code/styles.py" "$scratch/group" --jobs 22 --save "$out/styles.csv" --out "$out/sector.csv"
python -u "$code/styles.py" "$scratch/group" --families --jobs 12 --save "$out/grouptype.csv" --out "$out/family.csv"
if [[ $mode = fit ]]; then
    python -u "$code/groupnet.py" "$scratch/group" "$models/joint.pt" \
        --steps 16000 --threads 24 --batch 16 --width 16 --seed 517
fi
for tag in validation test; do
    if [[ $tag = validation ]]; then
        first=jointVAL
        folder=swap1
        suffix=
        opts=()
    else
        first=jointTEST
        folder=test1
        suffix=t
        opts=(--test)
    fi
    group_predict() {
        local output=$1
        shift
        local nth=18
        if [[ $tag = test ]]; then nth=19; elif [[ $output = jointVAL ]]; then nth=20; fi
        python -u "$code/groupnet.py" "$scratch/group" "$models/joint.pt" --tag "$tag" \
            --out "$scratch/$output" --threads "$nth" --batch 16 "$@"
    }
    group_predict "$first"
    group_predict "${tag}reflect" --reflect
    group_predict "${tag}reverse" --reverse
    group_predict "${tag}both" --reflect --reverse
    python -u "$code/fusion.py" "$scratch/$folder" "$scratch/group/$tag" "$scratch/fuse$suffix" \
        "$scratch/$first" "$scratch/$tag"{reflect,reverse,both} --jobs 14 "${opts[@]}"
    if [[ $tag = validation ]]; then
        local_fit 3 fuse 14 80 12 1017 617 --sparse
        local_fit 4 fuse 12 96 18 3993 3121 --sparse
    fi
    local_predict 3 "fuse$suffix" "$suffix" 19
    local_predict 4 "fuse$suffix" "$suffix" 18
    release_features "fuse$suffix"
done

python "$code/checkpoints.py" "$scratch" "$models" --stems m1 m2 peak1 m3 m4 my mz --save "$out/models.json"
spec=(--methods "$method" --vertical y z --family-gate --fused 3 4 --sector "$out/sector.csv")
python -u "$code/finish.py" "$val" "$scratch" "${spec[@]}" --jobs 16 --write --save "$out/validation.zip"
python -u "$code/verify.py" compare "$val" "$out/validation.zip" --save "$out/comparison.csv"
python -u "$code/finish.py" "$test" "$scratch" "${spec[@]}" --jobs 19 --write --test --save "$out/submission.csv.zip"
python -u "$code/verify.py" validate "$test" "$out/submission.csv.zip" --save "$out/manifest.json" --jobs 18
python -u "$code/evidence.py" "$out/comparison.csv" "$val" "$out/validation.zip" \
    --manifest "$out/manifest.json" --test "$out/submission.csv.zip" --save "$out/evidence.json"
echo "Finished d17-polish in $out"
if [[ ${POLISH_ONLY:-0} = 1 ]]; then exit 0; fi

# A second network sees all scan rows and makes a prediction every two rows.
# The count logic stays fixed. The extra network only adjusts existing geometry.
mkdir "$out/dual"
if [[ $mode = fit ]]; then
    python -u "$code/dense.py" "$scratch/group" "$scratch/high" --jobs 15 --tags train validation test
    python -u "$code/groupnet.py" "$scratch/high" "$models/dense.pt" \
        --threads 26 --steps 20000 --batch 14 --width 16 --seed 1917 --full-pixels
else
    python -u "$code/dense.py" "$scratch/group" "$scratch/high" --jobs 15 --tags validation test
fi
python - "$scratch" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1]).resolve(strict=True)
for sub in ("group","high"):
    for i in range(1,12):
        folder = root/sub/f"b{i:02d}"
        for item in folder.glob("*.np[yz]"):
            if item.is_file() and item.resolve().is_relative_to(root):
                item.unlink()
PY
for tag in validation test; do
    if [[ $tag = validation ]]; then
        first=denseVAL
        prefix=denseV
        threads=22
    else
        first=denseTEST
        prefix=denseT
        threads=20
    fi
    dense_predict() {
        local output=$1
        shift
        python -u "$code/groupnet.py" "$scratch/high" "$models/dense.pt" --tag "$tag" \
            --out "$scratch/$output" --threads "$threads" --batch 16 "$@"
    }
    dense_predict "$first"
    dense_predict "${prefix}reflect" --reflect
    dense_predict "${prefix}reverse" --reverse
    dense_predict "${prefix}both" --reflect --reverse
done
python "$code/checkpoints.py" "$scratch" "$models" --stems m1 m2 peak1 m3 m4 my mz \
    --joint joint dense --save "$out/dual/models.json"
dual=follow+f100+voted+nearest+advance+yfine+consensus
spec=(--methods "$dual" --vertical y z --family-gate --fused 3 4 --sector "$out/sector.csv")
python -u "$code/finish.py" "$val" "$scratch" "${spec[@]}" --jobs 20 --write \
    --geometry-models jointVAL validation{reflect,reverse,both} denseVAL denseV{reflect,reverse,both} \
    --save "$out/dual/validation.zip"
python -u "$code/verify.py" compare "$out/validation.zip" "$out/dual/validation.zip" --save "$out/dual/comparison.csv"
python -u "$code/finish.py" "$test" "$scratch" "${spec[@]}" --jobs 24 --write --test \
    --geometry-models jointTEST test{reflect,reverse,both} denseTEST denseT{reflect,reverse,both} \
    --save "$out/dual/submission.csv.zip"
python -u "$code/verify.py" validate "$out/submission.csv.zip" "$out/dual/submission.csv.zip" \
    --save "$out/dual/manifest.json" --jobs 20
python -u "$code/evidence.py" "$out/dual/comparison.csv" "$out/validation.zip" "$out/dual/validation.zip" \
    --manifest "$out/dual/manifest.json" --test "$out/dual/submission.csv.zip" --save "$out/dual/evidence.json"
echo "Finished d17-dual in $out/dual"
