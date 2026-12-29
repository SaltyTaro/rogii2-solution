#!/usr/bin/env bash
set -euo pipefail
mode=${1:?Pass fit or replay}
out=$(realpath -m "${2:?Pass the output path}")
models=$(realpath "${3:?Pass the checkpoint directory}")
case "$mode" in fit|replay) ;; *) exit 2 ;; esac
mkdir "$out"
cd "$(dirname "$0")/../.."
code=experiments/dec18
data=${ROGII_DATA:-/data/rogii}
export PYTHONPATH="$PWD/$code:$PWD/experiments/dec17:$PWD/experiments:$data:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
scratch=$(mktemp -d "${CACHE_PARENT:-/dev/shm}/contour.XXXXXXXX")
echo "Contour scratch space in $scratch"
opts=(--features-only)
if [[ $mode = fit ]]; then
    audit="$out/audit"
    python "$code/pairs.py" d17-ink "$audit" > "$out/audit.log"
    opts=(--audit "$audit")
fi

tags=(validation test)
if [[ ${VALIDATION_ONLY:-0} == 1 ]]; then tags=(validation); fi
for tag in "${tags[@]}"; do
    field="$scratch/$tag"
    pred="$scratch/$tag-pred"
    test_opt=()
    if [[ $tag = test ]]; then
        test_opt=(--test)
        result="$out/submission.csv.zip"
    else
        result="$out/validation.zip"
    fi
    date -u
    python "$code/contours.py" d17-ink "$field" "${test_opt[@]}" "${opts[@]}" --jobs "${CONTOUR_JOBS:-18}"
    args=("$code/contour_net.py" "$field" "$pred")
    if [[ $tag = validation ]]; then
        for k in 0 1 2; do
            python "${args[@]}" --models "$models/c1-$k.pt" --fold "$k" --threads 11 \
                --mode "$mode" > "$out/fold-$k.log" 2>&1 &
            pid[$k]=$!
        done
        for k in 0 1 2; do wait "${pid[$k]}"; done
        python "${args[@]}" --models "$models/c1-"{0,1,2}.pt --mode reserved --threads 14
    else
        for k in 0 1; do
            python "${args[@]}" --models "$models/c1-"{0,1,2}.pt --mode test --shard "$k" 2 \
                --threads 13 > "$out/shard-$k.log" 2>&1 &
            pid[$k]=$!
        done
        for k in 0 1; do wait "${pid[$k]}"; done
    fi
    python "$code/contour_apply.py" d17-ink "$field" "$pred" "${test_opt[@]}" \
        --jobs 18 --recipes extent --write --save "$result"
    sha256sum "$result" | tee -a "$out/outputs.sha256"
    # Release only arrays created above. Keep all models and output archives.
    python - "$scratch" "$tag" <<'PY'
import sys
from pathlib import Path
root=Path(sys.argv[1]).resolve(strict=True)
tag=sys.argv[2]
for directory in [root/tag,root/(tag+"-pred")]:
    for p in directory.rglob("*.npy"):
        if p.resolve()!=p or not p.is_file() or len(p.relative_to(root).parts)>3:
            raise ValueError(p)
        p.unlink()
PY
done
date -u
echo "Completed contour predictions in $out"
