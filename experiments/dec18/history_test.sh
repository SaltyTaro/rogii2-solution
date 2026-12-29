#!/usr/bin/env bash
# Write indices and probabilities one half of the test set at a time.
set -euo pipefail
parent=$(realpath "${1:?Pass the intermediate test ZIP}")
scratch=$(realpath -m "${2:?Pass a new scratch directory}")
models=$(realpath "${3:?Pass a model directory}")
logs=$(realpath "${4:?Pass a log directory}")
mkdir "$scratch"
mkdir "$scratch/index" "$scratch/pred"
cd "$(dirname "$0")/../.."
code=experiments/dec18
data=${ROGII_DATA:-/data/rogii}
export PYTHONPATH="$PWD/$code:$PWD/experiments/dec17:$PWD/experiments:$data:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
workers=${HISTORY_WORKERS:-3}
case "$workers" in 1|2|3|4) ;; *) exit 2 ;; esac
for part in 0 1; do
    date -u
    echo "Test half $part"
    field="$scratch/part-$part"
    python "$code/history.py" "$parent" "$field" --test --shard "$part" 2 --jobs "${HISTORY_JOBS:-18}"
    date -u
    for (( k=0; k<workers; k++ )); do
        python "$code/contour_net.py" "$field" "$scratch/pred" --history --mode test \
            --models "$models/c2-"{0,1,2}.pt --shard "$k" "$workers" --threads 14 --batch 112 \
            > "$logs/test-$part-$k.log" 2>&1 &
        pid[$k]=$!
    done
    for (( k=0; k<workers; k++ )); do wait "${pid[$k]}"; done
    # The indices are all the writer needs once the network has run.
    python - "$scratch" "$part" <<'PY'
import sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]).resolve(strict=True)
part=int(sys.argv[2])
field=root/f"part-{part}"
if field.resolve()!=field or part not in (0,1):
    raise ValueError(field)
files=sorted(field.glob("*/index.npy"))
if len(files)!=500:
    raise ValueError(f"Expected 500 wells in {field}")
for index in files:
    key=index.parent.name
    src=index.with_name("input.npy")
    scores=root/"pred"/(key+".npy")
    if any(p.resolve()!=p or not p.is_file() for p in [src,index,scores]):
        raise ValueError(key)
    if len(np.load(index))!=len(np.load(scores,mmap_mode="r")):
        raise ValueError(f"Incomplete prediction for {key}")
    dest=root/"index"/key
    dest.mkdir()
    index.rename(dest/index.name)
    src.unlink()
print(f"Finished {len(files)} wells on half {part}")
PY
    date -u
done
