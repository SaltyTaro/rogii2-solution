#!/usr/bin/env bash
# Build curve predictions a shard at a time. The output keeps indices, peak
# metadata and network predictions for the later combined test run.
set -euo pipefail
code=$(cd "$(dirname "$0")" && pwd)
source_dir=$(realpath "${1:?source archive cache}")
cache=$(realpath -m "${2:?new cache}")
models=$(realpath "${3:?model folder}")
threads=${4:-15}
mkdir "$cache"
mkdir "$cache/arc" "$cache/arms"
for kind in arms arc; do
    for shard in 0 1 2 3; do
        tmp=$(mktemp -d "$cache/crop.XXXXXXXX")
        date -u
        python "$code/$kind.py" "$source_dir" "$tmp" --test --shard "$shard" 4 --jobs "$threads"
        if [[ $kind == arms ]]; then
            pred="$cache/u1"
            python "$code/arms_net.py" "$tmp" "$pred" --mode test --threads "$threads" --models "$models/u1-"{0,1,2}.pt
        else
            pred="$cache/v1"
            python "$code/../dec18/contour_net.py" "$tmp" "$pred" --mode test --threads "$threads" --models "$models/v1-"{0,1,2}.pt --history
        fi
        python - "$cache" "$tmp" "$kind" "$pred" <<'PY'
import sys
from pathlib import Path
base,folder,kind,pred=map(Path,sys.argv[1:])
if base!=base.resolve() or folder.parent!=base or not folder.name.startswith('crop.'):
    raise ValueError('Unexpected staging path')
for x in sorted(folder.glob('*/input.npy')):
    d=x.parent
    target=base/kind/d.name
    if x.resolve()!=x or target.exists() or not (pred/(d.name+'.npy')).is_file():
        raise ValueError(f'Unexpected shard {x}')
    x.unlink()
    d.rename(target)
folder.rmdir()
PY
    done
done
date -u
