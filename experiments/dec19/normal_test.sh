#!/usr/bin/env bash
set -euo pipefail
code=$(cd "$(dirname "$0")" && pwd)
source_dir=$(realpath "${1:?source archive cache}")
cache=$(realpath -m "${2:?fresh cache folder}")
models=$(realpath "${3:?model directory}")
threads=${4:-16}
mkdir "$cache"
mkdir "$cache/normal" "$cache/n1"
for shard in 0 1 2 3; do
    stage=$(mktemp -d "$cache/normal.XXXXXXXX")
    date -u
    python "$code/normal.py" "$source_dir" "$stage" --jobs 22 --shard "$shard" 4
    python "$code/normal_net.py" "$stage" "$cache/n1" --threads "$threads" --mode test --models "$models/n1-"{0,1,2}.pt
    python - "$cache" "$stage" <<'PY'
from pathlib import Path
import sys
base,stage=map(Path,sys.argv[1:])
if base!=base.resolve() or stage.parent!=base or not stage.name.startswith('normal.'):
    raise ValueError('Unexpected staging path')
for path in sorted(stage.glob('*/input.npy')):
    target=base/'normal'/path.parent.name
    output=base/'n1'/(path.parent.name+'.npy')
    if path.resolve()!=path or target.exists() or not output.is_file():
        raise ValueError(path)
    path.unlink()
    path.parent.rename(target)
stage.rmdir()
PY
    df -h /dev/shm
done
date -u
