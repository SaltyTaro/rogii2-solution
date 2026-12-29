#!/usr/bin/env bash
# Keep only the original anchor indices after each shard has been scored.
set -euo pipefail
code=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "${1:?source archive cache}")
folder=$(realpath -m "${2:?fresh working directory}")
models=$(realpath "${3:?model directory}")
threads=${4:-17}
mkdir "$folder"
mkdir "$folder/h1" "$folder/table"
for shard in 0 1 2 3; do
    temp=$(mktemp -d "$folder/patch.XXXXXXXX")
    date -u
    python "$code/hinge.py" "$src" "$temp" --shard "$shard" 4 --jobs 16
    python "$code/hinge_net.py" "$temp" "$folder/h1" --threads "$threads" --mode test --models "$models/h1-"{0,1,2}.pt
    python - "$folder" "$temp" <<'PY'
from pathlib import Path
import numpy as np
import sys
directory,tmp=map(Path,sys.argv[1:])
if directory!=directory.resolve() or tmp.parent!=directory or not tmp.name.startswith('patch.'):
    raise ValueError(tmp)
for path in tmp.glob('*.npz'):
    dest=directory/'table'/path.name
    pred=directory/'h1'/(path.stem+'.npy')
    if path.resolve()!=path or dest.exists() or not pred.is_file():
        raise ValueError(path)
    with np.load(path) as z:
        idx=z['table']
    if len(idx)!=len(np.load(pred,mmap_mode='r')):
        raise ValueError(pred)
    np.savez(dest,table=idx)
    path.unlink()
tmp.rmdir()
PY
done
date -u
