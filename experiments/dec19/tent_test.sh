#!/usr/bin/env bash
set -euo pipefail
code=$(cd "$(dirname "$0")" && pwd)
source_dir=$(realpath "${1:?source archive cache}")
cache=$(realpath -m "${2:?fresh cache folder}")
models=$(realpath "${3:?model directory}")
threads=${4:-16}
program=tent
network=tent
model=m1
shards=5
config=()
if [[ ${5:-} == --long ]]; then
    program=span
    network=axis
    model=s1
elif [[ -n ${5:-} ]]; then
    program=axis
    network=axis
    model=a2
    shards=9
    config=(--prior "$(realpath "$5")")
fi
mkdir "$cache"
mkdir "$cache/$program" "$cache/$model"
for ((shard=0; shard<shards; shard++)); do
    stage=$(mktemp -d "$cache/tent.XXXXXXXX")
    date -u
    python "$code/$program.py" "$source_dir" "$stage" --jobs 22 --shard "$shard" "$shards" "${config[@]}"
    python "$code/${network}_net.py" "$stage" "$cache/$model" --threads "$threads" --mode test --models "$models/$model-"{0,1,2}.pt
    python - "$cache" "$stage" "$program" "$model" <<'PY'
from pathlib import Path
import sys
base,stage=map(Path,sys.argv[1:3])
program,model=sys.argv[3:5]
if (program,model) not in {('axis','a2'),('tent','m1'),('span','s1')}:
    raise ValueError(program)
if base!=base.resolve() or stage.parent!=base or not stage.name.startswith('tent.'):
    raise ValueError('Unexpected staging path')
for path in sorted(stage.glob('*/input.npy')):
    target=base/program/path.parent.name
    output=base/model/(path.parent.name+'.npy')
    if path.resolve()!=path or target.exists() or not output.is_file():
        raise ValueError(path)
    path.unlink()
    path.parent.rename(target)
stage.rmdir()
PY
    df -h /dev/shm
done
date -u
