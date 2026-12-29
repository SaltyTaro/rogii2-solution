#!/usr/bin/env bash
# Keep at most one set of dense inputs and outputs resident at a time.
set -euo pipefail
program=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "${1:?source test cache}")
dest=$(realpath -m "${2:?empty destination}")
models=$(realpath "${3:?models}")
threads=${4:-17}
mkdir "$dest"
for i in {0..6}; do
    tmp=$(mktemp -d "$(dirname "$dest")/m4infer.XXXXXXXX")
    date -u
    python "$program/fine.py" "$src" "$tmp/data" --jobs 21 --shard "$i" 7
    python "$program/tent_net.py" "$tmp/data" "$tmp/out" --models "$models/m4-"{0,1,2}.pt --mode test --threads "$threads"
    python "$program/fine_apply.py" "$src" "$tmp/data" "$tmp/out" --batch-test --cache "$dest" --variants mild --jobs 18
    python - "$tmp" "$dest" <<'PY'
from pathlib import Path
import sys
tmp, dest = map(Path,sys.argv[1:3])
if tmp!=tmp.resolve() or tmp.parent!=dest.resolve().parent or not tmp.name.startswith("m4infer."):
    raise ValueError(tmp)
for p in tmp.glob("out/*.npy"):
    if not (dest/(p.stem+".npz")).is_file():
        raise ValueError("Missing output")
for p in tmp.rglob("*.npy"):
    if p.resolve()!=p:
        raise ValueError(p)
    p.unlink()
PY
done
test "$(find "$dest" -name '*.npz' | wc -l)" = 1000
date -u
