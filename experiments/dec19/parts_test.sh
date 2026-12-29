#!/usr/bin/env bash
# Replay the post-continuity refinements with bounded memory use.
set -euo pipefail
program=$(cd "$(dirname "$0")" && pwd)
source_dir=$(realpath "${1:?parent test cache}")
dest=$(realpath -m "${2:?fresh destination}")
models=$(realpath "${3:?checkpoint directory}")
name=${4:?model name}
root=$(realpath "${5:?auxiliary inputs}")
threads=${6:-15}
inputs=()
reference=()
case "$name" in
    lt1) data=lateral; network=axis; variant=select; shards=1 ;;
    sha1) data=shallow; network=tent; variant=paired; shards=2; reference=(--anchor "$root/lattest") ;;
    dn1) data=donors; network=donors; variant=light; shards=7; inputs=(--prior "$root") ;;
    sd1) data=short_donors; network=donors; variant=select; shards=4; inputs=(--prior "$root") ;;
    co1) data=contact; network=donors; variant=calm; shards=3 ;;
    *) exit 2 ;;
esac
mkdir "$dest"
for ((i=0;i<shards;i++)); do
    tmp=$(mktemp -d "$(dirname "$dest")/partinfer.XXXXXXXX")
    date -u
    echo "$name shard $((i+1))/$shards"
    python "$program/$data.py" "$source_dir" "$tmp/data" --shard "$i" "$shards" --jobs 18 "${inputs[@]}"
    python "$program/${network}_net.py" "$tmp/data" "$tmp/out" --mode test --models "$models/$name-"{0,1,2}.pt --threads "$threads"
    python "$program/infer_parts.py" "$name" "$variant" "$source_dir" "$tmp/data" "$tmp/out" "$dest" "${reference[@]}" --jobs 16
    python - "$tmp" "$dest" <<'PY'
from pathlib import Path
import sys
tmp, dest = map(Path,sys.argv[1:3])
if tmp!=tmp.resolve() or tmp.parent!=dest.resolve().parent or not tmp.name.startswith("partinfer."):
    raise ValueError(tmp)
for p in tmp.glob("out/*.npy"):
    if not (dest/(p.stem+".npz")).is_file():
        raise ValueError("Missing test output")
for p in tmp.rglob("*.npy"):
    if p.resolve()!=p:
        raise ValueError(p)
    p.unlink()
PY
    df -h "$dest"
done
test "$(find "$dest" -name '*.npz' | wc -l)" = 1000
date -u
