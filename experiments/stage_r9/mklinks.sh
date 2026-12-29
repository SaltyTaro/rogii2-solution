#!/usr/bin/env bash
# Round 9 ports need src<k>.csv.zip archives next to an extract: link the full source submissions (the port reads only
# the extract's wells, in any archive order) instead of copying them.  bash mklinks.sh EXTRACT OUT b12|test
set -euo pipefail
IN=$1; OUT=$2; SPLIT=${3:-b12}
KIND=eval; [ "$SPLIT" = test ] && KIND=subs
mkdir -p "$OUT"
for f in "$IN"/*; do ln -sfn "$(readlink -f "$f")" "$OUT/$(basename "$f")"; done
tail -n +2 "$IN/sources.csv" | while IFS=, read -r k name; do
  name=${name#BASE }
  src="$ROGII_DATA/$KIND/$name/submission.csv.zip"
  [ -f "$src" ] || { echo "missing $src"; exit 1; }
  ln -sfn "$src" "$OUT/src$k.csv.zip"
done
ls -la "$OUT"
