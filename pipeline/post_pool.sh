#!/usr/bin/env bash
set -euo pipefail
cd ~/rogii
P=${P:?pool name, e.g. v4-pool6a}
TS=${TS:?test selector name, e.g. v4p6acnn}
DECS=${DECS:?decoder tags, e.g. "v8 v9a"}
CAP=${CAP:-1000}
D4=$ROGII_DATA/kaggle_outputs/rogii-unet/20261120T115526Z
XB=(); XT=()
for d in $DECS; do   # a tag (post_v8.sh's <tag>b12-split / <tag>-split) or explicit B12NAME:TESTNAME
  if [[ $d == *:* ]]; then b=${d%%:*}; t=${d#*:}; else b=${d}b12-split; t=${d}-split; fi
  for f in "$ROGII_DATA/eval/$b/submission.csv.zip" "$ROGII_DATA/subs/$t/submission.csv.zip"; do
    [ -f "$f" ] || { echo "missing $f (decode $d first: post_v8.sh)"; exit 1; }
  done
  XB+=("$b"); XT+=("$t")
done
echo "== $P: v4-pool4c recipe + ${XB[*]} (test: ${XT[*]}), cap $CAP"
python pipeline/pool_curves.py v4-plain v4-layers $P --b-modes RGB --extra v3-thr160 v3-layers "${XB[@]}" --cap $CAP
python pipeline/rescore.py features $P --probs $D4 | tail -2
python pipeline/selector.py prep $P | tail -2
if [ -z "${QUICK:-}" ]; then   # informational (the chain's selector has the CNN and identity features); QUICK=1 skips
  echo "== selector cv $P"
  python pipeline/selector.py cv $P --keys q --thr 0.5 0.55 0.6 0.65 --ov 0.5 --cross 0 --dthr 0.4 0.5 0.6 2>&1 | grep -v "^key" | tail -8
fi

CAP=$CAP bash pipeline/post_v7b.sh $P "${XT[*]}" $TS
if [ -n "${B12_ONLY:-}" ]; then   # a b12 screen: selector + refine only (rank pools at eval/<pool>-cnnsel-ref6)
  echo "== B12_ONLY screen of $P done: compare eval/$P-cnnsel-ref6 with eval/${CMP:-v4-pool12}-cnnsel-ref6"
  python experiments/compare_modes.py ${CMP:-v4-pool12}-cnnsel-ref6 $P-cnnsel-ref6 || true
  exit 0
fi
bash pipeline/post_v7c.sh $P $TS
echo "== b12: best so far (sx-v4-pool5se-merged-ref6, public 0.8442) vs sx-$P-merged-ref6"
python experiments/compare_modes.py sx-v4-pool5se-merged-ref6 sx-$P-merged-ref6 || true
echo "== POST_POOL DONE"
