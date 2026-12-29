#!/usr/bin/env bash
set -euo pipefail
cd ~/rogii
TAG=${TAG:-v8}        # names: ${TAG}b12-split, ${TAG}b11-split, ${TAG}-split (test), ${TAG}b12-s<i> (sweep)
P=${P:-v4-pool5s}     # the 5-source pool built from ${TAG}b12-split
TS=${TS:-v4p5scnn}    # its test selector output (post_v7b.sh / post_v7c.sh)
if [ -n "${D8:-}" ]; then D=$D8; else   # D8: v8's outputs, already downloaded
  bash infra/kaggle/kernel.sh kernels/unet output
  D=$(ls -dt "$ROGII_DATA/kaggle_outputs/rogii-unet"/*/ | sed -n '1,1p')
  D=${D%/}
fi
echo "D=$D"; ls "$D" | sed -n '1,60p'
python - "$D" <<'PY'
import json, sys
for r in json.load(open(sys.argv[1] + "/infer_stats.json")):
    print({t: {k: r[t].get(k) for k in ("wells", "failed", "emb_px", "emb_cuts", "emb_bytes", "emb_clipped", "emb_skipped")}
           for t in ("b12", "test", "b11") if t in r})
PY
grep -aE "loaded|failed|Traceback|Error|wells done" "$D/rogii-unet.log" | cut -c1-250 | sed -n '1,20p' || true
echo "== split tables vs the true curve identity (b12)"
python experiments/embstats.py "$D" || true

# Decoder gates on the split tables; best on b12 weighted to test's modes. On v7's (unsplit) tables one gate g for
# grp_gate / grp_rgate / emb_gate peaked at 1.25-1.5 (0.751-0.754; 2.0 0.707, 1.0 0.736). split_gate = the map-run
# cut threshold (default: emb_gate). Config 7 is the control without the decoder-side cut.
G0="method=group emb_w=5 grp_dy=128 grp_fill=100 emb_split=1 ${GX:-}"   # GX: extra settings, e.g. min_rows=1600
CFGS=("grp_gate=1.5 grp_rgate=1.5 emb_gate=1.5" "grp_gate=1.25 grp_rgate=1.25 emb_gate=1.25"
      "grp_gate=1.75 grp_rgate=1.75 emb_gate=1.75" "grp_gate=1.5 grp_rgate=1.5 emb_gate=1.5 split_gate=1.0"
      "grp_gate=1.5 grp_rgate=1.5 emb_gate=1.5 split_gate=2.0" "grp_gate=1.25 grp_rgate=1.25 emb_gate=1.25 split_gate=1.0"
      "grp_gate=2.0 grp_rgate=2.0 emb_gate=2.0" "grp_gate=1.5 grp_rgate=1.5 emb_gate=1.5 emb_split=0")
names=()
for i in "${!CFGS[@]}"; do
  echo "config $i: ${CFGS[$i]}"
  python pipeline/eval_b12.py probs "$D" --batch b12 --thr 160 --emb --name ${TAG}b12-s$i --set $G0 ${CFGS[$i]} | sed -n '1,1p'
  names+=(${TAG}b12-s$i)
done
python experiments/compare_modes.py v7b12-g1 "${names[@]}" || true
k=$(python - "${names[@]}" <<'PY'
import os, sys
import pandas as pd
D = os.environ["ROGII_DATA"]
MIX = pd.Series({"RGB": .569, "1": .192, "P": .184, "RGBA": .051})
mode = pd.read_csv(f"{D}/kaggle_ds/train-zone/crops.csv", dtype={"id": str}).set_index("id")["mode"]
res = []
for i, n in enumerate(sys.argv[1:]):
    s = pd.read_csv(f"{D}/eval/{n}/per_well.csv", dtype={"id": str}).set_index("id").score.dropna()
    g = s.groupby(mode.reindex(s.index).values).mean()
    res.append(((g * MIX.reindex(g.index)).sum() / MIX.reindex(g.index).sum(), i))
print(max(res)[1])
PY
)
G="$G0 ${CFGS[$k]}"
echo "== decoder config (best test-mix on b12): $G"
python pipeline/eval_b12.py probs "$D" --batch b12 --thr 160 --emb --name ${TAG}b12-split --set $G | sed -n '1,1p'
if ls "$D"/emb_b11_*.zip > /dev/null 2>&1; then   # runs with b11 in training (embed3*) infer no b11
  python pipeline/eval_b12.py probs "$D" --batch b11 --thr 160 --emb --name ${TAG}b11-split --set $G | sed -n '1,1p'
fi
echo "== b12: best pipeline, v7 unsplit, v8 split"
python experiments/compare_modes.py sx-merged-ref6 v7b12-group v8b12-split ${TAG}b12-split || true
python pipeline/diag_b12.py v7b12-group ${TAG}b12-split sx-merged-ref6 | grep -E "==|score|pairs|missed|spurious|pair_f|^1 |^2 |^3-4|^5-8|^9-16|^17" || true
python pipeline/make_submission.py "$D" --name ${TAG}-split --thr 160 --emb --set $G | tail -2
if [ -n "${DECODE_ONLY:-}" ]; then   # the decoded outputs only, e.g. for pipeline/post_pool.sh
  echo "== POST_V8 DECODE DONE ($TAG)"; exit 0
fi

# 5-source pool on b12 (the v4-pool4c recipe + v8b12-split), selector cv against the 4-source pool (b12 0.8019)
D4=$ROGII_DATA/kaggle_outputs/rogii-unet/20261120T115526Z
python pipeline/pool_curves.py v4-plain v4-layers $P --b-modes RGB --extra v3-thr160 v3-layers ${TAG}b12-split --cap 1000
python pipeline/rescore.py features $P --probs $D4 | tail -2
python pipeline/selector.py prep $P | tail -2
if [ -z "${QUICK:-}" ]; then   # informational (the chain's selector has the CNN and identity features); QUICK=1 skips
  echo "== selector cv $P"
  python pipeline/selector.py cv $P --keys q --thr 0.5 0.55 0.6 --ov 0.5 --cross 0 --dthr 0.6 0.7 2>&1 | grep -v "^key" | tail -8
fi

# the chain: test pool, strip CNN, selector, refine (post_v7b.sh); set-aware add / withdraw (post_v7c.sh)
bash pipeline/post_v7b.sh $P ${TAG}-split $TS
bash pipeline/post_v7c.sh $P $TS
echo "== b12: best so far (sx-v4-pool5se-merged-ref6, public 0.8442) vs sx-$P-merged-ref6"
python experiments/compare_modes.py sx-v4-pool5se-merged-ref6 sx-$P-merged-ref6 || true
echo "== POST_V8 DONE"
