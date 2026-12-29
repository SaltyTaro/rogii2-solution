#!/usr/bin/env bash
# CPU, ~45 h. The same learned stages fitted on the UNCUT scans of batch 12 (/data/rogii_f), as test is predicted: chain
# 14f, three donor chains (14fe, 12f, 11f), the stacks 14f and 14g, and chain 14r (read as a donor by run/80).
#   bash run/50_fullscan.sh [pool|chain|donors|stack|chain14r]     (default: all, in this order)
source ~/rogii/run/env.sh
F=$FULL_ROOT ONE=${1:-}
want() { [ -z "$ONE" ] || [ "$ONE" = "$1" ]; }
if want pool; then
  bash pipeline/pool14x.sh                     # the test pool: decodes with grp_ms=40 (subs/v4-pool14x)
  export FULL=1 WELLS=b12 MS=40 ROOT=$F SEL_THR="0.5 0.55 0.6 0.65" SEL_OV= SEL_DTHR="0.4 0.5 0.6" SEL_WORKERS=4 DEC_WORKERS=${DEC_WORKERS:-30}
  for k in v3 v4 v13 v14 v15 v16 v17 v18; do export FULL_$k=$A/rogii-infer-full-$k-1208-0013; done
  export FULL_v19l=$A/rogii-infer-e9btlast-full-1206-0804
  P=v4-pool14f TS=v4p14fcnn STOP=pool bash pipeline/pool14h.sh
  cp run/splits/sel_drop.txt $F/sel_drop.txt   # three wells whose annotation is broken (label_broken.py finds two here)
  P=v4-pool14f TS=v4p14fcnn START=sel STOP=test bash pipeline/pool14h.sh
  unset FULL WELLS MS ROOT SEL_THR SEL_OV SEL_DTHR SEL_WORKERS
fi
if want chain; then V=f bash pipeline/pool14f_rest.sh; fi
if want donors; then
  export FEATMAP=rogii-unet/20261120T115526Z REFMAP=rogii-unet/20261120T115526Z
  P=v4-pool14fe TS=v4p14fecnn COPY=v4-pool14f COPYT=v4-pool14x bash pipeline/donor_f.sh
  G="method=group emb_w=5 emb_gate=1.5 emb_split=1 grp_gate=1.5 grp_dy=128 grp_rgate=1.5 grp_fill=100 grp_ms=40"
  for s in v9a:rogii-embed2-1124-0557:1209-0220:0.0 v9b:rogii-embed2t-1124-0558:1209-0220:0.0 \
           v10a:rogii-embed3-1124-1354:1209-0223:0.0 v10b:rogii-embed3t-1124-1356:1209-0223:1.0; do
    IFS=: read -r t crop day sg <<< "$s"; full=$A/rogii-infer-full-$t-$day
    python pipeline/hx_root.py maps $F aws/$crop --b12 $full --full $full
    ROGII_DATA=$F python pipeline/eval_b12.py probs $F/kaggle_outputs/aws/$crop --thr 160 --name ${t}b12-split --workers 16 --emb --set $G split_gate=$sg
  done
  B4="v3-thr160 v3-layers v9ab12-split v9bb12-split v10ab12-split v10bb12-split v13b12-split v14b12-split"
  T4="v3 v3-layers v9a-split-ms v9b-split-ms v10a-split-ms v10b-split-ms v13-split-ms v14-split-ms"
  P=v4-pool12f TS=v4p12fcnn SRCB="$B4 v15b12-split v16b12-split" SRCT="$T4 v15-split-ms v16-split-ms" bash pipeline/donor_f.sh
  P=v4-pool11f TS=v4p11fcnn SRCB="$B4" SRCT="$T4" bash pipeline/donor_f.sh
  unset FEATMAP REFMAP
fi
if want stack; then
  ln -sfn $F/eval/sx-v4-pool14f-r1-r3 $F/eval/sx-v4-pool14g-r1-r3; ln -sfn $F/subs/v4p14fcnn-r1x-r3 $F/subs/v4p14gcnn-r1x-r3
  ln -sfn $F/eval/v4-pool14f $F/eval/v4-pool14g; ln -sfn $F/subs/v4-pool14f $F/subs/v4-pool14g
  export ROGII_DATA=$F
  NOGATE=1 N=14g PREV=14f \
  B="sx-v4-pool14g-r1-r3 sx-v4-pool14fe-r1-r3 sx-v4-pool12f-r1-r3 sx-v4-pool11f-r1-r3 v19lb12-split v15b12-split" \
  T="v4p14gcnn-r1x-r3 v4p14fecnn-r1x-r3 v4p12fcnn-r1x-r3 v4p11fcnn-r1x-r3 v19lms-split v15ms-split" bash experiments/stack_pool.sh
  python experiments/short_wells.py merge v4p14g-r9 short2-ref6 v4p14g-r9-s2
  mkdir -p $S/v4p14g-r9-s2 && cp $(sub $F/subs/v4p14g-r9-s2) $S/v4p14g-r9-s2/
  export ROGII_DATA=/data/rogii
fi
if want chain14r; then     # chain 14f from its selector output on, with other refine.py settings
  export ROGII_DATA=$F SEL_DROP=$F/sel_drop.txt REF_ARGS="--thr 224 --wide 3 --same 1 --h 0 --snap 1"
  M=$F/kaggle_outputs/aws/rogii-infer-e9btlast-1129-0734; export EMB=$M REFMAP=$M
  for d in "" -cnn -cnn-sel; do ln -sfn $F/eval/v4-pool14f$d $F/eval/v4-pool14r$d; done
  for d in v4-pool14f:v4-pool14r v4-pool14f-cnn:v4-pool14r-cnn v4p14fcnn:v4p14rcnn; do ln -sfn $F/subs/${d%%:*} $F/subs/${d##*:}; done
  python experiments/refine.py v4-pool14r-cnn-sel --map $M $REF_ARGS --out v4-pool14r-cnnsel-ref6
  python experiments/refine.py v4p14rcnn --map $M $REF_ARGS --split test --out v4p14rcnn-ref6
  bash pipeline/post_v7c.sh v4-pool14r v4p14rcnn
  P=v4-pool14r TS=v4p14rcnn TAG=p14r INC=sx-v4-pool14f-r1-r3 bash pipeline/chain_r1r3.sh
fi
