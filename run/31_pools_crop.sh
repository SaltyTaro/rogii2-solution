#!/usr/bin/env bash
# CPU, ~50 h (64 cores). Batch 12 on its zone crops: candidate pools -> selector -> refine -> set-aware add / withdraw
# -> r1, r3 -> window choice and curve edits (r7, r8, r9). Gives the files the re-tracer gates are fitted on.
#   bash run/31_pools_crop.sh [pool4c|pool11|pool12|pool14e|pool14m|pool14n]    (default: all, in this order)
source ~/rogii/run/env.sh
E3T=$A/rogii-embed3t-1124-1356
want() { [ -z "${1:-}" ] || [ "$ONE" = "" ] || [ "$ONE" = "$1" ]; }
ONE=${1:-}
old_rule() { export SEL_THR=0.6 SEL_OV= SEL_DTHR=0.6; }     # the selector's rule of pools 11, 12 and 14e
new_rule() { unset SEL_THR SEL_OV SEL_DTHR; }
if want pool4c; then       # its table of scored windows is read by setmodels/residual.py
  python pipeline/pool_curves.py v4-plain v4-layers v4-pool4c --b-modes RGB --extra v3-thr160 v3-layers --cap 1000
  python pipeline/rescore.py features v4-pool4c --probs $D4
  python pipeline/selector.py prep v4-pool4c
  python pipeline/selector.py cv v4-pool4c --keys q --thr 0.5 0.55 0.6 --ov 0.5 --cross 0 --dthr 0.6 0.7 --write v4-pool4c-sel
  python experiments/levers.py v4-pool4c-sel > /dev/null; cp $E/v4-pool4c-sel/levers_windows.parquet $E/v4-pool4c/
fi
if want pool11; then
  old_rule; P=v4-pool11 TS=v4p11cnn DECS="v9a v9b v10a v10b v13 v14" EMB=$E3T bash pipeline/post_pool.sh
  P=v4-pool11 TS=v4p11cnn TAG=p11 EMB=$E3T bash pipeline/chain_r1r3.sh
fi
if want pool12; then
  old_rule; P=v4-pool12 TS=v4p12cnn DECS="v9a v9b v10a v10b v13 v14 v15 v16" EMB=$E3T bash pipeline/post_pool.sh
  P=v4-pool12 TS=v4p12cnn TAG=p12 INC=sx-v4-pool11-r1-r3 EMB=$E3T bash pipeline/chain_r1r3.sh
fi
if want pool14e; then
  old_rule; P=v4-pool14e TS=v4p14ecnn DECS="v13 v14 v15 v16 v17 v18" EMB=$V bash pipeline/post_pool.sh
  P=v4-pool14e TS=v4p14ecnn TAG=p14e INC=sx-v4-pool12-r1-r3 EMB=$V bash pipeline/chain_r1r3.sh
  # two test scans are shorter than the decoders' minimum length: decoded with a lower one, added after every stack
  python experiments/short_wells.py decode v4p14ecnn-r1x-r3 $V $E/v19lb12-split/params.json short2-raw
  python experiments/refine.py short2-raw --map $D4 --thr 160 --wide 6 --h 2 --split test --out short2-ref6
fi
if want pool14m; then      # pool14e's candidates, map features and refinement on the best model's maps, wider rule grid
  new_rule; P=v4-pool14m; mkdir -p $E/$P
  for f in submission.csv.zip n_a.csv pairs_b12.parquet qlab_b12.parquet; do ln -sf $E/v4-pool14e/$f $E/$P/$f; done
  python pipeline/rescore.py features $P --probs $V
  python experiments/embfeat.py $P $P-cnn --split b12 --emb $V
  python pipeline/selector.py cv $P-cnn --keys q --thr 0.5 0.55 0.6 0.65 --ov 0.5 --cross 0 --dthr 0.4 0.5 0.6 --write $P-cnn-sel
  python experiments/refine.py $P-cnn-sel --map $V --thr 160 --wide 6 --h 2 --out $P-cnnsel-ref6
  NOGATE=1 bash pipeline/pool14m.sh
fi
if want pool14n; then      # the same chain with other refine.py settings: a second opinion for the interval gate
  NOGATE=1 REF_ARGS="--thr 224 --wide 3 --same 1 --h 0 --snap 1" bash pipeline/pool14n.sh
fi
