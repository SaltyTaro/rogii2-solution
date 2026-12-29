#!/usr/bin/env bash
# CPU, ~3 h. Probability maps -> curves: the row tracker (plain and one layer per ink colour) and the identity decoder.
source ~/rogii/run/env.sh
for m in v4:$D4 v3:$D3; do
  n=${m%%:*}; d=${m#*:}; b=$n-plain; t=$n-plain; [ $n = v3 ] && { b=v3-thr160; t=v3; }
  have $(sub $E/$b) || python pipeline/eval_b12.py probs $d --thr 160 --name $b
  have $(sub $E/$n-layers) || python pipeline/eval_b12.py probs $d --thr 160 --set layers=1 --name $n-layers
  have $(sub $S/$t) || python pipeline/make_submission.py $d --thr 160 --name $t
  have $(sub $S/$n-layers) || python pipeline/make_submission.py $d --thr 160 --set layers=1 --name $n-layers
done
G="method=group emb_w=5 emb_gate=1.5 emb_split=1 grp_gate=1.5 grp_dy=128 grp_rgate=1.5 grp_fill=100"
dec() {   # tag, run folder, extra setting (each decoder's best of post_v8.sh's sweep on batch 12)
  have $(sub $E/$1b12-split) || python pipeline/eval_b12.py probs $2 --thr 160 --emb --name $1b12-split --set $G $3
  have $(sub $S/$1-split) || python pipeline/make_submission.py $2 --thr 160 --emb --name $1-split --set $G $3
  have $(sub $S/$1-split-ms) || python pipeline/make_submission.py $2 --thr 160 --emb --name $1-split-ms --set $G $3 grp_ms=40
}
dec v9a $A/rogii-embed2-1124-0557 split_gate=0.0;   dec v9b $A/rogii-embed2t-1124-0558 split_gate=0.0
dec v10a $A/rogii-embed3-1124-1354 split_gate=0.0;  dec v10b $A/rogii-embed3t-1124-1356 split_gate=1.0
dec v13 $A/rogii-embed6c-1126-0027 split_gate=1.0;  dec v14 $A/rogii-embed7c-1126-1602 ""
dec v15 $A/rogii-embed7ct-1127-0652 split_gate=1.0; dec v16 $A/rogii-embed8s-1127-0656 split_gate=1.0
dec v17 $A/rogii-embed9st-1128-1220 split_gate=1.0; dec v18 $A/rogii-embed8b-1128-1302 split_gate=1.0
dec v19l $V ""
