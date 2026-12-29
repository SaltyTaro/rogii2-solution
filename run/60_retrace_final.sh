#!/usr/bin/env bash
# GPU + CPU. Four re-tracer passes on the 14g stack's test file, with the gates fitted in run/40; and one pass on the
# full-scan stack 14f of batch 12 (rt1fc-bf), the second labelled file that the later gates are fitted on.
source ~/rogii/run/env.sh
export CUDA_VISIBLE_DEVICES=${GPU:-0} F=$FULL_ROOT
W1=rt1_last.pt=$KIN/weights/rt1_last.pt WB=rtb_last.pt=$KIN/weights/rtb_last.pt; N=rt_p14x_test
G1=$A/rogii-rt-rt1-p14x-1210-0313 G2=$A/rogii-rt-rt1-p14x-r2-1210-0440 G3=$A/rogii-rt-rtb-p14x-r3-1210-0618 G4=$A/rogii-rt-rtb-p14g-r4-1211-0158
export X=g W=v4p14g-r9-s2                      # we re-traced the 995 wells that had changed since the previous cycle; here all 1,000
retrace rt1_p14x $G1 $W1 $N.csv.zip=$(sub $S/v4p14g-r9-s2);        PHASE=1 RUN1=$G1 bash pipeline/retrace_p14x.sh
retrace rt1_p14x_r2 $G2 $W1 ${N}_r2.csv.zip=$(sub $S/rt1gt-e-e);   PHASE=2 RUN1=$G1 RUN2=$G2 bash pipeline/retrace_p14x.sh
retrace rtb_p14x_r3 $G3 $WB ${N}_r3.csv.zip=$(sub $S/rt2xgt-e-e);  PHASE=3 RUN1=$G1 RUN2=$G2 RUN3=$G3 bash pipeline/retrace_p14x.sh
mkdir -p $S/rtbg-merged && cp $(sub $S/rtbgt-e-e) $S/rtbg-merged/
retrace rtb_p14g_r4 $G4 $WB rt_p14g_b12_r4.csv.zip=$(sub $E/rtb-emb-g) rt_p14g_test_r4.csv.zip=$(sub $S/rtbg-merged)
export RUN=$G4 B=rtb-emb-g T=rtbg-merged TAG=rtb4 REF=rtb-emb-g
PHASE=b12 CUT=0.5 bash pipeline/retrace_stage.sh
PHASE=test CUT=0.55 bash pipeline/retrace_stage.sh                   # -> eval/rtb4-emb-g, subs/rtb4t-e-e-bf
unset RUN B T TAG REF
GF=$A/rogii-rt-rt1-p14f-1208-1859
retrace rt1_p14f $GF $W1 rt_p14f_b12.csv.zip=$(sub $F/eval/sx-x9-p14fr9) rt_p14f_test.csv.zip=$(sub $S/v4p14f-r9-s2)
PHASE=b1 RUN1=$GF bash pipeline/retrace_p14f.sh
python experiments/boundary_fix.py $(sub $F/eval/rt1fc-emb-g) --out $(sub $F/eval/rt1fc-bf)
