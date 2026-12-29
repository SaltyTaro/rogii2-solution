#!/usr/bin/env bash
# GPU + CPU. The re-tracer (kernels/retrace/retrace.py): two models (rt1: ConvNeXt-T, rtb: ConvNeXt-B, 6 h each), three
# gated passes on the crop chain. Every pass: GPU inference on the current file, then the gate on row intervals (CPU).
source ~/rogii/run/env.sh
export CUDA_VISIBLE_DEVICES=${GPU:-0}
W1=rt1_last.pt=$KIN/weights/rt1_last.pt WB=rtb_last.pt=$KIN/weights/rtb_last.pt
R1=$A/rogii-rt-rt1-1202-1720 R1T=$A/rogii-rt-rt1-test-1203-0035 R1N=$A/rogii-rt-rt1-p14n-1203-1645
R2=$A/rogii-rt-rt1-r2-1203-0214 R2X=$A/rogii-rt-rt1-r2x-1204-0025 RB=$A/rogii-rt-rtb-1205-1446
B0=sx-x9-p14mr9 T0=v4p14m-r9-s2
# pass 1
retrace rt1 $R1 embed7ct_last.pt=$KIN/weights/embed7ct_last.pt rt_p14m_b12.csv.zip=$(sub $E/$B0); cp $R1/last.pt $KIN/weights/rt1_last.pt
retrace rt1_test $R1T $W1 rt_p14m_test.csv.zip=$(sub $S/$T0)
RUN=$R1 RUNT=$R1T B=$B0 T=$T0 TAG=rt1 REF=$B0 CUT=0.55 bash pipeline/retrace_stage.sh
# pass 2 on the plain gate's output: only its table (rt2-x-emb) is used later, to fit pass 2's gate
retrace rt1_r2 $R2 $W1 rt_p14m_b12_r2.csv.zip=$(sub $E/rt1-emb-g) rt_p14m_test_r2.csv.zip=$(sub $S/rt1t-e-e)
PHASE=b12 RUN=$R2 B=rt1-emb-g T=rt1t-e-e TAG=rt2 REF=rt1-emb-g CUT=0.5 PREVRUN=$R1 PREVB=$B0 PREVT=$T0 bash pipeline/retrace_stage.sh
# pass 1 on the sibling chain 14n, then the interval gate that reads both chains (r11)
retrace rt1_p14n $R1N $W1 rt_p14n_b12.csv.zip=$(sub $E/sx-x9-p14nr9) rt_p14n_test.csv.zip=$(sub $S/v4p14n-r9-s2)
RUN=$R1N B=sx-x9-p14nr9 T=v4p14n-r9-s2 TAG=rt1n REF=sx-x9-p14nr9 CUT=0.55 bash pipeline/retrace_stage.sh
P=$ROGII_DATA/rounds/r11_pack; X="--thr 160 --emb $V --jobs 48 --rows 4"
python experiments/retrace_edit.py extract $R1N sx-x9-p14nr9 --out r11-x14n $X
python experiments/retrace_edit.py extract $R1 $B0 --out r11-x14m $X
python experiments/stage_r11/pack.py $P 14n:r11-x14n:rt1n-emb-g 14m:r11-x14m:rt1-emb-g
mkdir -p ~/r11/round11 && cp -r experiments/interval_gate ~/r11/work11 && cp experiments/stage_r11/score.py ~/r11/round11/ && ln -sfn $P/full ~/r11/round11/data
( cd ~/r11 && python -B work11/reproduce.py --recipe experts --stack t14m --seed 73 && python - <<'PY'
import numpy as np, pandas as pd
m = np.load("work11/scratch/t14m/experts_t14m_73.npy")
pd.DataFrame({"iv": np.arange(len(m)), "take": m > 0}).to_parquet("take_experts_full_t14m_73.parquet")
PY
)
python experiments/stage_r11/check.py $P/full/t14m $B0 rt1-emb-g --apply ~/r11/take_experts_full_t14m_73.parquet r11f-experts-t14m-73 r11-x14m
python experiments/retrace_edit.py extract $R1T $T0 --out r11t-x14m --tag test $X
python experiments/retrace_edit.py extract $R1N v4p14n-r9-s2 --out r11t-x14n --tag test $X
python experiments/stage_r11/pack.py --test $P 14m:r11t-x14m:rt1t-e-e 14n:r11t-x14n:rt1nt-e-e
( cd ~/r11 && python -B work11/apply_test_r11.py $P/test 73 )
python experiments/stage_r11/apply_test.py $P/test/t14m ~/r11/take_experts_test_t14m_73.parquet $T0 r11t-x14m r11t-experts-14m
# pass 2 (rt1, crops shifted by half a zone) and pass 3 (rtb)
B1=r11f-experts-t14m-73 T1=r11t-experts-14m
retrace rt1_r2x $R2X $W1 rt_p14m_b12_r2x.csv.zip=$(sub $E/$B1) rt_p14m_test_r2x.csv.zip=$(sub $S/$T1)
RUN=$R2X B=$B1 T=$T1 TAG=rt2x REF=$B1 CUT=0.5 PREVRUN=$R1 PREVRUNT=$R1T PREVB=$B0 PREVT=$T0 bash pipeline/retrace_stage.sh
retrace rtb $RB embed9bt_last.pt=$KIN/weights/embed9bt_last.pt rt_p14m_b12_r3.csv.zip=$(sub $E/rt2x-emb-g) rt_p14m_test_r3.csv.zip=$(sub $S/rt2xt-e-e); cp $RB/last.pt $KIN/weights/rtb_last.pt
RUN=$RB B=rt2x-emb-g T=rt2xt-e-e TAG=rtb REF=rt2x-emb-g CUT=0.5 PREVRUN=$R2X PREVB=$B1 PREVT=$T1 \
  PREV2RUN=$R1 PREV2RUNT=$R1T PREV2B=$B0 PREV2T=$T0 BASEB=$B0 BASET=$T0 bash pipeline/retrace_stage.sh
