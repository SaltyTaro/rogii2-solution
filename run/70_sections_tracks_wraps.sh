#!/usr/bin/env bash
# GPU (secnet ~2.2 h, zonenet ~2.5 h, wrapnet 1.4 h + 1.0 h) + CPU (~8 h). Three networks that read the page layout:
#   secnet: rows where one log section ends and the next starts; zonenet: which tracks are annotated and where their
#   borders are; wrapnet: rows where a curve leaves its scale on one side and goes on at the other.
# Then their edits, gap filling and the repair of identity swaps, each behind a gate fitted out of fold on two labelled
# files of batch 12 (c / rtb4-*: crop route, r / rt1fc-*: full-scan route).
source ~/rogii/run/env.sh
export CUDA_VISIBLE_DEVICES=${GPU:-0} F=$FULL_ROOT
SD=$ROGII_DATA/secdet ZN=$ROGII_DATA/zonenet WN=$ROGII_DATA/wrapnet
ALL="b12 b01 b02 b03 b04 b05 b06 b07 b08 b09 b10 b11"
net() { env $1_RUN=$2 KAGGLE_INPUT=$3 KAGGLE_OUT=$4 python kernels/${1,,}/${1,,}.py; }     # NAME RUN IN OUT
take secdet/model2.pt $SD/model2.pt; take secnet/convnext_tiny.pt $SD/net_v1/convnext_tiny.pt; take zonenet/zonenet.pt $ZN/run_v1/zonenet.pt
for v in v1 v3; do take wrapnet_$v/wrapnet.pt $WN/run_$v/wrapnet.pt; done
# --- section boundaries
# a small first detector (ResNet-18, CPU, ~1.7 h): trained on random rows, then on the rows it is wrong about ("mined").
# Those rows are the hard negatives of the section network, and its scores are features of the gate (secwin.py)
if ! have $SD/model2.pt; then
  python experiments/secdet.py build $ALL --jobs 52
  python experiments/secdet.py train --epochs 10 --threads 48 --bs 96
  OMP_NUM_THREADS=1 python experiments/secdet.py mine $ALL --jobs 60
  python experiments/secdet.py train --src mined --init base --tag 2 --epochs 6 --lr 1e-3 --threads 48
fi
for s in b12 test; do OMP_NUM_THREADS=1 python experiments/secdet.py scan $s --tag 2 --jobs 60; done
have $SD/net_v1/convnext_tiny.pt || { python experiments/secnet_data.py $ALL; mkdir -p $SD/net_v1; net SECNET v1 $SD/tiles $SD/net_v1; }
for s in b12 test; do OMP_NUM_THREADS=1 python experiments/secnet_scan.py $s $SD/net_v1/convnext_tiny.pt --out v1 --jobs 62; done
export OMP_NUM_THREADS=8
ROGII_DATA=/data/rogii python experiments/secwin.py cands rtb4-emb-g --net v1 --out v1_c
ROGII_DATA=$F python experiments/secwin.py cands sx-x9-p14gr9 --net v1 --out v1_g
ROGII_DATA=$F python experiments/secwin.py cands rt1fc-bf --net v1 --out v1_r
ROGII_DATA=/data/rogii python experiments/secwin.py cands sx-x9-p14mr9 --net v1 --out v1_m
python experiments/secwin_fit.py b12 --net v1 --othr 0.6
for x in c:rtb4-win1 r:rt1fc-win1 g:p14gr9-win1; do python experiments/secwin_fit.py score --net v1 --files ${x%%:*} --othr 0.6 --out ${x#*:}; done
python experiments/secwin.py cands rtb4t-e-e-bf --set test --net v1 --out v1_test
python experiments/secwin_fit.py test --net v1 --name rtb4t-e-e-bf --out rtb4t-win1 --othr 0.6
python experiments/boundary_fix.py $(sub $S/rtb4t-win1) --out $(sub $S/rtb4t-win1-bf)
# --- annotated tracks
if ! have $ZN/run_v1/zonenet.pt; then
  python experiments/zonenet_data.py $ALL; mkdir -p $ZN/run_v1; net ZONENET v1 $ZN/tiles $ZN/run_v1
fi
if [ ! -d $ZN/pred_v1/zone_test ]; then
  python experiments/zonenet_data.py --scan b12 test; mkdir -p $ZN/scan $ZN/pred_v1; mv $ZN/tiles/scan_* $ZN/scan/
  python kernels/zonenet/zonenet.py infer $ZN/run_v1/zonenet.pt $ZN/scan $ZN/pred_v1
fi
python experiments/zonecut.py cands rt1fc-win1 --net v1 --out r_v1
python experiments/zonecut.py cands p14gr9-win1 --net v1 --out g_v1
# --- wrapped curves: two networks (v3 sees less of the path beside the borders), averaged
have $WN/run_v3/wrapnet.pt || { python experiments/wrapnet_data.py train $ALL; for v in v1 v3; do mkdir -p $WN/run_$v; net WRAPNET $v $WN/tiles $WN/run_$v; done; }
if [ ! -d $WN/run_v13/pred ]; then
  python experiments/wrapnet_data.py pred rtb4-win1 --set b12 --borders v1 --out cv2
  python experiments/wrapnet_data.py pred rt1fc-win1 --set b12 --borders v1 --out rv2
  python experiments/wrapnet_data.py pred rtb4t-win1-bf --set test --borders v1 --out tv2
  mkdir -p $WN/pred_tiles; mv $WN/tiles/pred_* $WN/pred_tiles/
  for v in v1 v3; do python kernels/wrapnet/wrapnet.py infer $WN/run_$v/wrapnet.pt $WN/pred_tiles $WN/run_$v/pred; keep $WN/pred_tiles/*.csv $WN/run_$v/pred; done
  python run/wrap_mean.py run_v13 run_v1 run_v3
fi
Q="--run $WN/run_v13/pred --borders v1 --jobs 30"
python experiments/wrap.py net rtb4-win1 --pred cv2 $Q --out wc13
python experiments/wrap.py net rt1fc-win1 --pred rv2 $Q --out wr13
python experiments/wrap.py net rtb4t-win1-bf --set test --pred tv2 $Q --out wt13
# --- the chain on batch 12
export OMP_NUM_THREADS=44
python experiments/bridge41.py $(sub $E/rtb4-win1) --out $(sub $E/rtb4-b41)
python experiments/bridge41.py $(sub $E/rt1fc-win1) --out $(sub $E/rt1fc-b41)
python experiments/gapfill.py cands rtb4-b41 --out gc1; python experiments/gapfill.py cands rt1fc-b41 --out gr1
python experiments/gapfill.py fit gc1 gr1 --thr 0.5 --score 1 --save rtb4-b41f
python experiments/gapfill.py fit gr1 gc1 --thr 0.5 --score 1 --save rt1fc-b41f
python experiments/gapfill.py cands rtb4-b41f --jumps --out jc1; python experiments/gapfill.py cands rt1fc-b41f --jumps --out jr1
python experiments/gapfill.py fit jc1 jr1 --thr 0.6 --score 1 --save rtb4-b41fj
python experiments/swapfix.py cands rtb4-b41fj --out sc2 --jobs 30; python experiments/swapfix.py cands rt1fc-b41f --out sr2 --jobs 30
python experiments/swapfix.py fit sc2 sr2 --thr 0.4 0.5 --score 2 --save rtb4-b41fjs2
python run/swap_second_file.py                 # the first pass on the full-scan file -> eval/rt1fc-b41fs2
python experiments/swapfix.py cands rtb4-b41fjs2 --out sc3 --jobs 30; python experiments/swapfix.py cands rt1fc-b41fs2 --out sr3 --jobs 30
python experiments/swapfix.py fit sc3 sr3 --thr 0.5 --score 1 --save rtb4-b41fjs3
python experiments/wrap.py fit wc13 wr13 --gate free --thr 0.4 --score 1 --on rtb4-b41fjs3 --save rtb4-b41fjsw
python experiments/zonecut.py cands rtb4-b41fjsw --net v1 --out c_b41fjsw
python experiments/zonecut.py fit c_b41fjsw r_v1 g_v1 --thr 0.5 --score 1 --save rtb4-b41fjswz
python experiments/boundary_fix.py $(sub $E/rtb4-b41fjswz) --out $(sub $E/rtb4-b41fjswz-bf)
python experiments/shift_y.py $(sub $E/rtb4-b41fjswz-bf) --out $(sub $E/rtb4-b41fjswz-bfy)
# --- and on test
python experiments/bridge41.py $(sub $S/rtb4t-win1-bf) --out $(sub $S/rtb4t-b41)
python experiments/gapfill.py cands rtb4t-b41 --set test --out gt1 --jobs 44
python experiments/gapfill.py test gc1 gr1 --tcands gt1 --thr 0.5 --out rtb4t-b41f
python experiments/gapfill.py cands rtb4t-b41f --set test --jumps --out jt1 --jobs 40
python experiments/gapfill.py test jc1 jr1 --tcands jt1 --thr 0.6 --out rtb4t-b41fj
python experiments/swapfix.py cands rtb4t-b41fj --set test --out st2 --jobs 30
python experiments/swapfix.py test sc2 sr2 --tcands st2 --thr 0.4 --out rtb4t-b41fjs2
python experiments/swapfix.py cands rtb4t-b41fjs2 --set test --out st3 --jobs 30
python experiments/swapfix.py test sc3 sr3 --tcands st3 --thr 0.5 --out rtb4t-b41fjs3
python experiments/wrap.py test wc13 wr13 --gate free --tcands wt13 --thr 0.4 --on rtb4t-b41fjs3 --out rtb4t-b41fjsw
python experiments/zonecut.py cands rtb4t-b41fjsw --set test --net v1 --out t_b41fjsw
python experiments/zonecut.py test c_b41fjsw r_v1 g_v1 --tcands t_b41fjsw --out rtb4t-b41fjswz --thr 0.5
python experiments/boundary_fix.py $(sub $S/rtb4t-b41fjswz) --out $(sub $S/rtb4t-b41fjswz-bf)
python experiments/shift_y.py $(sub $S/rtb4t-b41fjswz-bf) --out $(sub $S/rtb4t-b41fjswz-bfy)
python experiments/check_sub.py $(sub $S/rtb4t-b41fjswz-bfy)
