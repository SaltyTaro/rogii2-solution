#!/usr/bin/env bash
# GPU. 16 training runs in five chains; the chains are independent, the runs inside one are not. ~125 GPU h.
# The first five ran on Kaggle's 2x T4 (torchrun, one process per GPU); the others on one L40S.
#   GPU=0 bash run/10_train_unets.sh A     chains: A (then B), C, D, E
source ~/rogii/run/env.sh
export CUDA_VISIBLE_DEVICES=${GPU:-0}
w() { cp "$1" "$KIN/weights/$2"; }
KG=$K/rogii-unet
early() {  # early VERSION RUN OUTDIR [best.pt=...]: the code as it was then (its defaults changed later)
  local v=$1; shift; ROGII_SESSION_H=11.5 UNET_PY=kernels/unet/history/unet_$v.py unet "$@"
}
case ${1:?chain A, B, C, D or E} in
A)  early v1 full     $KG/20261119T140419Z                                       ; w $KG/20261119T140419Z/best.pt unet_v1_best.pt
    early v2 finetune $D3 best.pt=$KIN/weights/unet_v1_best.pt                   ; w $D3/best.pt unet_v2_best.pt
    early v4 count    $D4 best.pt=$KIN/weights/unet_v2_best.pt                   ; w $D4/best.pt unet_v3_best.pt
    early v5 holdout  $KG/v5 ; w $KG/v5/best.pt unet_v5_best.pt                  # from ImageNet, b11 and b12 held out
    early v7 embed    $KG/v7 best.pt=$KIN/weights/unet_v5_best.pt                ; w $KG/v7/best.pt unet_v7_best.pt ;;
B)  unet embed2  $A/rogii-embed2-1124-0557  best.pt=$KIN/weights/unet_v7_best.pt ; w $A/rogii-embed2-1124-0557/best.pt embed2_best.pt     # v9a
    unet embed2t $A/rogii-embed2t-1124-0558 best.pt=$KIN/weights/unet_v7_best.pt ; w $A/rogii-embed2t-1124-0558/best.pt embed2t_best.pt   # v9b
    unet embed3  $A/rogii-embed3-1124-1354  embed2_best.pt=$KIN/weights/embed2_best.pt   ; w $A/rogii-embed3-1124-1354/best.pt embed3_final_best.pt    # v10a
    unet embed3t $A/rogii-embed3t-1124-1356 embed2t_best.pt=$KIN/weights/embed2t_best.pt ; w $A/rogii-embed3t-1124-1356/best.pt embed3t_final_best.pt ;; # v10b
C)  unet embed6c  $A/rogii-embed6c-1126-0027  ; w $A/rogii-embed6c-1126-0027/best.pt embed6c_best.pt                                       # v13, ConvNeXt-T
    unet embed7c  $A/rogii-embed7c-1126-1602  embed6c_best.pt=$KIN/weights/embed6c_best.pt ; w $A/rogii-embed7c-1126-1602/best.pt embed7c_best.pt   # v14
    unet embed7ct $A/rogii-embed7ct-1127-0652 embed7c_best.pt=$KIN/weights/embed7c_best.pt ; w $A/rogii-embed7ct-1127-0652/best.pt embed7ct_best.pt # v15
    w $A/rogii-embed7ct-1127-0652/last.pt embed7ct_last.pt ;;
D)  unet embed8s  $A/rogii-embed8s-1127-0656  ; w $A/rogii-embed8s-1127-0656/best.pt embed8s_best.pt                                       # v16, ConvNeXt-S
    unet embed9st $A/rogii-embed9st-1128-1220 embed8s_best.pt=$KIN/weights/embed8s_best.pt ; w $A/rogii-embed9st-1128-1220/best.pt embed9st_best.pt ;; # v17
E)  unet embed8b  $A/rogii-embed8b-1128-1302  ; w $A/rogii-embed8b-1128-1302/best.pt embed8b_best.pt                                       # v18, ConvNeXt-B
    unet embed9bt $A/rogii-embed9bt-1128-2235 embed8b_best.pt=$KIN/weights/embed8b_best.pt ; w $A/rogii-embed9bt-1128-2235/last.pt embed9bt_last.pt
    unet infer_e9btlast $V embed9bt_last.pt=$KIN/weights/embed9bt_last.pt ;;                                                               # v19l
esac
