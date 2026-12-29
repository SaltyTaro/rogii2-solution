#!/usr/bin/env bash
# GPU, ~6 h. Every model once more on the uncut scans of batch 12 (test is always inferred on whole scans).
source ~/rogii/run/env.sh
export CUDA_VISIBLE_DEVICES=${GPU:-0}
f() { unet infer_full_$1 $A/$2 $3=$KIN/weights/$3; }
f v3 rogii-infer-full-v3-1208-0013 unet_v2_best.pt;     f v4 rogii-infer-full-v4-1208-0013 unet_v3_best.pt
f v13 rogii-infer-full-v13-1208-0013 embed6c_best.pt;   f v14 rogii-infer-full-v14-1208-0013 embed7c_best.pt
f v15 rogii-infer-full-v15-1208-0013 embed7ct_best.pt;  f v16 rogii-infer-full-v16-1208-0013 embed8s_best.pt
f v17 rogii-infer-full-v17-1208-0013 embed9st_best.pt;  f v18 rogii-infer-full-v18-1208-0013 embed8b_best.pt
f v9a rogii-infer-full-v9a-1209-0220 embed2_best.pt;    f v9b rogii-infer-full-v9b-1209-0220 embed2t_best.pt
f v10a rogii-infer-full-v10a-1209-0223 embed3_final_best.pt; f v10b rogii-infer-full-v10b-1209-0223 embed3t_final_best.pt
unet infer_e9btlast_full $A/rogii-infer-e9btlast-full-1206-0804 embed9bt_last.pt=$KIN/weights/embed9bt_last.pt
