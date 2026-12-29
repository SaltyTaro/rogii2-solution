#!/usr/bin/env bash
# CPU, minutes. The submitted file: colour scans (RGB, RGBA) from stage guard, the other scans (1-bit, palette, grey)
# from stage track, which is one step earlier. Batch 12 twin and its score for comparison.
source ~/rogii/run/env.sh
python experiments/dec20_final/hybrid.py b12  d20-guard d20-track $(sub $E/final)      # ours: 0.924688
python experiments/dec20_final/hybrid.py test d20-guard d20-track $(sub $S/final)      # ours: public 0.9181, private 0.9208
python experiments/check_sub.py $(sub $S/final)
echo "submission: $(sub $S/final)"
