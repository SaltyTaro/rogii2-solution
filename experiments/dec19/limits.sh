#!/usr/bin/env bash
# Sourced after parts.sh. The input to each model is the original parent on
# which it was fitted. Combine only changes affecting separate vertices.
set -euo pipefail
train_limits=(--validation)
if [[ $mode == fit ]]; then
    python "$C/release.py" "$T/lateralends" "$T/lateralends.zip" --jobs 6
    python "$E/pairs.py" "$T/lateralends.zip" "$T/longer-pairs" --jobs 9
    train_limits=(--truth "$T/gt" --pairs "$T/longer-pairs")
fi
python "$C/longer.py" "$T/lateralends" "$T/longer" --prior "$T/resid" "${train_limits[@]}" --jobs 8
run_folds "$C/hinge_net.py" "$T/longer" lg1 5 10 reserve --longer --epochs 9 --seed 194961 --partition 193539
python "$C/longer_apply.py" "$T/lateralends" "$T/longer" "$T/lg1" --variants shift --cache "$T/range" --jobs 16
release_arrays longer lg1
python "$C/longer.py" "$T/lateralendstest" "$T/longertest" --prior "$T/residtest" --jobs 14
python "$C/hinge_net.py" "$T/longertest" "$T/lg1test" --longer --mode test --threads 13 --models "$U/lg1-"{0,1,2}.pt
python "$C/longer_apply.py" "$T/lateralendstest" "$T/longertest" "$T/lg1test" --test --variants shift --cache "$T/rangetest" --jobs 17
release_arrays longertest lg1test

python "$C/reach.py" "$T/resid" "$T/reach" "${train_resid[@]}" --jobs 10
run_folds "$C/hinge_net.py" "$T/reach" re1 7 11 reserve --terminals --seed 197946 --partition 192433 --epochs 7
python "$C/reach_apply.py" "$T/range" "$T/reach" "$T/re1" --anchor "$T/resid" --variants short_45 --cache "$T/extend" --jobs 15
release_arrays reach re1
python "$C/reach.py" "$T/residtest" "$T/reachtest" --jobs 23
python "$C/hinge_net.py" "$T/reachtest" "$T/re1test" --mode test --threads 17 --terminals --models "$U/re1-"{0,1,2}.pt
python "$C/reach_apply.py" "$T/rangetest" "$T/reachtest" "$T/re1test" --anchor "$T/residtest" --variants short_45 --test --cache "$T/extendtest" --jobs 19
release_arrays reachtest re1test

python "$C/level.py" "$T/lateralends" "$T/level" "${train_limits[@]}" --jobs 12
run_folds "$C/level_net.py" "$T/level" lv1 6 10 reserve
python "$C/level_apply.py" "$T/extend" "$T/level" "$T/lv1" --variants near --cache "$T/aligned" --jobs 13
release_arrays level lv1
python "$C/level.py" "$T/lateralendstest" "$T/leveltest" --jobs 20
python "$C/level_net.py" "$T/leveltest" "$T/lv1test" --mode test --threads 11 --models "$U/lv1-"{0,1,2}.pt
python "$C/level_apply.py" "$T/extendtest" "$T/leveltest" "$T/lv1test" --variants near --cache "$T/alignedtest" --jobs 17
release_arrays leveltest lv1test
