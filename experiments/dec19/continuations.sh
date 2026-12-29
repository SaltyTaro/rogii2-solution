#!/usr/bin/env bash
# Search for short continuations of the ink observed at the terminal vertices.
# Each candidate is relative to the curve before any new vertices were added.
set -euo pipefail
train_fan=(--validation)
if [[ $mode == fit ]]; then
    python "$C/release.py" "$T/axes" "$T/axes.zip" --jobs 18
    python "$E/pairs.py" "$T/axes.zip" "$T/axes-pairs" --jobs 22
    train_fan=(--truth "$T/gt" --pairs "$T/axes-pairs")
fi
python "$C/fan.py" "$T/axes" "$T/fan" "${train_fan[@]}" --jobs 27
run_folds "$C/hinge_net.py" "$T/fan" fan1 12 16 reserve --fan --seed 191979 --partition 190482 --epochs 11 --width 32
python "$C/fan_apply.py" "$T/axes" "$T/fan" "$T/fan1" --variants far_past20 --cache "$T/next" --jobs 22
release_arrays fan fan1

python "$C/fan.py" "$T/axestest" "$T/fantest" --jobs 26
python "$C/hinge_net.py" "$T/fantest" "$T/fan1test" --fan --mode test --models "$U/fan1-"{0,1,2}.pt --threads 18
python "$C/fan_apply.py" "$T/axestest" "$T/fantest" "$T/fan1test" --test --variants far_past20 --cache "$T/nexttest" --jobs 21
release_arrays fantest fan1test

python "$C/long_fan.py" "$T/axes" "$T/fanwide" "${train_fan[@]}" --jobs 22
run_folds "$C/hinge_net.py" "$T/fanwide" fan2 12 14 reserve --fan --scale 2 --seed 192044 --partition 198167 --epochs 9 --width 24
python "$C/long_fan_apply.py" "$T/next" "$T/axes" "$T/fanwide" "$T/fan2" --variants arc24 --cache "$T/tips24" --jobs 19
release_arrays fanwide fan2
python "$C/long_fan.py" "$T/axestest" "$T/fanwidetest" --jobs 19
python "$C/hinge_net.py" "$T/fanwidetest" "$T/fan2test" --fan --scale 2 --mode test --models "$U/fan2-"{0,1,2}.pt --threads 18
python "$C/long_fan_apply.py" "$T/nexttest" "$T/axestest" "$T/fanwidetest" "$T/fan2test" --test --variants arc24 --cache "$T/tips24test" --jobs 23
release_arrays fanwidetest fan2test

python "$C/check_ends.py" "$T/axes" "$T/next" "$T/tips24" "$out/end-check.csv" --truth "$T/gt" --jobs 22
python "$C/check_ends.py" "$T/axestest" "$T/nexttest" "$T/tips24test" "$out/end-test.csv" --jobs 19
