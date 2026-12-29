#!/usr/bin/env bash
# Build panel features for the main pipeline. WITH_SCALE=1 also writes Scale.
set -euo pipefail
if [[ $mode == fit ]]; then
    python "$C/panels.py" train "$T/panel" --maximum 6 --jobs 23
    python "$C/panel_net.py" "$T/panel" "$U/panel1.pt" --steps 22500 --batch 14 --threads 16 --width 24
    release_arrays panel
fi
python "$C/panels.py" validation "$T/panelval" --jobs 23
python "$C/panel_net.py" "$T/panelval" "$U/panel1.pt" --out "$T/pmval" --batch 16 --threads 16
python "$C/panel_support.py" "$T/base" "$T/pmval" "$T/pm-val.parquet" --jobs 14
if [[ $mode == fit ]]; then
    python "$C/withdraw.py" "$T/base" "$T/gt" "$T/withdraw.parquet" --derive --jobs 17
    python "$C/panel_judge.py" "$T/pm-val.parquet" "$U/judge.pkl" "$T/judge-val.parquet" --targets "$T/withdraw.parquet" --threads 12
fi
python "$C/panel_judge.py" "$T/pm-val.parquet" "$U/judge.pkl" "$T/j2-val.parquet" --replay --threads 11
if [[ ${WITH_SCALE:-0} == 1 ]]; then
    python "$C/panel_apply.py" "$T/curve" "$T/j2-val.parquet" --variants joint --output "$out/d19-scale/validation.zip" --jobs 21
fi
release_arrays panelval pmval

python "$C/panels.py" test "$T/paneltest" --jobs 16
python "$C/panel_net.py" "$T/paneltest" "$U/panel1.pt" --out "$T/pmtest" --batch 16 --threads 17
python "$C/panel_support.py" "$T/test" "$T/pmtest" "$T/pm-test.parquet" --test --jobs 19
python "$C/panel_judge.py" "$T/pm-test.parquet" "$U/judge.pkl" "$T/j2-test.parquet" --threads 12
if [[ ${WITH_SCALE:-0} == 1 ]]; then
    python "$C/panel_apply.py" "$T/curvetest" "$T/j2-test.parquet" --variants joint --output "$out/d19-scale/submission.csv.zip" --jobs 19
fi
release_arrays paneltest pmtest
