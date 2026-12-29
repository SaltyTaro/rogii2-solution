#!/usr/bin/env bash
# Sourced after Pivot. This stage prepares decisions before the final edit
# because a change in the number of curves renumbers the surviving paths.
set -euo pipefail
prior_root=${FULL_SCAN_ROOT:-/data/rogii_f}
python "$C/archive.py" "$prior_root/eval/sx-v4-pool14r-r1-r3/submission.csv.zip" "$T/aux" --jobs 11
python "$C/compare_traces.py" "$T/vector" "$T/aux" "$T/alt-vector.parquet" --jobs 12
python "$C/junctions.py" "$T/pivot" "$T/junctions-val.parquet" --jobs 26
if [[ $mode == fit ]]; then
    python "$C/upright.py" train "$T/uptrain" --jobs 27 --maximum 3
    python "$C/upright_net.py" "$T/uptrain" "$U/up1.pt" --steps 22000 --threads 18 --width 20
    release_arrays uptrain
fi
python "$C/upright.py" validation "$T/upval" --jobs 22
python "$C/upright_net.py" "$T/upval" "$U/up1.pt" --out "$T/u1val" --threads 16
python "$C/upright_support.py" "$T/vector" "$T/u1val" "$T/upval" "$T/ups-val.parquet" --jobs 16
if [[ $mode == fit ]]; then
    python "$C/withdraw.py" "$T/pivot" "$T/gt" "$T/withdraw-pivot.parquet" --derive --jobs 23
    python "$C/archive.py" "$prior_root/eval/rt1fc-bf/submission.csv.zip" "$T/full" --jobs 22
    python "$C/withdraw.py" "$T/full" "$T/gt" "$T/withdraw-full.parquet" --derive --jobs 23
    python "$C/junctions.py" "$T/full" "$T/junctions-full.parquet" --jobs 34
    python "$C/compare_traces.py" "$T/full" "$T/aux" "$T/alt-full.parquet" --jobs 12
    python "$C/upright_support.py" "$T/full" "$T/u1val" "$T/upval" "$T/ups-full.parquet" --jobs 13
    python "$C/panels.py" validation "$T/ctval" --jobs 23
    python "$C/panel_net.py" "$T/ctval" "$U/panel1.pt" --out "$T/ctmaps" --batch 16 --threads 16
    python "$C/panel_support.py" "$T/full" "$T/ctmaps" "$T/pm-full.parquet" --jobs 14
    python "$C/panel_judge.py" "$T/pm-full.parquet" "$U/judge.pkl" "$T/j2-full.parquet" --replay --threads 11
    release_arrays full ctval ctmaps
fi
release_arrays upval u1val aux

python "$C/archive.py" "$prior_root/subs/v4p14rcnn-r1x-r3/submission.csv.zip" "$T/auxtest" --test --jobs 12
python "$C/compare_traces.py" "$T/vectortest" "$T/auxtest" "$T/alt-test.parquet" --test --jobs 16
python "$C/junctions.py" "$T/pivottest" "$T/junctions-test.parquet" --test --jobs 24
python "$C/upright.py" test "$T/uptest" --jobs 16
python "$C/upright_net.py" "$T/uptest" "$U/up1.pt" --out "$T/u1test" --threads 16
python "$C/upright_support.py" "$T/vectortest" "$T/u1test" "$T/uptest" "$T/ups-test.parquet" --jobs 16
release_arrays auxtest uptest u1test

for tag in ct1 ct2 ct3; do
    train_ct=(--replay)
    if [[ $mode == fit ]]; then
        train_ct=(--targets "$T/withdraw-pivot.parquet")
        if [[ $tag != ct1 ]]; then
            train_ct+=(--rounds 3 --extra "$T/junctions-full.parquet" "$T/alt-full.parquet" "$T/j2-full.parquet" "$T/ups-full.parquet" "$T/withdraw-full.parquet")
            if [[ $tag == ct2 ]]; then
                train_ct+=(--seed 195678)
            else
                train_ct+=(--seed 193334 --short)
            fi
        fi
    fi
    threads=16
    if [[ $tag == ct1 ]]; then threads=15; fi
    python "$C/continuity.py" "$T/junctions-val.parquet" "$T/alt-vector.parquet" "$T/j2-val.parquet" "$T/ups-val.parquet" "$U/$tag.pkl" "$T/$tag.parquet" --threads "$threads" "${train_ct[@]}"
    python "$C/continuity.py" "$T/junctions-test.parquet" "$T/alt-test.parquet" "$T/j2-test.parquet" "$T/ups-test.parquet" "$U/$tag.pkl" "$T/$tag-test.parquet" --threads 13
done
