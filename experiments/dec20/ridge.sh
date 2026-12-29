#!/usr/bin/env bash
# Recover persistent, nearly vertical strokes on the result of line.sh.
source experiments/dec20/environment.sh
if [[ "$FIT_MODE" == replay ]]; then
    cp --no-clobber "${WEIGHTS:-$D/dec20}/up1.pt" "$U/"
else
    python $H/depth_columns.py train $T/uptrain --jobs 21
    python $H/ink_density.py $T/uptrain $U/up1.pt --threads 21 --bf16 --steps 5200 --batch 26
    release_arrays uptrain
fi
python $H/depth_columns.py b12 $T/upval --jobs 16
python $H/ink_density.py $T/upval $U/up1.pt --out $T/uph --threads 16 --bf16
python $H/column_paths.py $T/limit $T/uph $U/paths.parquet --jobs 19
python $H/recurrent.py $T/limit $U/paths.parquet --cache $T/recur --variants narrow --jobs 18
release_arrays upval uph

python $H/depth_columns.py test $T/uptest --jobs 18
python $H/ink_density.py $T/uptest $U/up1.pt --out $T/upht --threads 16 --bf16
release_arrays uptest
python $H/column_paths.py $T/limitt $T/upht $U/pathst.parquet --test --jobs 17
python $H/recurrent.py $T/limitt $U/pathst.parquet --cache $T/recurt --test --variants narrow --jobs 18
release_arrays upht
python $C/release.py $T/recur "$U/ridge-eval/submission.csv.zip" --jobs 21
python $C/release.py $T/recurt "$U/ridge-test/submission.csv.zip" --test --jobs 21
python "$H/changed.py" "$T" "$U/ridge-changes.csv" solo line limit recur
