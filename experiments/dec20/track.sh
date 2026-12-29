#!/usr/bin/env bash
# Continue from shade.sh in the same private scratch space.
source experiments/dec20/environment.sh
if [[ "$FIT_MODE" == replay ]]; then
    for model in rv1-{0,1,2}.pt a1.pkl; do
        cp --no-clobber "${WEIGHTS:-$D/dec20}/$model" "$U/"
    done
fi

python $E/pairs.py "$U/shade-eval/submission.csv.zip" "$T/hpairs" --jobs 21
python $H/sweep.py $T/shade $T/sweep --truth $T/gt --pairs $T/hpairs --jobs 20
bash $H/folds.sh $H/sweep_net.py $T/sweep rv1 13
python $H/sweep_apply.py $T/shade $T/sweep $T/rv1 --cache $T/polish --variants tiny_partial --jobs 23
release_arrays sweep rv1
for i in {0..3}; do
    tag="sweept$i"
    python $H/sweep.py $T/shadet "$T/$tag" --jobs 21 --shard "$i" 4
    python $H/sweep_net.py "$T/$tag" $T/rv1t --mode test --models $U/rv1-{0,1,2}.pt --tables $T/rv1tables --threads 21
    release_arrays "$tag"
done
python $H/sweep_apply.py $T/shadet $T/rv1tables $T/rv1t --cache $T/polisht --test --variants tiny_partial --jobs 20
release_arrays rv1t rv1tables

for m in 18 14 16 13; do
    python $C/archive.py "/data/rogii_f/eval/v${m}b12-split/submission.csv.zip" "$T/views/v$m" --jobs 17
    python $C/archive.py "v$m-split-ms" "$T/seen/v$m" --test --jobs 14
done
python $H/agreement.py $T/base $T/views $T/agree --jobs 23
if [[ "$FIT_MODE" == fit ]]; then
    python $C/archive.py /data/rogii_f/eval/rt1fc-bf/submission.csv.zip $T/full --jobs 18
    python $H/agreement.py $T/full $T/views $T/agree_f --jobs 23
    python $H/balance.py $T/base $T/views $T/agree $T/gt $U/labels.parquet --jobs 22
    python $H/balance.py $T/full $T/views $T/agree_f $T/gt $U/labels_f.parquet --jobs 22
    extra=(--labels $U/labels.parquet --extra $T/agree_f $U/labels_f.parquet)
else
    extra=()
fi
python $H/agreement_net.py "$FIT_MODE" $T/agree $U/a1.pkl $U/a1.parquet "${extra[@]}"
python $H/agreement.py $T/test $T/seen $T/agree_t --test --jobs 23
python $H/agreement_net.py test $T/agree_t $U/a1.pkl $U/a1_t.parquet
python $H/neighborhoods.py $U/a1.parquet $U/nei.parquet --jobs 19
python $H/neighborhoods.py $U/a1_t.parquet $U/nei_t.parquet --jobs 19 --test
python $H/consistency.py $T/polish $T/views $U/nei.parquet --variants both --cache $T/track --jobs 20
python $H/consistency.py $T/polisht $T/seen $U/nei_t.parquet --variants both --cache $T/trackt --jobs 20
python $C/release.py $T/track "$U/track-eval/submission.csv.zip" --jobs 21
python $C/release.py $T/trackt "$U/track-test/submission.csv.zip" --test --jobs 21
