#!/usr/bin/env bash
# Continue after panel.sh, with its held-out predictions still available.
source experiments/dec20/environment.sh
if [[ "$FIT_MODE" == replay ]]; then
    cp --no-clobber "${WEIGHTS:-$D/dec20}/rl-"{0,1,2}.pt "$U/"
fi
python $E/pairs.py "$U/panel-eval/submission.csv.zip" $T/jpairs --jobs 22
python $H/refine_line.py $T/solo --dest $T/rline --truth $T/gt --pairs $T/jpairs --jobs 24
bash $H/folds.sh $C/chord_net.py $T/rline rl 12 --epochs 7 --partition 200211 --seed 200213
python $H/refine_line.py $T/solo --scores $T/rl --cache $T/line --variants even --jobs 21
release_arrays rline rl
for i in {0..3}; do
    tag="linet$i"
    python $H/refine_line.py $T/solot --dest "$T/$tag" --shard "$i" 4 --jobs 24
    python $C/chord_net.py "$T/$tag" $T/rlt --mode test --models $U/rl-{0,1,2}.pt --threads 19
    python $H/release_arrays.py "$tag"
done
python $H/refine_line.py $T/solot --scores $T/rlt --cache $T/linet --variants even --jobs 20
release_arrays rlt

python $H/agreement.py $T/line $T/views $T/alignline --jobs 21
python $H/agreement_net.py replay $T/alignline $U/a1.pkl $U/a3.parquet --threads 14
python $H/neighborhoods.py $U/a3.parquet $U/near3.parquet --jobs 16
python $H/partial.py $T/line $U/near3.parquet --cache $T/limit --variants balanced --jobs 17
python $H/agreement.py $T/linet $T/seen $T/alignlinet --test --jobs 21
python $H/agreement_net.py test $T/alignlinet $U/a1.pkl $U/a3_t.parquet --threads 15
python $H/neighborhoods.py $U/a3_t.parquet $U/near3_t.parquet --test --jobs 16
python $H/partial.py $T/linet $U/near3_t.parquet --cache $T/limitt --variants balanced --jobs 17
