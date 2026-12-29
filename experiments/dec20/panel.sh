#!/usr/bin/env bash
# Separate private candidate. Run after track.sh. This never uploads a file.
source experiments/dec20/environment.sh
if [[ "$FIT_MODE" == replay ]]; then
    cp --no-clobber "${WEIGHTS:-$D/dec20}/panel1.pt" "$U/"
fi
# The connector selection only uses the existing image predictions.
python $H/detach.py $T/track $T/cv.parquet $U/detach.parquet --jobs 20
python $H/detach_apply.py $T/track $U/detach.parquet --cache $T/trim --variants medium --jobs 15
python $H/detach.py $T/trackt $T/ct.parquet $U/detacht.parquet --jobs 18
python $H/detach_apply.py $T/trackt $U/detacht.parquet --cache $T/trimt --variants medium --jobs 15

if [[ "$FIT_MODE" == fit ]]; then
    python $H/read_panels.py train $T/cards --jobs 20
    python $H/panel_count.py $T/cards $U/panel1.pt --bf16 --epochs 16 --threads 20 --batch 128
    release_arrays cards
fi
python $H/read_panels.py b12 $T/cardv --jobs 18
python $H/read_panels.py test $T/cardt --jobs 18
python $H/agreement.py $T/track $T/views $T/align --jobs 21
python $H/agreement_net.py replay $T/align $U/a1.pkl $U/a2.parquet --threads 14
python $H/neighborhoods.py $U/a2.parquet $U/near2.parquet --jobs 16
python $H/agreement.py $T/trackt $T/seen $T/alignt --test --jobs 21
python $H/agreement_net.py test $T/alignt $U/a1.pkl $U/a2_t.parquet --threads 15
python $H/neighborhoods.py $U/a2_t.parquet $U/near2_t.parquet --test --jobs 16
python $H/panel_count.py $T/cardv $U/panel1.pt --out $T/panelv --threads 18 --batch 126
python $H/panel_match.py $T/track $T/views $U/near2.parquet $T/panelv $U/pm.parquet --jobs 18
python $H/panel_count.py $T/cardt $U/panel1.pt --out $T/panelt --threads 18 --batch 126
python $H/panel_match.py $T/trackt $T/seen $U/near2_t.parquet $T/panelt $U/pm_t.parquet --jobs 18
release_arrays cardv cardt

python $H/count_actions.py $T/trim $U/near2.parquet $U/pm.parquet --cache $T/solo --variants solo --jobs 16
python $H/count_actions.py $T/trimt $U/near2_t.parquet $U/pm_t.parquet --cache $T/solot --variants solo --jobs 18
python $C/release.py $T/solo "$U/panel-eval/submission.csv.zip" --jobs 21
python $C/release.py $T/solot "$U/panel-test/submission.csv.zip" --test --jobs 21
python "$H/changed.py" "$T" "$U/panel-changes.csv" track trim solo
release_arrays trim trimt
