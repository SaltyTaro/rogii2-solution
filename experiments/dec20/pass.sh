#!/usr/bin/env bash
# Start from the private d19-summit validation and test files. No uploads.
source experiments/dec20/environment.sh
if [[ "$FIT_MODE" == replay ]]; then
    for model in s1-{0,1,2}.pt f1-{0,1,2}.pt sides1.pt x1.pkl; do
        cp --no-clobber "${WEIGHTS:-$D/dec20}/$model" "$U/"
    done
fi

python $C/archive.py d19-summit $T/base --truth $T/gt --jobs 24
python $C/archive.py d19-summit $T/test --test --jobs 24
python $H/seams.py $T/base --cache $T/seam --variants narrow --jobs 22
python $H/seams.py $T/test --cache $T/seamtest --variants narrow --jobs 22
python $C/release.py $T/seam $T/seam.zip --jobs 20
python $E/pairs.py $T/seam.zip $T/spairs --jobs 24

python $H/sprout.py $T/seam $T/spr --truth $T/gt --pairs $T/spairs --jobs 26
bash $H/folds.sh $C/hinge_net.py "$T/spr" s1 13 --fan --seed 200111 --partition 200110 --epochs 12 --width 32
python $H/sprout_apply.py $T/seam $T/spr $T/s1 --cache $T/grow --variants normal_room16 --jobs 15
release_arrays spr s1
python $H/sprout.py $T/seamtest $T/sprt --jobs 20
python $C/hinge_net.py $T/sprt $T/s1t --fan --mode test --models $U/s1-{0,1,2}.pt --threads 16
python $H/sprout_apply.py $T/seamtest $T/sprt $T/s1t --test --cache $T/growtest --variants normal_room16 --jobs 16
release_arrays sprt s1t

python $H/flanks.py $T/seam $T/flank --truth $T/gt --pairs $T/spairs --jobs 31
bash $H/folds.sh $H/flanks_net.py "$T/flank" f1 14
python $H/flanks_apply.py $T/seam $T/f1 --data $T/flank --variants tempered_steady --cache $T/shape --jobs 20
release_arrays flank f1
python $H/flanks.py $T/seamtest $T/flankt --jobs 30
python $H/flanks_net.py $T/flankt $T/f1t --mode test --models $U/f1-{0,1,2}.pt --threads 18
python $H/flanks_apply.py $T/seamtest $T/f1t --data $T/flankt --test --variants tempered_steady --cache $T/shapetest --jobs 17
release_arrays flankt f1t
python $H/blend.py $T/seam $T/shape $T/grow --cache $T/both --jobs 16
python $H/blend.py $T/seamtest $T/shapetest $T/growtest --cache $T/bothtest --jobs 18
release_arrays shape grow shapetest growtest

if [[ "$FIT_MODE" == fit ]]; then
    python $H/two_sides.py $T/sides --jobs 23
    python $H/sides_net.py $T/sides $U/sides1.pt --threads 21 --epochs 12
    release_arrays sides
fi
python $H/edge_tracks.py $T/both $T/sideval --jobs 23
python $H/edge_tracks.py $T/bothtest $T/sidetest --jobs 23 --test
python $H/sides_read.py $T/sideval $U/sides1.pt $T/border --views 4 --threads 19
python $H/sides_read.py $T/sidetest $U/sides1.pt $T/bordert --views 4 --threads 19
release_arrays sideval sidetest
python $H/crossings.py $T/sideval $T/border $T/cv.parquet --jobs 19
python $H/crossings.py $T/sidetest $T/bordert $T/ct.parquet --test --jobs 23
python $H/cross_detail.py $T/both $T/cv.parquet $U/detail.parquet --jobs 24
python $H/cross_detail.py $T/bothtest $T/ct.parquet $U/detail_t.parquet --test --jobs 25
python $H/edge_context.py $T/both $U/detail.parquet $U/edge.parquet --jobs 24
python $H/edge_context.py $T/bothtest $U/detail_t.parquet $U/edge_t.parquet --test --jobs 28
python $H/wrapfresh.py patches $T/both $U/detail.parquet $U/edge.parquet $T/fwval --jobs 20
python $H/wrapfresh.py infer $D/wrapnet/run_v3/wrapnet.pt $T/fwval $U/fresh.parquet --threads 22
release_arrays fwval
python $H/wrapfresh.py patches $T/bothtest $U/detail_t.parquet $U/edge_t.parquet $T/fwtest --jobs 20 --test
python $H/wrapfresh.py infer $D/wrapnet/run_v3/wrapnet.pt $T/fwtest $U/fresh_t.parquet --threads 22
release_arrays fwtest
python $H/scale_value.py $T/both $T/gt $U/detail.parquet $U/crosslab.parquet --jobs 27
python $H/cross_net.py $U $U/x1.pkl $U/x1.parquet --mode "$FIT_MODE" --threads 5
python $H/cross_net.py $U $U/x1.pkl $U/x1_t.parquet --mode test --threads 5
python $H/cross_apply.py $T/both $U/x1.parquet --variants color_wide --cache $T/pass --jobs 18
python $H/cross_apply.py $T/bothtest $U/x1_t.parquet --variants color_wide --cache $T/passtest --jobs 18
python $C/release.py $T/pass "$U/pass-eval/submission.csv.zip" --jobs 21
python $C/release.py $T/passtest "$U/pass-test/submission.csv.zip" --test --jobs 21
python $E/pairs.py "$U/pass-eval/submission.csv.zip" "$T/ppairs" --jobs 24
