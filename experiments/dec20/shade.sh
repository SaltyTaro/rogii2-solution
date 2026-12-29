#!/usr/bin/env bash
# Continue from pass.sh. Use a fresh work directory for each complete run.
source experiments/dec20/environment.sh
bash "$H/mesh.sh"

if [[ "$FIT_MODE" == replay ]]; then
    for file in e1.pt hue.pt sw1-{0,1,2}.pt u1-{0,1,2}.pt; do
        cp --no-clobber "${WEIGHTS:-$D/dec20}/$file" "$U/"
    done
fi
python "$C/swath.py" "$T/pass" "$T/ext/dev" --jobs 11
python "$C/swath.py" "$T/passtest" "$T/ext/test" --jobs 12 --test
mkdir "$T/ext/group"
cp "$D/dec18/sector-training.csv" "$T/ext/group/train.csv"
python "$E/pens.py" "$T/ext" "$T/ext/lab" --jobs 12
python "$C/pigment.py" "$T/ext/"{lab,dev,test} --out "$T/pigment.parquet" --jobs 16
python "$C/azimuth.py" "$T/ext/lab" "$T/pigment.parquet" "$T/order.parquet" --jobs 12
python "$C/radius_net.py" "$T/ext/dev" "$D/dec19/radius.pt" --out "$T/ext/dev-radius" --measures "$T/pigment.parquet" --threads 17
python "$C/radius_net.py" "$T/ext/test" "$D/dec19/radius.pt" --out "$T/ext/test-radius" --measures "$T/pigment.parquet" --threads 17
if [[ "$FIT_MODE" == fit ]]; then
    python $H/echo_net.py $T/ext/lab $U/e1.pt --order $T/order.parquet --init $D/dec19/radius.pt --threads 22 --steps 10800
fi
python $H/echo_net.py $T/ext/dev $U/e1.pt --out $T/ext/dev-echo --measures $T/pigment.parquet --threads 19
python $H/echo_net.py $T/ext/test $U/e1.pt --out $T/ext/test-echo --measures $T/pigment.parquet --threads 19
python $H/sensor_rows.py $T/ext/dev $T/ext/dev-echo $T/erows --alt $T/ext/dev-radius --truth $T/gt --pairs $T/ppairs --jobs 14
python $H/swing.py $T/step $T/erows $T/sw --truth $T/gt --jobs 16
FOLD_COUNT=$(find $T/sw -name "input.npy" | wc -l) bash $H/folds.sh $H/swing_net.py $T/sw sw1 9
python $H/echo_apply.py $T/step $T/ext/dev $T/erows $T/sw $T/sw1 --models $T/ext/dev-echo --variants trust_toward --cache $T/echo --jobs 12
python $H/sensor_rows.py $T/ext/test $T/ext/test-echo $T/etrows --alt $T/ext/test-radius --jobs 10
python $H/swing.py $T/steptest $T/etrows $T/swt --jobs 11
python $H/swing_net.py $T/swt $T/swtest --mode test --threads 16 --models $U/sw1-{0,1,2}.pt
python $H/echo_apply.py $T/steptest $T/ext/test $T/etrows $T/swt $T/swtest --models $T/ext/test-echo --test --variants trust_toward --cache $T/echot --jobs 17
release_arrays sw swt sw1 swtest

# Earlier full-scan decoders give unlabelled evidence at two resolutions.
for m in 19l 15 17; do
    python $C/archive.py "/data/rogii_f/eval/v${m}b12-split/submission.csv.zip" "$T/views/v$m" --jobs 17
    python $C/archive.py "v$m-split-ms" "$T/seen/v$m" --test --jobs 14
done
python $C/archive.py /data/rogii_f/eval/sx-v4-pool14r-r1-r3/submission.csv.zip "$T/views/main" --jobs 23
python $C/archive.py /data/rogii_f/subs/v4p14rcnn-r1x-r3/submission.csv.zip "$T/seen/main" --test --jobs 14
python $H/unfold.py $T/step $T/unfold --truth $T/gt --pairs $T/ppairs --prior $T/views --jobs 16
bash $H/folds.sh $H/unfold_net.py $T/unfold u1 11
python $H/unfold_apply.py $T/step $T/u1 --earlier $T/echo --variants lateral_short --cache $T/open --jobs 18
release_arrays unfold u1
for i in {0..2}; do
    tag="unft$i"
    python $H/unfold.py $T/steptest "$T/$tag" --prior $T/seen --jobs 17 --shard "$i" 3
    python $H/unfold_net.py "$T/$tag" "$T/u1t" --mode test --models "$U/u1-"{0,1,2}.pt --threads 18
    release_arrays "$tag"
done
python $H/unfold_apply.py $T/steptest $T/u1t --earlier $T/echot --variants lateral_short --test --cache $T/opent --jobs 18
release_arrays u1t step steptest echo echot

if [[ "$FIT_MODE" == fit ]]; then
    python $H/hue_net.py $T/ext/lab $T/pigment.parquet $U/hue.pt --init $D/dec18/prism.pt --threads 19 | tee $U/hue.log
fi
python $H/hue_net.py $T/ext/dev $T/pigment.parquet $U/hue.pt --out $T/hue | tee $T/hue-dev.log
python $H/hue_net.py $T/ext/test $T/pigment.parquet $U/hue.pt --out $T/huet | tee $T/hue-test.log
python $H/echo_net.py $T/ext/dev $U/e1.pt --out $T/ext/dev-fade --measures $T/pigment.parquet --threads 12 --faded
python $H/echo_net.py $T/ext/test $U/e1.pt --out $T/ext/test-fade --measures $T/pigment.parquet --threads 12 --faded
python $H/tones.py $T/open $T/ext/dev $T/hue $T/ext/dev-fade --cache $T/shade --variants stable_pickup --jobs 17
python $H/tones.py $T/opent $T/ext/test $T/huet $T/ext/test-fade --test --cache $T/shadet --variants stable_pickup --jobs 17
python $C/release.py $T/shade "$U/shade-eval/submission.csv.zip" --jobs 21
python $C/release.py $T/shadet "$U/shade-test/submission.csv.zip" --test --jobs 21
release_arrays open opent
