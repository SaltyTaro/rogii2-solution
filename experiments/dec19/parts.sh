#!/usr/bin/env bash
# Sourced by run.sh. All three networks use the same input curves, so a
# depth shift cannot change the choice of network for that curve segment.
set -euo pipefail
train_parts=(--validation)
if [[ $mode == fit ]]; then
    python "$C/release.py" "$T/joined" "$T/joined.zip" --jobs 14
    python "$E/pairs.py" "$T/joined.zip" "$T/joined-pairs" --jobs 32
    train_parts=(--truth "$T/gt" --pairs "$T/joined-pairs")
fi

python "$C/lateral.py" "$T/joined" "$T/lateral" "${train_parts[@]}" --jobs 11
run_folds "$C/axis_net.py" "$T/lateral" lt1 6 8 reserve --seed 190381 --partition 194601 --epochs 14 --width 80
python "$C/lateral_apply.py" "$T/joined" "$T/lateral" "$T/lt1" --variants select --cache "$T/lat" --jobs 13
release_arrays lateral lt1

python "$C/shallow.py" "$T/joined" "$T/shallow" "${train_parts[@]}" --jobs 14
run_folds "$C/tent_net.py" "$T/shallow" sha1 6 12 reserve --seed 192755 --partition 198361 --width 72 --epochs 10
python "$C/shallow_apply.py" "$T/joined" "$T/shallow" "$T/sha1" --anchor "$T/lat" --variants paired --cache "$T/flats2" --jobs 18
release_arrays shallow sha1 lat

python "$C/archive.py" rt1-x-emb "$T/raw1" --jobs 12
python "$C/archive.py" rt2x-x-emb "$T/raw2" --jobs 12
python "$C/archive.py" rtb-x-emb "$T/rawb" --jobs 12
python "$C/archive.py" rtb4-x-emb "$T/raw4" --jobs 12
python "$C/archive.py" "$prior_root/eval/sx-v4-pool14r-r1-r3/submission.csv.zip" "$T/aux2" --jobs 17
python "$C/donors.py" "$T/joined" "$T/donor" --prior "$T" "${train_parts[@]}" --jobs 33
run_folds "$C/donors_net.py" "$T/donor" dn1 14 7 reserve
python "$C/tent_apply.py" "$T/joined" "$T/donor" "$T/dn1" --variants light --cache "$T/dntrace" --jobs 11
release_arrays donor dn1
python "$C/combine_depth.py" "$T/joined" "$T/flats2" "$T/dntrace" "$T/mixed2" --jobs 14
release_arrays flats2 dntrace

train_mixed=(--validation)
if [[ $mode == fit ]]; then
    python "$C/release.py" "$T/mixed2" "$T/mix.zip" --jobs 16
    python "$E/pairs.py" "$T/mix.zip" "$T/mix-pairs" --jobs 22
    train_mixed=(--truth "$T/gt" --pairs "$T/mix-pairs")
fi
python "$C/short_donors.py" "$T/mixed2" "$T/sdn" --prior "$T" "${train_mixed[@]}" --jobs 29
run_folds "$C/donors_net.py" "$T/sdn" sd1 12 13 reserve --seed 195514 --partition 198752 --epochs 10 --width 72
python "$C/shallow_apply.py" "$T/mixed2" "$T/sdn" "$T/sd1" --cache "$T/resid" --variants select --jobs 19
release_arrays raw1 raw2 rawb raw4 aux2 sdn sd1

bash "$C/parts_test.sh" "$T/joinedtest" "$T/lattest" "$U" lt1 "$T" 15
bash "$C/parts_test.sh" "$T/joinedtest" "$T/flatstest" "$U" sha1 "$T" 15
release_arrays lattest

# The first two test reruns have 995 wells. Restore the five missing inputs
# using the corresponding complete gated versions of those earlier passes.
python "$C/archive.py" rt1gt-e "$T/raw1test" --test --supplement rt1t-e-e --jobs 6
python "$C/archive.py" rt2xgt-e "$T/raw2test" --test --supplement rt2xt-e-e --jobs 6
python "$C/archive.py" rtbt-e "$T/rawbtest" --test --jobs 6
python "$C/archive.py" rtb4t-e "$T/raw4test" --test --jobs 6
python "$C/archive.py" "$prior_root/subs/v4p14rcnn-r1x-r3/submission.csv.zip" "$T/aux2test" --test --jobs 12
bash "$C/parts_test.sh" "$T/joinedtest" "$T/dntracetest" "$U" dn1 "$T" 14
python "$C/combine_depth.py" "$T/joinedtest" "$T/flatstest" "$T/dntracetest" "$T/mixedtest" --jobs 14
release_arrays flatstest dntracetest
bash "$C/parts_test.sh" "$T/mixedtest" "$T/residtest" "$U" sd1 "$T" 15
release_arrays raw1test raw2test rawbtest raw4test aux2test

# Widen the search to free ends whose arms extend mostly sideways.
train_resid=(--validation)
if [[ $mode == fit ]]; then
    python "$C/release.py" "$T/resid" "$T/resid.zip" --jobs 9
    python "$E/pairs.py" "$T/resid.zip" "$T/resid-pairs" --jobs 12
    train_resid=(--truth "$T/gt" --pairs "$T/resid-pairs")
fi
python "$C/hinge.py" "$T/resid" "$T/lends" --lateral "${train_resid[@]}" --jobs 13
run_folds "$C/hinge_net.py" "$T/lends" le1 5 9 reserve --terminals --seed 198575 --partition 192641 --epochs 8
python "$C/end_apply.py" "$T/resid" "$T/lends" "$T/le1" --lateral --cache "$T/lateralends" --jobs 10 --variants snap
release_arrays lends le1
python "$C/hinge.py" "$T/residtest" "$T/lendtest" --lateral --jobs 10
python "$C/hinge_net.py" "$T/lendtest" "$T/le1test" --mode test --threads 9 --terminals --models "$U/le1-"{0,1,2}.pt
python "$C/end_apply.py" "$T/residtest" "$T/lendtest" "$T/le1test" --test --lateral --cache "$T/lateralendstest" --jobs 15 --variants snap
release_arrays lendtest le1test
