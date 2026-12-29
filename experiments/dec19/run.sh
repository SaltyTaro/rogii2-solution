#!/usr/bin/env bash
# Rebuild the December 19 traces from the two December 18 Crest archives.
# The scripts only train and infer, with no account or competition actions.
set -euo pipefail
mode=${1:?fit or replay}
out=$(realpath -m "${2:?fresh results directory}")
case "$mode" in
    fit) U="$out/models" ;;
    replay) U=$(realpath "${3:?directory containing saved checkpoints}") ;;
    *) exit 2 ;;
esac
cd "$(dirname "$0")/../.."
export D=${ROGII_DATA:-/data/rogii}
export ROGII_DATA="$D"
export C=experiments/dec19 E=experiments/dec18 F=experiments/dec17
export PYTHONUNBUFFERED=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/$C:$PWD/$E:$PWD/$F:$PWD/experiments:$D:$PWD"
mkdir "$out"
if [[ $mode == fit ]]; then mkdir "$U"; fi
T=$(mktemp -d "${CACHE_PARENT:-/dev/shm}/traces19.XXXXXXXX")
export T U
echo "$T" > "$out/scratch.txt"
echo "Scratch folder $T"

# Release only generated arrays in named children of this run's private folder.
release_arrays() {
    python - "$T" "$@" <<'PY'
from pathlib import Path
import sys
root=Path(sys.argv[1]).resolve(strict=True)
if not root.name.startswith('traces19.'):
    raise ValueError(root)
for name in sys.argv[2:]:
    path=root/name
    if path.resolve()!=path or not path.is_relative_to(root) or path==root:
        raise ValueError(path)
    for f in path.rglob('*'):
        if f.is_file() and f.suffix in {'.npy','.npz'}:
            if f.resolve()!=f:
                raise ValueError(f)
            f.unlink()
PY
}

run_folds() {
    local file=$1 src=$2 tag=$3 n=$4 nr=$5 how=$6
    shift 6
    local -a pids=()
    for i in 0 1 2; do
        python "$file" "$src" "$T/$tag" --mode "$mode" --fold "$i" --threads "$n" --models "$U/$tag-$i.pt" "$@" &
        pids+=($!)
    done
    for i in "${pids[@]}"; do wait "$i"; done
    python "$file" "$src" "$T/$tag" --mode "$how" --threads "$nr" --models "$U/$tag-"{0,1,2}.pt "$@"
    test "$(find "$T/$tag" -name '*.npy' | wc -l)" = "${FOLD_COUNT:-415}"
}

python "$C/archive.py" d18-crest "$T/base" --truth "$T/gt" --jobs 24
python "$C/archive.py" d18-crest "$T/test" --test --jobs 24
train_arc=()
train_arms=()
if [[ $mode == fit ]]; then
    python "$E/pairs.py" d18-crest "$T/start" --jobs 32
    train_arc=(--pairs "$T/start")
    train_arms=(--audit "$T/start" --truth "$T/gt")
fi
python "$C/arc.py" "$T/base" "$T/arc" "${train_arc[@]}" --jobs 22
run_folds "$E/contour_net.py" "$T/arc" v1 12 14 reserved --history --epochs 8 --gamma .55 --partition 19012 --seed 19019
python "$C/arms.py" "$T/base" "$T/arms" "${train_arms[@]}" --jobs 22
run_folds "$C/arms_net.py" "$T/arms" u1 11 14 reserve
python "$C/curvature.py" "$T/base" "$T/arms" "$T/u1" "$T/arc" "$T/v1" --cache "$T/curve" --variants partial+extra --jobs 12
release_arrays arc arms u1 v1

bash "$C/curve_inputs.sh" "$T/test" "$T/uvtest" "$U" 15
python "$C/curvature.py" "$T/test" "$T/uvtest/arms" "$T/uvtest/u1" "$T/uvtest/arc" "$T/uvtest/v1" --cache "$T/curvetest" --variants partial+extra --jobs 15
release_arrays uvtest

# Retain the panel features for the continuity model.
source "$C/scale.sh"

python "$C/swath.py" "$T/base" "$T/sec/dev" --jobs 9
python "$C/swath.py" "$T/test" "$T/sec/test" --jobs 12 --test
if [[ $mode == fit ]]; then
    mkdir "$T/sec/group"
    cp "$D/dec18/sector-training.csv" "$T/sec/group/train.csv"
    python "$E/pens.py" "$T/sec" "$T/sec/lab" --jobs 11
    python "$C/pigment.py" "$T/sec/"{lab,dev,test} --out "$T/pigment.parquet" --jobs 16
    python "$C/azimuth.py" "$T/sec/lab" "$T/pigment.parquet" "$T/order.parquet" --jobs 12
    python "$C/orbit_net.py" "$T/sec/lab" "$U/orbit1.pt" --order "$T/order.parquet" --init "$D/dec18/graphite.pt" --threads 19 --steps 16000
else
    python "$C/pigment.py" "$T/sec/"{dev,test} --out "$T/pigment.parquet" --jobs 16
fi
python "$C/orbit_net.py" "$T/sec/dev" "$U/orbit1.pt" --out "$T/sec/dev-orbit1" --measures "$T/pigment.parquet" --threads 17
python "$C/orbit_net.py" "$T/sec/test" "$U/orbit1.pt" --out "$T/sec/test-orbit1" --measures "$T/pigment.parquet" --threads 16
python "$C/sector_motion.py" "$T/curve" "$T/sec/dev" --models "$T/sec/dev-orbit1" --variants all_pickup --cache "$T/orbit" --output "$out/d19-orbit/validation.zip" --jobs 21
python "$C/sector_motion.py" "$T/curvetest" "$T/sec/test" --models "$T/sec/test-orbit1" --test --variants all_pickup --cache "$T/orbittest" --output "$out/d19-orbit/submission.csv.zip" --jobs 24
release_arrays curve curvetest

train_normal=(--validation)
if [[ $mode == fit ]]; then
    python "$E/pairs.py" "$out/d19-orbit/validation.zip" "$T/ob-pairs" --jobs 33
    train_normal=(--truth "$T/gt" --pairs "$T/ob-pairs")
fi
python "$C/normal.py" "$T/orbit" "$T/normal" "${train_normal[@]}" --jobs 33
run_folds "$C/normal_net.py" "$T/normal" n1 14 16 reserve
python "$C/normal_apply.py" "$T/orbit" "$T/normal" "$T/n1" --variants more --cache "$T/norm" --jobs 22
release_arrays normal n1
bash "$C/normal_test.sh" "$T/orbittest" "$T/normtest" "$U" 17
python "$C/normal_apply.py" "$T/orbittest" "$T/normtest/normal" "$T/normtest/n1" --variants more --cache "$T/normtestpred" --jobs 26
release_arrays normtest

python "$C/hinge.py" "$T/norm" "$T/hinge" "${train_normal[@]}" --jobs 14
run_folds "$C/hinge_net.py" "$T/hinge" h1 7 15 reserve --epochs 7
python "$C/hinge_apply.py" "$T/norm" "$T/hinge" "$T/h1" --variants safe --cache "$T/bends" --jobs 18
release_arrays hinge h1
bash "$C/hinge_test.sh" "$T/normtestpred" "$T/h1test" "$U" 16
python "$C/hinge_apply.py" "$T/normtestpred" "$T/h1test/table" "$T/h1test/h1" --variants safe --cache "$T/bendstest" --jobs 19
release_arrays h1test

python "$C/hinge.py" "$T/bends" "$T/ends" "${train_normal[@]}" --terminals --jobs 14
run_folds "$C/hinge_net.py" "$T/ends" e1 8 13 reserve --terminals --epochs 7 --partition 19243 --seed 19638
python "$C/end_apply.py" "$T/bends" "$T/ends" "$T/e1" --cache "$T/points" --variants snap --jobs 21
release_arrays ends e1
python "$C/hinge.py" "$T/bendstest" "$T/endtest" --terminals --jobs 18
python "$C/hinge_net.py" "$T/endtest" "$T/e1test" --mode test --threads 13 --terminals --models "$U/e1-"{0,1,2}.pt
python "$C/end_apply.py" "$T/bendstest" "$T/endtest" "$T/e1test" --test --cache "$T/pointstest" --jobs 20 --variants snap
release_arrays endtest e1test

if [[ $mode == fit ]]; then
    python "$C/radius_net.py" "$T/sec/lab" "$U/radius.pt" --init "$U/orbit1.pt" --order "$T/order.parquet" --threads 22 --steps 12000
    release_arrays sec/lab
fi
python "$C/radius_net.py" "$T/sec/dev" "$U/radius.pt" --out "$T/sec/dev-radius" --measures "$T/pigment.parquet" --threads 17
python "$C/radius_net.py" "$T/sec/test" "$U/radius.pt" --out "$T/sec/test-radius" --measures "$T/pigment.parquet" --threads 17
python "$C/project_pen.py" "$T/points" "$T/sec/dev" --models "$T/sec/dev-radius" --centers --variants strong --cache "$T/vector" --output "$out/d19-vector/validation.zip" --jobs 24
python "$C/project_pen.py" "$T/pointstest" "$T/sec/test" --models "$T/sec/test-radius" --centers --variants strong --test --cache "$T/vectortest" --output "$out/d19-vector/submission.csv.zip" --jobs 25
release_arrays norm normtestpred bends bendstest points pointstest

train_tent=(--validation)
if [[ $mode == fit ]]; then
    python "$E/pairs.py" "$out/d19-vector/validation.zip" "$T/vector-pairs" --jobs 33
    train_tent=(--truth "$T/gt" --pairs "$T/vector-pairs")
fi
python "$C/tent.py" "$T/vector" "$T/tent" "${train_tent[@]}" --jobs 36
run_folds "$C/tent_net.py" "$T/tent" m1 14 18 reserve
python "$C/tent_apply.py" "$T/vector" "$T/tent" "$T/m1" --variants stable --cache "$T/move" --jobs 26
release_arrays tent m1
bash "$C/tent_test.sh" "$T/vectortest" "$T/tenttest" "$U" 20
python "$C/tent_apply.py" "$T/vectortest" "$T/tenttest/tent" "$T/tenttest/m1" --variants stable --cache "$T/movetest" --jobs 25
release_arrays tenttest

python "$C/axis.py" "$T/move" "$T/axis" "${train_tent[@]}" --prior "$T/orbit" --jobs 33
run_folds "$C/axis_net.py" "$T/axis" a2 15 16 reserve
python "$C/axis_apply.py" "$T/move" "$T/axis" "$T/a2" --variants peak --cache "$T/pivot" --jobs 26
release_arrays axis a2
bash "$C/tent_test.sh" "$T/movetest" "$T/axistest" "$U" 20 "$T/orbittest"
python "$C/axis_apply.py" "$T/movetest" "$T/axistest/axis" "$T/axistest/a2" --variants peak --cache "$T/pivottest" --jobs 25
release_arrays axistest
python "$C/release.py" "$T/pivot" "$out/d19-pivot/validation.zip" --jobs 18
python "$C/release.py" "$T/pivottest" "$out/d19-pivot/submission.csv.zip" --test --jobs 23
release_arrays move movetest

# Condition each sector trace on the assigned pen, including the spread
# across the four orientations of the distance model.
train_paint=()
if [[ $mode == fit ]]; then
    python "$E/pairs.py" "$out/d19-pivot/validation.zip" "$T/pivot-pairs" --jobs 33
    train_paint=(--truth "$T/gt" --pairs "$T/pivot-pairs")
fi
python "$C/brush.py" "$T/sec/dev" "$T/sec/brush" "$U/radius.pt" "$T/pigment.parquet" --threads 18
python "$C/paint.py" "$T/pivot" "$T/sec/dev" "$T/sec/dev-radius" "$T/sec/brush" "$T/paint" "${train_paint[@]}" --jobs 16
FOLD_COUNT=$(find "$T/paint" -name input.npy | wc -l) run_folds "$C/axis_net.py" "$T/paint" p2 12 15 reserve --seed 19310 --partition 19565 --epochs 12
python "$C/paint_apply.py" "$T/pivot" "$T/paint" "$T/p2" --cache "$T/painted" --variants safe --jobs 22
release_arrays paint p2 sec/brush
python "$C/brush.py" "$T/sec/test" "$T/sec/brushtest" "$U/radius.pt" "$T/pigment.parquet" --threads 19
python "$C/paint.py" "$T/pivottest" "$T/sec/test" "$T/sec/test-radius" "$T/sec/brushtest" "$T/painttest" --test --jobs 14
python "$C/axis_net.py" "$T/painttest" "$T/p2test" --mode test --threads 17 --models "$U/p2-"{0,1,2}.pt
python "$C/paint_apply.py" "$T/pivottest" "$T/painttest" "$T/p2test" --cache "$T/paintedtest" --variants safe --jobs 21
release_arrays painttest p2test sec/brushtest

train_fine=(--validation)
if [[ $mode == fit ]]; then
    python "$C/release.py" "$T/painted" "$T/painted.zip" --jobs 19
    python "$E/pairs.py" "$T/painted.zip" "$T/painted-pairs" --jobs 29
    train_fine=(--truth "$T/gt" --pairs "$T/painted-pairs")
fi
python "$C/fine.py" "$T/painted" "$T/fine" "${train_fine[@]}" --jobs 34
run_folds "$C/tent_net.py" "$T/fine" m4 14 17 reserve --seed 199375 --partition 197721 --epochs 8 --width 64
python "$C/fine_apply.py" "$T/painted" "$T/fine" "$T/m4" --variants mild --cache "$T/finer" --jobs 21
release_arrays fine m4
bash "$C/fine_test.sh" "$T/paintedtest" "$T/finertest" "$U" 18

source "$C/continuity.sh"

python "$C/crosscheck.py" "$T/finer" "$T/ct"{1,2,3}.parquet --variants veto --cache "$T/joined" --jobs 21
python "$C/crosscheck.py" "$T/finertest" "$T/ct"{1,2,3}-test.parquet --variants veto --cache "$T/joinedtest" --jobs 22
release_arrays base test orbit orbittest vector vectortest pivot pivottest painted paintedtest finer finertest

source "$C/parts.sh"
release_arrays joined joinedtest mixed2 mixedtest
source "$C/limits.sh"
release_arrays resid residtest lateralends lateralendstest range rangetest extend extendtest

# The lateral model and the endpoint model must both see the parent
# before either adjustment. They use the same development matches.
train_aligned=(--validation)
if [[ $mode == fit ]]; then
    python "$C/release.py" "$T/aligned" "$T/aligned.zip" --jobs 18
    python "$E/pairs.py" "$T/aligned.zip" "$T/aligned-pairs" --jobs 22
    train_aligned=(--truth "$T/gt" --pairs "$T/aligned-pairs")
fi
python "$C/contact.py" "$T/aligned" "$T/contact" "${train_aligned[@]}" --jobs 24
run_folds "$C/donors_net.py" "$T/contact" co1 12 14 reserve --seed 194655 --partition 197652 --epochs 11 --width 72
python "$C/contact_apply.py" "$T/aligned" "$T/contact" "$T/co1" --variants calm --cache "$T/nearby" --jobs 18
release_arrays contact co1
bash "$C/parts_test.sh" "$T/alignedtest" "$T/nearbytest" "$U" co1 "$T" 16

python "$C/depth_ends.py" "$T/aligned" "$T/depthends" "${train_aligned[@]}" --jobs 17
run_folds "$C/hinge_net.py" "$T/depthends" de1 7 12 reserve --terminals --seed 198492 --partition 195734 --epochs 9
python "$C/depth_apply.py" "$T/aligned" "$T/depthends" "$T/de1" --variants select --cache "$T/terminal" --jobs 17
release_arrays depthends de1
python "$C/depth_ends.py" "$T/alignedtest" "$T/detest" --jobs 20
python "$C/hinge_net.py" "$T/detest" "$T/de1test" --terminals --mode test --models "$U/de1-"{0,1,2}.pt --threads 15
python "$C/depth_apply.py" "$T/alignedtest" "$T/detest" "$T/de1test" --test --variants select --cache "$T/terminaltest" --jobs 17
release_arrays detest de1test
python "$C/combine_axes.py" "$T/aligned" "$T/nearby" "$T/terminal" "$T/axes" --jobs 15
python "$C/combine_axes.py" "$T/alignedtest" "$T/nearbytest" "$T/terminaltest" "$T/axestest" --jobs 14
release_arrays aligned alignedtest nearby nearbytest terminal terminaltest

source "$C/continuations.sh"
python "$C/release.py" "$T/tips24" "$out/d19-summit/validation.zip" --jobs 18
python "$C/release.py" "$T/tips24test" "$out/d19-summit/submission.csv.zip" --test --jobs 23
date -u
