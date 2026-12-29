#!/usr/bin/env bash
# CPU, ~40 h with fitting, ~12 h with the saved models. About 150 small networks and tree models that move, add or
# remove single stretches of the curves: stages dec17 -> dec18 -> dec19 -> dec20, each on the output of the one before.
#   bash run/80_refinement.sh fit                 train everything (default)
#   bash run/80_refinement.sh replay MODELS       use the checkpoints under MODELS/dec17 ... MODELS/dec20
# Needs a RAM disk: CACHE_PARENT (default /dev/shm) with 120 GB free.
source ~/rogii/run/env.sh
MODE=${1:-fit}; MODELS=${2:-}; W=$ROGII_DATA/work; mkdir -p $W
export CACHE_PARENT=$(mktemp -d "${CACHE_PARENT:-/dev/shm}/stage80.XXXXXX")   # scratch arrays of this run only
fresh() { rm -rf "${CACHE_PARENT:?}"/*; }                                    # a finished part's arrays are not read again
unset OMP_NUM_THREADS
put() { mkdir -p $E/$1 $S/$1; cp "$2" $(sub $E/$1); cp "$3" $(sub $S/$1); }     # name, batch 12 file, test file
m() { [ $MODE = replay ] && echo $MODELS/$1 || true; }
[ $MODE = replay ] && for d in dec17 dec18 dec19 dec20; do mkdir -p $ROGII_DATA/$d; keep $MODELS/$d/* $ROGII_DATA/$d; done
# dec17: coverage of the ink beside each trace, bundles of close curves read as one set, colour profiles
bash experiments/dec17/run.sh $MODE $W/s17 $(m dec17)
[ $MODE = fit ] && { mkdir -p $ROGII_DATA/dec17; cp $W/s17/models/* $W/s17/family.csv $ROGII_DATA/dec17/; }
put d17-dual $W/s17/dual/validation.zip $W/s17/dual/submission.csv.zip; fresh
bash experiments/dec17/align.sh $W/s17/dual/validation.zip $W/s17/dual/submission.csv.zip $W/s17/family.csv $ROGII_DATA/dec17/dense.pt $W/s17/align
put d17-align $W/s17/align/validation.zip $W/s17/align/submission.csv.zip; fresh
bash experiments/dec17/ink.sh $MODE $W/s17ink $ROGII_DATA/dec17
put d17-ink $W/s17ink/validation.zip $W/s17ink/submission.csv.zip; fresh
# dec18: contour, ribbon, pens, spectrum, crest
bash experiments/dec18/run.sh $MODE $W/s18 $(m dec18)
if [ $MODE = fit ]; then
  mkdir -p $ROGII_DATA/dec18; cp $W/s18/models/* $ROGII_DATA/dec18/
  # one more image model: not used by dec18 itself, the starting point of dec19's sector network
  PYTHONPATH=experiments/dec18:experiments/dec17:$PYTHONPATH python experiments/dec18/graphite.py $(cat $W/s18/sector/scratch.txt)/pen \
    $ROGII_DATA/dec18/graphite.pt --initial $ROGII_DATA/dec18/pens1.pt
fi
put d18-crest $W/s18/crest/validation.zip $W/s18/crest/submission.csv.zip; fresh
# dec19: curvature, sector order, stroke normals, bends, ends, short fragments, continuations
bash experiments/dec19/run.sh $MODE $W/s19 $(m dec19)
[ $MODE = fit ] && { mkdir -p $ROGII_DATA/dec19; cp $W/s19/models/* $ROGII_DATA/dec19/; }
put d19-summit $W/s19/d19-summit/validation.zip $W/s19/d19-summit/submission.csv.zip; fresh
# dec20: scale changes, turns, curve counts per panel
bash experiments/dec20/run.sh $MODE $W/s20 $(m dec20)
put d20-track $W/s20/track-eval/submission.csv.zip $W/s20/track-test/submission.csv.zip
put d20-guard $W/s20/guard-eval/submission.csv.zip $W/s20/guard-test/submission.csv.zip
rm -rf "$CACHE_PARENT"
