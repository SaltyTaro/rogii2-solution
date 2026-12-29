#!/usr/bin/env bash
# Test one more correction on Ridge. All source tables are rebuilt locally.
source experiments/dec20/environment.sh
measure_panels() {
    local name=$1 curves=$2 priors=$3 cards=$4 jobs=$5
    local mode=replay
    local -a switches=()
    if [[ "$name" == gc ]]; then
        mode=test
        switches=(--test)
    fi
    python "$H/agreement.py" "$curves" "$priors" "$T/${name}conf" --jobs "$jobs" --donors 8 "${switches[@]}"
    python "$H/agreement_net.py" "$mode" "$T/${name}conf" "$U/a1.pkl" "$T/${name}a.parquet" --threads 14
    python "$H/neighborhoods.py" "$T/${name}a.parquet" "$T/${name}near.parquet" --jobs "$jobs" "${switches[@]}"
    python "$H/panel_match.py" "$curves" "$priors" "$T/${name}near.parquet" "$cards" "$T/${name}pm.parquet" --jobs "$jobs"
    if [[ "$mode" != test && "$FIT_MODE" == fit ]]; then
        python "$H/balance.py" "$curves" "$priors" "$T/${name}conf" "$T/gt" "$T/${name}balance.parquet" --jobs "$jobs" --donors 8
    fi
}
measure_panels ga "$T/recur" "$T/views" "$T/panelv" 20
if [[ "$FIT_MODE" == fit ]]; then
    measure_panels gb "$T/full" "$T/views" "$T/panelv" 20
    python "$H/shortfall.py" "$T" "$U/short1.pkl" "$U/short.parquet" ga gb --fit --threads 10
else
    cp --no-clobber "${WEIGHTS:-$D/dec20}/short1.pkl" "$U/"
    python "$H/shortfall.py" "$T" "$U/short1.pkl" "$U/short.parquet" ga --threads 10
fi
python "$H/surplus.py" "$T/recur" "$U/short.parquet" ga "$T/gapm.parquet" --cache "$T/guard" --jobs 17 --variants guard
measure_panels gc "$T/recurt" "$T/seen" "$T/panelt" 22
python "$H/shortfall.py" "$T" "$U/short1.pkl" "$U/short_t.parquet" gc --test --threads 13
python "$H/surplus.py" "$T/recurt" "$U/short_t.parquet" gc "$T/gcpm.parquet" --cache "$T/guardt" --jobs 17 --variants guard
python "$H/changed.py" "$T" "$U/guard-changes.csv" recur guard
python "$C/release.py" "$T/guard" "$U/guard-eval/submission.csv.zip" --jobs 21
python "$C/release.py" "$T/guardt" "$U/guard-test/submission.csv.zip" --test --jobs 21
