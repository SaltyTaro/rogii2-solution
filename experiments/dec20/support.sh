#!/usr/bin/env bash
# Optional, after guard.sh. Record the chosen edits independently of their ZIPs.
source experiments/dec20/environment.sh
python "$H/supported.py" "$T/recur" "$U/actions_a.parquet" \
    --create "$U/short.parquet" ga "$T/gapm.parquet" \
    --variants plain --cache "$T/support" --jobs 10
python "$H/supported.py" "$T/recurt" "$U/actions_t.parquet" \
    --create "$U/short_t.parquet" gc "$T/gcpm.parquet" \
    --variants plain --cache "$T/supportt" --jobs 10
python "$C/release.py" "$T/support" "$U/support-eval/submission.csv.zip" --jobs 11
python "$C/release.py" "$T/supportt" "$U/support-test/submission.csv.zip" --test --jobs 11
