#!/usr/bin/env bash
# Rebuild all six December 20 archives in a new private directory.
# This entry point performs local inference and optional training only.
set -euo pipefail
umask 077
usage() {
    printf '%s\n' 'From the repository root, run one of' \
        '  bash experiments/dec20/run.sh replay NEW_DIRECTORY [MODEL_DIRECTORY]' \
        '  bash experiments/dec20/run.sh fit NEW_DIRECTORY' >&2
    exit 2
}
[[ $# -ge 2 && $# -le 3 ]] || usage
export FIT_MODE=$1
export ROGII_DATA=${ROGII_DATA:-/data/rogii}
export WEIGHTS=${3:-$ROGII_DATA/dec20}
[[ -f experiments/dec20/environment.sh ]] || usage
case "$FIT_MODE" in
    replay)
        for f in {s1,f1,m1,sw1,u1,rv1,rl}-{0,1,2}.pt {sides1,e1,hue,panel1,up1}.pt {x1,a1,short1}.pkl; do
            if [[ ! -s "$WEIGHTS/$f" ]]; then
                printf 'Missing model %s\n' "$WEIGHTS/$f" >&2
                exit 1
            fi
        done
        ;;
    fit) [[ $# -eq 2 ]] || usage ;;
    *) usage ;;
esac
U=$(realpath -m -- "$2")
cache=$(realpath -e -- "${CACHE_PARENT:-/dev/shm}")
# The stage scripts use unquoted glob expansions for some sets of inputs.
for d in "$cache" "$U" "$ROGII_DATA"; do
    if [[ "$d" == *[[:space:]\*\?\[]* ]]; then
        printf 'Use paths without whitespace or glob metacharacters. Received %s\n' "$d" >&2
        exit 1
    fi
done
mkdir -- "$U"
T=$(mktemp -d -- "$cache/dec20.XXXXXXXX")
export U T
printf '%s\n' "$T" > "$U/scratch.txt"
source experiments/dec20/environment.sh
printf 'Results in %s, scratch in %s\n' "$U" "$T"
stage() {
    printf 'Beginning %s at %s UTC\n' "$1" "$(date -u '+%F %T')"
    bash "$H/$1.sh" 2>&1 | tee "$U/$1.run.log"
}
bash run/rim.sh
stage pass
stage shade
release_arrays pass passtest erows etrows
T="$T/ext" python "$H/release_arrays.py" lab dev test
stage track
release_arrays base test shade shadet polish polisht
stage panel
release_arrays track trackt
stage line
stage ridge
release_arrays solo solot line linet limit limitt
stage guard
if [[ "${WITH_SUPPORT:-0}" == 1 ]]; then
    stage support
fi
(
    cd "$U"
    sha256sum {pass,shade,track,panel,ridge,guard}-{eval,test}/submission.csv.zip > SHA256SUMS
    if [[ "${WITH_SUPPORT:-0}" == 1 ]]; then
        sha256sum support-{eval,test}/submission.csv.zip >> SHA256SUMS
    fi
)
printf 'Validation and test files are ready in %s\n' "$U"
