#!/usr/bin/env bash
# Source from the project root. T and U must be private workspaces.
set -euo pipefail
export D=${ROGII_DATA:-/data/rogii}
export T=${T:?set T to a fresh directory for intermediate arrays}
export U=${U:?set U to a fresh directory for models and result tables}
export C=experiments/dec19 E=experiments/dec18 F=experiments/dec17 H=experiments/dec20
export PYTHONPATH="$PWD/$H:$PWD/$C:$PWD/$E:$PWD/$F:$PWD/experiments:$D:$PWD"
export PYTHONUNBUFFERED=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export FIT_MODE=${FIT_MODE:-fit}
case "$FIT_MODE" in fit|replay) ;; *) exit 2 ;; esac
mkdir -p "$U" "$T"
# Only remove generated arrays in this run's explicitly named stage.
release_arrays() {
    python "$H/release_arrays.py" "$@"
}
