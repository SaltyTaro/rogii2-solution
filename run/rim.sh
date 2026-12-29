#!/usr/bin/env bash
# CPU, ~20 min with training, ~2 min without. Called by experiments/dec20/run.sh before its first stage. A small network
# that tells a line drawn across a track (a curve that leaves its scale and comes back on the other side) from a curve
# that simply runs on past the border, for the candidate lines of run/70.
#   -> dec19/rim.pt, dec19/rim-val.parquet (batch 12), dec19/rim-test.parquet (test)
set -euo pipefail
D=${ROGII_DATA:-/data/rogii} C=experiments/dec19; O=$D/dec19
T=$(mktemp -d "${CACHE_PARENT:-/dev/shm}/rim.XXXXXXXX"); mkdir -p "$O"
export PYTHONPATH="$PWD/$C:$PWD/experiments/dec18:$PWD/experiments/dec17:$PWD/experiments:$D:$PWD"
export PYTHONUNBUFFERED=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "${FIT_MODE:-fit}" = fit ] || [ ! -s "$O/rim.pt" ]; then
  python $C/rim.py train "$T/train" --jobs 13
  python $C/rim_net.py "$T/train" "$O/rim.pt" --threads 17
fi
python $C/rim.py val "$T/val" --jobs 12
python $C/rim_net.py "$T/val" "$O/rim.pt" --pred "$O/rim-val.parquet" --threads 17
python $C/rim.py test "$T/test" --jobs 20
python $C/rim_net.py "$T/test" "$O/rim.pt" --pred "$O/rim-test.parquet" --threads 14
rm -rf "$T"
