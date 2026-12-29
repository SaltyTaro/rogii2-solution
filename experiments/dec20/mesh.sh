#!/usr/bin/env bash
source experiments/dec20/environment.sh
if [[ "${1:-all}" != test ]]; then
    if [[ "$FIT_MODE" == replay ]]; then
        cp --no-clobber "${WEIGHTS:-$D/dec20}/m1-"{0,1,2}.pt "$U/"
    fi
    python $H/mesh.py $T/pass $T/mesh --truth $T/gt --pairs $T/ppairs --jobs 24
    bash $H/folds.sh $H/mesh_net.py "$T/mesh" m1 12
    python $H/mesh_apply.py $T/pass $T/m1 --inputs $T/mesh --cache $T/step --variants adaptive_eligible --jobs 21
    release_arrays mesh m1 seam seamtest both bothtest
fi
for i in {0..6}; do
    tag="mesht$i"
    python $H/mesh.py $T/passtest "$T/$tag" --jobs 22 --shard "$i" 7
    python $H/mesh_net.py "$T/$tag" "$T/m1t" --mode test --models "$U/m1-"{0,1,2}.pt --threads 20
    release_arrays "$tag"
done
python $H/mesh_apply.py $T/passtest $T/m1t --test --cache $T/steptest --variants adaptive_eligible --jobs 19
release_arrays m1t
