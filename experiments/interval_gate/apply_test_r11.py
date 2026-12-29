"""Round 11 deployment on the VM: the analytic-experts gate fitted on ALL labelled b12 intervals of a stack and
applied to that stack's TEST table (pack.py --test). Lives in ~/r11/work11 next to the code.
  cd ~/r11 && python -B work11/apply_test_r11.py TEST_ROOT [SEED]
      TEST_ROOT/t14m, TEST_ROOT/t14n: label-free tables with row arrays. Builds every feature group for both (the
      cross-stack group needs the sibling), then writes ~/r11/take_experts_test_t14m_<SEED>.parquet (iv, take, margin).
"""
from input_check import *      # ensure_group, make_neighbors, build_cross, make_branches, make_style
from experts import *

import time


def main():
    root = Path(sys.argv[1])
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 73
    inputs = {s: root / s for s in ("t14m", "t14n")}
    cache = {s: CACHE / ("test_" + s) for s in inputs}
    for s in inputs:
        t0 = time.perf_counter()
        for g in ["base", "context", "shape"]:
            ensure_group(inputs[s], cache[s], g)
        make_neighbors(inputs[s], cache[s])
        make_branches(inputs[s], cache[s])
        make_style(inputs[s], cache[s])
        print(f"features of test {s}: {time.perf_counter() - t0:.0f} s", flush=True)
    t0 = time.perf_counter()
    build_cross(inputs["t14m"], cache["t14m"], inputs["t14n"], cache["t14n"])
    print(f"cross-stack features: {time.perf_counter() - t0:.0f} s", flush=True)
    stack = "t14m"
    m = expert_predictions(DATA / stack, CACHE / stack, seed, inputs[stack], cache[stack])
    assert np.isfinite(m).all()
    out = ROOT / f"take_experts_test_{stack}_{seed}.parquet"
    pq.write_table(pa.table(dict(iv=np.arange(len(m), dtype=np.int64), take=m > 0, margin=m)), out)
    print(f"{stack}: {len(m)} test intervals, taken {float((m > 0).mean()):.3f} -> {out}", flush=True)


if __name__ == "__main__":
    main()
