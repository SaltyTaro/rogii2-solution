import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "1"
THREADS = max(1,min(6,int(os.environ.get("R11_THREADS","6"))))
os.environ["OMP_NUM_THREADS"] = str(THREADS)
os.environ["OMP_THREAD_LIMIT"] = str(THREADS)

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "round11" / "data"
CACHE = HERE / "scratch"
TABLES = HERE / "tables"


def columns(data, names):
    table = pq.read_table(Path(data) / "intervals.parquet", columns=list(dict.fromkeys(names)), use_threads=False,
                          pre_buffer=False)
    return table.to_pandas(use_threads=False, split_blocks=True, self_destruct=True)


def encode(t, names):
    return t.groupby(names, sort=False, observed=True).ngroup().to_numpy(dtype=np.int32)


def first_in(codes):
    first = np.full(int(codes.max()) + 1, len(codes), np.int32)
    np.minimum.at(first, codes, np.arange(len(codes), dtype=np.int32))
    return first


def score_data(data, extra=()):
    sys.path.insert(0, str(ROOT / "round11"))
    import score
    constants = "h0 n0 g0 ng f_cnt n_win denom paired".split()
    t = columns(data, ["id", "curve", "ya", "p_ctl", "dh", "dn", "dg", "gain", *constants, *extra])
    wells_path = Path(data) / "wells.csv"
    if not wells_path.exists():
        wells_path = Path(data).parent / "wells.csv"
    w = pd.read_csv(wells_path, dtype={"id": str, "mode": str})
    pc = encode(t, ["id", "curve", "ya"])
    first = first_in(pc)
    wi = pd.Index(w.id).get_indexer(t.id.iloc[first])
    assert (wi >= 0).all()
    T = dict(t=t, pc=pc, first=first, n_pc=len(first), wi=wi, wells=w)
    T.update({c: t[c].to_numpy()[first].astype(float) for c in constants})
    return score, T


def take_score(data, take, name, log=True):
    import json
    score, T = score_data(data)
    control = T["t"].p_ctl.to_numpy() > score.CUT
    r = score.evaluate(T, take, control)
    line = score.line(name, r)
    if log:
        ledger=TABLES/"screens.jsonl"
        if ledger.exists():
            previous=next((row for row in map(json.loads,ledger.read_text().splitlines()) if row["screen"]==name),None)
            if previous is not None:
                old=pd.read_csv(TABLES/f"{name}_wells.csv").change.to_numpy()
                np.testing.assert_allclose(old,r["wells"],rtol=0,atol=1e-13)
                assert score.line(name,previous)==line
                print(line,flush=True)
                return r
        with (HERE / "progress.md").open("a", encoding="utf-8") as out:
            out.write(f"- `{line}`\n")
        TABLES.mkdir(exist_ok=True)
        pd.DataFrame({"id": T["wells"].id, "change": r["wells"]}).to_csv(TABLES / f"{name}_wells.csv", index=False)
        with (TABLES / "screens.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(dict(screen=name, **{k:v for k,v in r.items() if k != "wells"})) + "\n")
    print(line, flush=True)
    return r


def memory_line(label):
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("peak_ws", "ws", "qp", "q", "qnp", "qn", "pf", "pf_peak")]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(-1), ctypes.byref(c), c.cb)
        if not ok:
            raise ctypes.WinError()
        return f"{label}: working set {c.ws / 1e6:.0f} MB, process peak {c.peak_ws / 1e6:.0f} MB"
    return label
