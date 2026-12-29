from neighbors import *
from branches import make_branches
from scan_style import make_style


LABELS={"gain","paired","f_o","f_cnt","h0","n0","g0","ng","dh","dn","dg","n_win","denom"}


def fixture(data,dest,wells,include_labels=False):
    dest.mkdir(parents=True,exist_ok=True)
    pf=pq.ParquetFile(data/"intervals.parquet")
    cols=[nm for nm in pf.schema_arrow.names if include_labels or nm not in LABELS]
    tab=pq.read_table(data/"intervals.parquet",columns=cols,filters=[("id","in",list(wells))],
                      use_threads=False,pre_buffer=False)
    iv=tab.column("iv").to_numpy().astype(np.int64)
    assert len(iv)>0 and np.all(np.diff(iv)>0)
    iv_header=tab.schema.field("iv")
    tab=tab.set_column(tab.schema.get_field_index("iv"),iv_header,pa.array(np.arange(len(iv),dtype=np.int64)))
    pq.write_table(tab,dest/"intervals.parquet",compression="zstd",row_group_size=32768)
    of=open_rows(data,"off")
    count=of[iv+1]-of[iv]
    off=np.r_[np.int64(0),np.cumsum(count)]
    np.save(dest/"rows_off.npy",off)
    breaks=np.r_[0,np.flatnonzero(np.diff(iv)!=1)+1,len(iv)]
    for name in ["r","u8","x","e"]:
        source=open_rows(data,name)
        new=np.lib.format.open_memmap(dest/("rows_"+name+".npy"),mode="w+",dtype=source.dtype,
                                       shape=(int(off[-1]),*source.shape[1:]))
        for a,b in zip(breaks[:-1],breaks[1:]):
            new[off[a]:off[b]]=source[of[iv[a]]:of[iv[b-1]+1]]
        del new,source
    return iv


def check_inputs():
    wells=pd.read_csv(DATA/"wells.csv",dtype={"id":str,"mode":str})
    ids=wells.sort_values("id").groupby("mode",sort=True).nth(3).id.to_list()
    assert len(ids)==4
    groups=["base","context","shape","cross","neighbors","branches","style"]
    base=CACHE/"label_free_check"
    report={"wells":ids,"omitted_columns":sorted(LABELS),"stacks":{}}
    rows=[]
    for stack in ("t14m","t14n"):
        data=base/"inputs"/stack
        cache=base/"features"/stack
        original=fixture(DATA/stack,data,ids)
        assert LABELS.isdisjoint(pq.ParquetFile(data/"intervals.parquet").schema_arrow.names)
        rows.append(original)
        for name in ["base","context","shape"]:
            ensure_group(data,cache,name)
        make_neighbors(data,cache)
        make_branches(data,cache)
        make_style(data,cache)
    make=base/"features"
    build_cross(base/"inputs"/"t14m",make/"t14m",base/"inputs"/"t14n",make/"t14n")
    if all((CACHE/stack/"views.json").exists() for stack in ("t14m","t14n")):
        from transport import make_transport
        from views import make_view
        make_transport(base/"inputs"/"t14m",make/"t14m",base/"inputs"/"t14n",make/"t14n")
        make_view(make/"t14m",make/"t14n")
        make_view(make/"t14n",make/"t14m")
        groups.append("views")
    for stack,original in zip(("t14m","t14n"),rows):
        result={}
        for group in groups:
            ref=np.load(CACHE/stack/(group+".npy"),mmap_mode="r")
            clean=np.load(make/stack/(group+".npy"),mmap_mode="r")
            max_abs=diff_count=0
            for i in range(0,len(original),4096):
                v1=ref[original[i:i+4096]]
                v2=clean[i:i+4096]
                np.testing.assert_allclose(v1,v2,rtol=1e-6,atol=1e-5)
                d=np.nan_to_num(abs(v1-v2))
                max_abs=max(max_abs,float(d.max()))
                diff_count+=int(np.count_nonzero(d))
            result[group]=dict(columns=clean.shape[1],max_abs=max_abs,finite_differences=diff_count)
        report["stacks"][stack]=dict(intervals=len(original),features=result)
    (TABLES/"label_free_inputs.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(memory_line("label-stripped feature equivalence"),flush=True)


if __name__=="__main__":
    check_inputs()
