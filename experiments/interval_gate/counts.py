from state import *


def count_scale(t,cache):
    geo=group_columns(cache,"shape",["o_outside4","r_outside4"])
    no,nr=t.n_o.to_numpy(dtype=np.float32),t.n_r.to_numpy(dtype=np.float32)
    om,rm=np.nan_to_num(geo["o_outside4"]),np.nan_to_num(geo["r_outside4"])
    return np.maximum(6,.20*(no+nr)+.75*(om*no+rm*nr)+.50*abs(no-nr)).astype(np.float32)


def count_heads(data,cache,seed,groups,apply=None,apply_cache=None):
    layout=feature_layout(cache,groups)
    t=load_training(data)
    parts=columns(data,["n_o","n_r","piece_rows","p_slope"])
    scale=count_scale(parts,cache)
    valid=t.paired.isin([1,2]).to_numpy()
    h,n,g,ng,dh,dn,dg=[t[c].to_numpy(dtype=np.float64) for c in ("h0","n0","g0","ng","dh","dn","dg")]
    with np.errstate(invalid="ignore",divide="ignore"):
        p=h/n
        relative=np.clip((p/(g/ng))**2*n/ng,.05,16)
        advantage=dh-p*dn+relative*dg
    weight=scale/(np.maximum(n,100)*np.sqrt(t.n_win*np.maximum(t.denom,.5)))
    weight=np.asarray(weight)
    targets=[np.clip((dh-dn)/scale,-2.5,2.5),np.clip(dg/scale,-2.5,2.5),
             np.clip(abs(advantage)/scale,0,3.)]
    folds=assignment(t,seed) if apply is None else np.full(len(t),-1,np.int8)
    output_layout=layout if apply is None else feature_layout(apply_cache,groups)
    nout=len(t) if apply is None else pq.ParquetFile(Path(apply)/"intervals.parquet").metadata.num_rows
    out=np.zeros((nout,3),np.float32)
    for k in (range(5) if apply is None else [0]):
        start=time.perf_counter()
        idx=np.flatnonzero(folds==k) if apply is None else np.arange(nout,dtype=np.int32)
        for j,y in enumerate(targets):
            tr,w=sample_training(valid & (folds!=k) & np.isfinite(y),weight,np.random.default_rng(seed+1009*k+j))
            model=train_booster(layout,tr,y,w,None,seed+k+97*j,objective="regression",rounds=285,leaves=39)
            out[idx,j]=predict_rows(model,output_layout,idx,raw=False)
            del model
        print(memory_line(f"count fold {k}, {time.perf_counter()-start:.1f}s"),flush=True)
    return out


def count_decision(data,cache,heads,state):
    t=columns(data,"id curve ya p_ctl n_o n_r piece_rows p_slope".split())
    pc=encode(t,["id","curve","ya"])
    f=first_in(pc)
    scale=count_scale(t,cache)
    dn=(t.n_r-t.n_o).to_numpy(dtype=float)
    ma,mb,amp=(heads[:,j]*scale for j in range(3))
    p0,r0=np.clip(state[:,0],.05,.9999),np.clip(state[:,1],.05,.9999)
    size=t.piece_rows.to_numpy()[f]*t.p_slope.to_numpy()[f]
    n0=np.maximum(20,size*np.exp(np.clip(state[:,3],-3,.5)))
    ng=n0/np.exp(np.clip(state[:,2],-2,2))
    p,r,n=p0,r0,n0
    prior_score=2*(t.p_ctl.to_numpy()-.55)
    take=prior_score>0
    for _ in range(3):
        ratio=np.clip((p/np.maximum(.025,r))**2*n/ng,.07,12)
        value=ma+(1-p[pc])*dn+ratio[pc]*mb
        vote=np.clip(value/np.maximum(amp,.025*scale),-1.,1.)
        confidence=.72*vote+.28*prior_score
        take=confidence>0
        n=np.maximum(n0*.3,n0+np.bincount(pc[take],dn[take],len(f)))
        p=np.clip((p0*n0+np.bincount(pc[take],(ma+dn)[take],len(f)))/n,.025,.9999)
        r=np.clip(r0+np.bincount(pc[take],mb[take],len(f))/ng,.025,.9999)
    return take,confidence


if __name__=="__main__":
    stack,seed=sys.argv[1:3]
    data,cache,seed=DATA/stack,CACHE/stack,int(seed)
    groups=["base","context","shape"]
    if len(sys.argv)>3 and sys.argv[3]=="cross":
        groups.append("cross")
    state_path=cache/f"state_{seed}.npy"
    state=np.load(state_path) if state_path.exists() else state_oof(data,cache,seed)
    heads=count_heads(data,cache,seed,groups)
    name=("counts_cross" if "cross" in groups else "counts")+f"_{stack}_{seed}"
    np.save(cache/(name+"_heads.npy"),heads)
    take,confidence=count_decision(data,cache,heads,state)
    np.save(cache/(name+".npy"),confidence)
    take_score(data,take,name)
