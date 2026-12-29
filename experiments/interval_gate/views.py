from physical import *
from scipy.sparse import load_npz


def view_values(cache):
    # Odd fields reverse sign when the two original/re-traced alternatives exchange roles.
    base=group_columns(cache,"base",["p_ctl","agree","taken","near_o","near_r","w_o","w_r","e_dd",
                                    "p_e_std","piece_dis","p_slope","p_agree","e_cov_o","e_cov_r","p_miss"])
    yield "gate_margin",margin(base["p_ctl"])-margin(.55),True
    yield "mask_margin",base["taken"]-base["agree"],True
    yield "contact_margin",base["near_o"]-base["near_r"],True
    yield "width_margin",np.log1p(base["w_r"])-np.log1p(base["w_o"]),True
    yield "identity_margin",base["e_dd"],True
    yield "coverage_margin",base["e_cov_r"]-base["e_cov_o"],True
    for nm in ("p_e_std","piece_dis","p_slope","p_agree","p_miss"):
        yield nm,base[nm],False
    del base
    shape=group_columns(cache,"shape",["o_outside4","r_outside4","o_angle_change","r_angle_change",
                         "o_outside4_identity","r_outside4_identity","branch_on_far","mask_o_on_far","mask_r_on_far"])
    for name,l,r in [("outside_margin","o_outside4","r_outside4"),
                      ("curvature_margin","o_angle_change","r_angle_change"),
                      ("exposed_identity_margin","o_outside4_identity","r_outside4_identity"),
                      ("separated_mask_margin","mask_r_on_far","mask_o_on_far")]:
        yield name,shape[l]-shape[r],True
    yield "branch_share",shape["branch_on_far"],False
    del shape
    branches=group_columns(cache,"branches",["same_mask_run","supported_split","o_line4","r_line4"])
    yield "same_mask_run",branches["same_mask_run"],False
    yield "supported_split",branches["supported_split"],False
    yield "straight_margin",branches["o_line4"]-branches["r_line4"],True
    del branches
    rival=group_columns(cache,"neighbors",["neighbour_difference_run40"])
    yield "sustained_rival",rival["neighbour_difference_run40"],True


def column_write(path,i,v):
    m=np.load(path,mmap_mode="r+")
    m[:,i]=v
    del m


def make_view(cache,other):
    path,meta=cache/"views.npy",cache/"views.json"
    if path.exists() and meta.exists():
        return
    W=load_npz(cache/"transport.npz")
    absw=abs(W)
    cov=np.asarray(absw.sum(axis=1)).ravel()
    best=np.zeros(len(cov),np.float32)
    np.maximum.at(best,np.repeat(np.arange(len(cov),dtype=np.int32),np.diff(W.indptr)),abs(W.data))
    names=["view_coverage","view_largest_weight"]
    nfields=20
    create_array(path,(len(cov),2+2*nfields))
    column_write(path,0,cov)
    column_write(path,1,best)
    for (nm,x,odd),(nm2,y,odd2) in zip(view_values(cache),view_values(other)):
        assert nm==nm2 and odd==odd2
        good=np.isfinite(y)
        denom=absw@good.astype(np.float32)
        v=(W if odd else absw)@np.where(good,y,0).astype(np.float32)
        v=np.divide(v,denom,out=np.full(len(v),np.nan,np.float32),where=denom>.08)
        column_write(path,len(names),v)
        column_write(path,len(names)+1,x-v)
        names.extend(["other_view_"+nm,"view_difference_"+nm])
    assert len(names)==2+2*nfields
    meta.write_text(json.dumps(names),encoding="utf-8")
    print(memory_line("corresponding mask and identity observations"),flush=True)


def local_material(t):
    h,n,g,ng=[t[c].to_numpy(dtype=float) for c in ("h0","n0","g0","ng")]
    with np.errstate(invalid="ignore",divide="ignore"):
        p,r=h/n,g/ng
        k=np.clip((p/r)**2*n/ng,.08,12)
        derivative=2*(r/(p+r))**2/n
    local=(t.dh-t.dn).to_numpy()+k*t.dg.to_numpy()
    return local,derivative


def view_training_target(t,other_t,cache,src,src_other):
    own=paired_marginal(t,encode(t,["id","curve","ya"]))
    left,gradient=local_material(t)
    right,_=local_material(other_t)
    # Visible point mass sets a common scale for overlapping intervals of different lengths.
    scale=np.maximum(src.n_o.to_numpy()+src.n_r.to_numpy(),4)
    scale2=np.maximum(src_other.n_o.to_numpy()+src_other.n_r.to_numpy(),4)
    W=load_npz(cache/"transport.npz")
    known=np.isfinite(right)&other_t.paired.isin([1,2]).to_numpy()
    mapped=W@np.where(known,np.clip(right/scale2,-2,2),0).astype(np.float32)
    cov=abs(W)@known.astype(np.float32)
    projected=(mapped/np.maximum(cov,1e-5))*scale
    alpha=.45*np.clip((cov-.3)/.65,0,1)
    good=np.isfinite(left+gradient)&(cov>.3)&t.paired.isin([1,2]).to_numpy()
    own[good]+=alpha[good]*gradient[good]*(projected[good]-left[good])
    return own


def multiview_predictions(data,other_data,cache,seed,apply=None,apply_cache=None):
    groups=["base","context","shape","cross","neighbors","branches","style","views"]
    layout=local_layout(cache,groups)
    ext_layout=layout if apply is None else local_layout(apply_cache,groups)
    t=load_training(data)
    other=load_training(other_data)
    src=columns(data,["n_o","n_r","mode_id"])
    src2=columns(other_data,["n_o","n_r"])
    delta=view_training_target(t,other,cache,src,src2)
    del other,src2
    weight=abs(delta)/np.maximum(.5,t.n_win.to_numpy()*t.denom.to_numpy())**.64
    weight*=np.choose(src.mode_id.to_numpy(),[.9,.85,1.5,1.45])*np.where(t.paired.to_numpy()==-1,.45,1.)
    folds=assignment(t,seed) if apply is None else np.full(len(t),-1,np.int8)
    p0=prior(t) if apply is None else prior(columns(apply,["p_ctl"]))
    pred=np.empty(len(p0),np.float32)
    for k in (range(5) if apply is None else [0]):
        st=time.perf_counter()
        tr,w=sample_training(folds!=k,weight,np.random.default_rng(seed+1009*k),limit=510000)
        model=train_booster(layout,tr,delta>0,w,None,seed+k,rounds=480,leaves=39)
        idx=np.flatnonzero(folds==k) if apply is None else np.arange(len(p0),dtype=np.int32)
        pred[idx]=.75*predict_rows(model,ext_layout,idx)+.25*p0[idx]-.06
        del model
        print(memory_line(f"two-view fold {k}, {time.perf_counter()-st:.1f}s"),flush=True)
    return pred


if __name__=="__main__":
    stack=sys.argv[1]
    other="t14n" if stack=="t14m" else "t14m"
    cache=CACHE/stack
    make_view(cache,CACHE/other)
    if sys.argv[2]!="features":
        seed=int(sys.argv[2])
        pred=multiview_predictions(DATA/stack,DATA/other,cache,seed)
        name=f"views_{stack}_{seed}"
        np.save(cache/(name+".npy"),pred)
        take_score(DATA/stack,pred>0,name)
