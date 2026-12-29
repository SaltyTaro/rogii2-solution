from counts import *


def local_layout(cache,groups):
    # These quantities can identify individual wells or encode a piece's mean control decision.
    # Only the deployed prior and the independent sibling gate carry control probabilities.
    omit={"p_ctl","w_niv","window_mean_p","window_mean_dis","curve_span_windows","curve_edge_windows",
          "curve_mean_p","curve_mean_dis","curve_mean_near","curve_mean_agree","piece_mean_p","piece_mean_p_strong",
          "x_position_window"}
    return [(p,[n for n in names if n not in omit and not n.startswith("well_")]) for p,names in
            feature_layout(cache,groups)]


def paired_marginal(t,pc):
    f=first_in(pc)
    ctl=t.p_ctl.to_numpy()>.55
    valid=t.paired.isin([1,2]).to_numpy()
    used=ctl & valid
    constants=[]
    for c,dc in [("h0","dh"),("n0","dn"),("g0","dg")]:
        base=t[c].to_numpy()[f]+np.bincount(pc[used],t[dc].to_numpy()[used],len(f))
        constants.append(base[pc]-np.where(used,t[dc].to_numpy(),0))
    h,n,g=constants
    ng=t.ng.to_numpy()
    def soft_value(h,n,g):
        with np.errstate(invalid="ignore",divide="ignore"):
            fv=np.nan_to_num(2*h*g/(h*ng+n*g))
        activation=1/(1+np.exp(-np.clip((fv-.50)/.042,-30,30)))
        return fv*(.06+.94*activation)
    delta=soft_value(h+t.dh.to_numpy(),n+t.dn.to_numpy(),g+t.dg.to_numpy())-soft_value(h,n,g)
    return np.where(valid,delta,np.where(t.paired.to_numpy()==-1,t.gain.to_numpy(),0))


def physical_predictions(data,cache,seed,recipe,apply=None,apply_cache=None):
    groups=["base","context","shape","cross"]
    if recipe in ("ownership","style"):
        groups+=["neighbors"]
    if recipe=="style":
        groups+=["branches","style"]
    layout=local_layout(cache,groups)
    apply_layout=layout if apply is None else local_layout(apply_cache,groups)
    t=load_training(data)
    mode=columns(data,["mode_id"]).mode_id.to_numpy()
    if recipe in ("ownership","style"):
        delta=paired_marginal(t,encode(t,["id","curve","ya"]))
    else:
        delta=raw_gain(t)
    value=1./np.maximum(t.n_win.to_numpy()*np.maximum(.5,t.denom.to_numpy()),.5)
    importance=np.abs(delta)*value**.64*np.choose(mode,[.90,.85,1.5,1.45])
    importance*=np.where(t.paired.to_numpy()==-1,.45,1.)
    initial=prior(t)
    folds=assignment(t,seed) if apply is None else np.full(len(t),-1,np.int8)
    test_prior=initial if apply is None else prior(columns(apply,["p_ctl"]))
    pred=np.zeros(len(test_prior),np.float32)
    for k in (range(5) if apply is None else [0]):
        start=time.perf_counter()
        tr,w=sample_training(folds!=k,importance,np.random.default_rng(seed+1009*k),limit=520000)
        model=train_booster(layout,tr,delta>0,w,None,seed+k,rounds=480,leaves=39)
        idx=np.flatnonzero(folds==k) if apply is None else np.arange(len(test_prior),dtype=np.int32)
        independent=predict_rows(model,apply_layout,idx)
        pred[idx]=.75*independent+.25*test_prior[idx]-.06
        del model
        print(memory_line(f"{recipe} fold {k}, {time.perf_counter()-start:.1f}s"),flush=True)
    return pred


if __name__=="__main__":
    stack,seed,recipe=sys.argv[1],int(sys.argv[2]),sys.argv[3]
    data,cache=DATA/stack,CACHE/stack
    pred=physical_predictions(data,cache,seed,recipe)
    name=f"{recipe}_{stack}_{seed}"
    np.save(cache/(name+".npy"),pred)
    if "--auxiliary" not in sys.argv[4:]:
        take_score(data,pred>0,name)
