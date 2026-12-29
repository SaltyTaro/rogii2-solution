from nested import *


def routing_booster(layout,idx,labels,weight,seed):
    X=gather(layout,idx)
    w=np.minimum(weight,np.quantile(weight,.999))
    w/=w.mean()
    params=dict(objective="multiclass",num_class=3,metric="None",verbosity=-1,num_threads=THREADS,deterministic=True,
                force_col_wise=True,learning_rate=.052,num_leaves=31,max_bin=79,min_data_in_leaf=100,
                lambda_l2=9.,feature_fraction=.83,bagging_fraction=.89,bagging_freq=1,
                histogram_pool_size=150,seed=seed)
    ds=lgb.Dataset(X,label=labels[idx],weight=w,params=params,free_raw_data=True)
    ds.construct()
    del X
    model=lgb.train(params,ds,num_boost_round=225)
    model.free_dataset()
    return model


def expert_predictions(data,cache,seed,apply=None,apply_cache=None,diagnostic=False):
    groups=["base","context","shape","cross","neighbors","branches","style"]
    layout=local_layout(cache,groups)
    ext_layout=layout if apply is None else local_layout(apply_cache,groups)
    t=load_training(data)
    pc=encode(t,["id","curve","ya"])
    f=first_in(pc)
    ctl=t.p_ctl.to_numpy()>.55
    valid=t.paired.isin([1,2]).to_numpy()
    mask=ctl & valid
    h,n,g=[t[c].to_numpy()[f]+np.bincount(pc[mask],t[d].to_numpy()[mask],len(f))
           for c,d in [("h0","dh"),("n0","dn"),("g0","dg")]]
    with np.errstate(divide="ignore",invalid="ignore"):
        fc=2*h*g/(h*t.ng.to_numpy()[f]+n*g)
    exact=(t.dh.to_numpy()==t.dn.to_numpy())&(t.dg.to_numpy()==0)&valid
    hard=(fc[pc]<.82)|(t.paired.to_numpy()!=1)
    regime=np.where(exact,0,np.where(hard,1,2)).astype(np.int8)
    delta=paired_marginal(t,pc)
    mode=columns(data,["mode_id"]).mode_id.to_numpy()
    weight=np.abs(delta)*(1/np.maximum(.5,t.n_win.to_numpy()*t.denom.to_numpy()))**.64
    weight*=np.choose(mode,[.9,.85,1.5,1.45])*np.where(t.paired.to_numpy()==-1,.45,1)
    folds=assignment(t,seed) if apply is None else np.full(len(t),-1,np.int8)
    ext=columns(data if apply is None else apply,["n_o","n_r","p_ctl"])
    length_sign=np.sign((ext.n_r-ext.n_o).to_numpy())
    anchor=prior(ext)
    out=np.zeros(len(ext),np.float32)
    parts=np.empty((len(ext),5),np.float32) if diagnostic else None
    for k in (range(5) if apply is None else [0]):
        start=time.perf_counter()
        tr=folds!=k
        idx=np.flatnonzero(folds==k) if apply is None else np.arange(len(ext),dtype=np.int32)
        train_rows,w=sample_training(tr,weight,np.random.default_rng(seed+31*k),limit=470000)
        router=routing_booster(layout,train_rows,regime,w,seed+k)
        pr=np.empty((len(idx),3),np.float32)
        for i in range(0,len(idx),24576):
            jj=idx[i:i+24576]
            pr[i:i+len(jj)]=router.predict(gather(ext_layout,jj),num_threads=THREADS)
        del router
        if parts is not None:
            parts[idx,:3]=pr
        vote=pr[:,0]*length_sign[idx]
        for rid in (1,2):
            train_rows,w=sample_training(tr & (regime==rid),weight,np.random.default_rng(seed+1009*k+rid),limit=390000)
            model=train_booster(layout,train_rows,delta>0,w,None,seed+19*rid+k,rounds=370,leaves=35)
            logits=predict_rows(model,ext_layout,idx)
            if parts is not None:
                parts[idx,2+rid]=logits
            vote+=pr[:,rid]*np.tanh(np.clip(logits,-12,12)*.5)
            del model
        p=np.clip(.5+.5*vote,.001,.999)
        out[idx]=.77*margin(p)+.23*anchor[idx]-.06
        print(memory_line(f"mechanism experts fold {k}, {time.perf_counter()-start:.1f}s"),flush=True)
    if parts is not None:
        np.save(cache/f"expert_parts_{seed}.npy",parts)
    return out


if __name__=="__main__":
    stack,seed=sys.argv[1],int(sys.argv[2])
    data,cache=DATA/stack,CACHE/stack
    pred=expert_predictions(data,cache,seed,diagnostic=True)
    name=f"experts_{stack}_{seed}"
    np.save(cache/(name+".npy"),pred)
    take_score(data,pred>0,name)
