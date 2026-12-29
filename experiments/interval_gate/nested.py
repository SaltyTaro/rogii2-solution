from physical import *
from branches import make_branches


def piece_inputs(data,cache):
    t,pc,f,x=pieces(data,cache)
    for group,names in [
        ("cross",["sibling_match","sibling_cover_direct","sibling_probability","sibling_original_vote",
                  "sibling_retrace_vote","sibling_original_plane_margin"]),
        ("neighbors",["neighbour_o_stable","neighbour_r_stable","neighbour_difference_run40"]),
        ("branches",["same_mask_run","supported_split","o_line4","r_line4","o_identity_above_pad","r_identity_above_pad"])]:
        for name,v in group_columns(cache,group,names).items():
            x["pc_"+name]=group_mean(pc,v,t.rows.to_numpy())
    return t.iloc[f][["id","curve","ya"]].reset_index(drop=True),pc,f,x.to_numpy(dtype=np.float32)


STATE_NAMES=["state_precision","state_recall","state_density_ratio","state_paired","state_cliff",
             "state_free","state_low_vote","state_high_vote","state_all_change","state_hidden_fraction"]


def state_targets(t,pc,f):
    h,n,g,ng=[t[c].to_numpy()[f].astype(float) for c in ("h0","n0","g0","ng")]
    cl=t.paired.to_numpy()[f]
    counted=(cl==1)|(cl==2)
    p0=t.p_ctl.to_numpy()
    val=raw_gain(t)
    with np.errstate(invalid="ignore",divide="ignore"):
        prec=h/n
        recall=g/ng
        fbase=2*prec*recall/(prec+recall)
        density=np.log(np.clip(n/ng,.04,25))
    target=[prec,recall,density,(cl==1).astype(float),((fbase>=.32)&(fbase<=.69)).astype(float),(cl==2).astype(float)]
    masks=[counted,counted,counted,np.isfinite(cl),np.isfinite(cl),np.isfinite(cl)]
    weights=[None]*len(target)
    for select in (p0<=.55,p0>.55):
        weight=np.where(np.isfinite(val)&select,np.abs(val),0)
        total=np.bincount(pc,weight,len(f))
        plus=np.bincount(pc,np.where(val>0,weight,0),len(f))
        target.append(plus/np.maximum(total,1.e-12))
        masks.append(counted & (total>0))
        weights.append(np.sqrt(np.clip(total,.003,.30)))
    d=[]
    for c in ["dh","dn","dg"]:
        d.append(np.bincount(pc,np.nan_to_num(t[c].to_numpy()),len(f)))
    h1,n1,g1=h+d[0],n+d[1],g+d[2]
    with np.errstate(divide="ignore",invalid="ignore"):
        fall=2*h1*g1/(h1*ng+g1*n1)
    target.extend([np.clip(fall-fbase,-.45,.45),np.log(np.clip(n/np.maximum(
        (t.piece_rows*t.p_slope).to_numpy()[f],1),.015,8))])
    masks.extend([counted,counted])
    weights.extend([None,None])
    return list(zip(target,masks,weights))


def infer_states(xtrain,ylist,ix_train,xtest,seed):
    out=np.zeros((len(xtest),len(ylist)),np.float32)
    xx=np.vstack([xtrain,xtest])
    test=np.arange(len(xtrain),len(xx))
    for j,(y,m,w) in enumerate(ylist):
        good=ix_train[np.isfinite(y[ix_train]) & m[ix_train]]
        obj="binary" if j in [3,4,5] else "regression"
        if obj=="binary" and np.unique(y[good]).size<2:
            out[:,j]=np.mean(y[good]) if len(good) else 0
        else:
            out[:,j]=small_predict(xx,y,good,test,seed+19*j,w,obj,rounds=145,leaves=19)
    return out


def nested_states(pt,x,ylist,tr,te,seed,xtest=None):
    states=np.full((len(pt),len(ylist)),np.nan,np.float32)
    group_codes,ids=pd.factorize(pt.id.iloc[tr],sort=True)
    inner=GroupKFold(3,shuffle=True,random_state=seed+1601)
    for k,(ia,ib) in enumerate(inner.split(ids,groups=ids)):
        valid=np.isin(group_codes,ib)
        fit,val=tr[~valid],tr[valid]
        states[val]=infer_states(x,ylist,fit,x[val],seed+709*k)
    if xtest is None:
        states[te]=infer_states(x,ylist,tr,x[te],seed+3001)
        return states,None
    return states,infer_states(x,ylist,tr,xtest,seed+3001)


def state_layout(cache,tag,state,pc):
    path=cache/(tag+".npy")
    create_array(path,(len(pc),len(STATE_NAMES)))
    for i in range(0,len(pc),32768):
        j=min(i+32768,len(pc))
        write_part(path,i,j,state[pc[i:j]])
    path.with_suffix(".json").write_text(json.dumps(STATE_NAMES),encoding="utf-8")
    return [(path,STATE_NAMES)]


def nested_predictions(data,cache,seed,apply=None,apply_cache=None):
    groups=["base","context","shape","cross","neighbors","branches"]
    layout=local_layout(cache,groups)
    test_layout=layout if apply is None else local_layout(apply_cache,groups)
    pt,pc,f,x=piece_inputs(data,cache)
    t=load_training(data)
    parts=columns(data,["mode_id","piece_rows","p_slope"])
    for c in ("piece_rows","p_slope"):
        t[c]=parts[c].to_numpy()
    ylist=state_targets(t,pc,f)
    delta=paired_marginal(t,pc)
    value=1./np.maximum(t.n_win.to_numpy()*np.maximum(.5,t.denom.to_numpy()),.5)
    importance=np.abs(delta)*value**.64*np.choose(parts.mode_id.to_numpy(),[.90,.85,1.5,1.45])
    importance*=np.where(t.paired.to_numpy()==-1,.45,1.)
    folds=assignment(pt,seed) if apply is None else np.full(len(pt),-1,np.int8)
    frow=folds[pc]
    initial=prior(t)
    if apply is None:
        ext_pc=ext_x=None
        test_prior=initial
    else:
        _,ext_pc,_,ext_x=piece_inputs(apply,apply_cache)
        test_prior=prior(columns(apply,["p_ctl"]))
    pred=np.zeros(len(test_prior),np.float32)
    for k in (range(5) if apply is None else [0]):
        start=time.perf_counter()
        tr_pc,te_pc=np.flatnonzero(folds!=k),np.flatnonzero(folds==k)
        states,ext_s=nested_states(pt,x,ylist,tr_pc,te_pc,seed+67*k,ext_x)
        name=f"nested_state_{seed}_{k}"
        sl=state_layout(cache,name,states,pc)
        ext_sl=sl if apply is None else state_layout(apply_cache,name,ext_s,ext_pc)
        tr,w=sample_training(frow!=k,importance,np.random.default_rng(seed+1009*k),limit=520000)
        model=train_booster(layout+sl,tr,delta>0,w,None,seed+k,rounds=520,leaves=39)
        idx=np.flatnonzero(frow==k) if apply is None else np.arange(len(test_prior),dtype=np.int32)
        independent=predict_rows(model,test_layout+ext_sl,idx)
        pred[idx]=.75*independent+.25*test_prior[idx]-.06
        del model
        print(memory_line(f"nested fold {k}, {time.perf_counter()-start:.1f}s"),flush=True)
    return pred


if __name__=="__main__":
    stack,seed=sys.argv[1],int(sys.argv[2])
    data,cache=DATA/stack,CACHE/stack
    pred=nested_predictions(data,cache,seed)
    name=f"nested_{stack}_{seed}"
    np.save(cache/(name+".npy"),pred)
    take_score(data,pred>0,name)
