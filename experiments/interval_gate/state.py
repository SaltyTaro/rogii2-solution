from search import *


def group_columns(cache,group,names):
    path,available=feature_layout(cache,[group])[0]
    m=np.load(path,mmap_mode="r")
    result={}
    for name in names:
        result[name]=m[:,available.index(name)].copy()
    del m
    return result


def pieces(data,cache):
    cols="""id curve ya x_ref a b rows n_o n_r near_o near_r p_ctl agree dmax w_o w_r e_dd piece_rows
    piece_dis n_slots mode_id p_agree p_agree50 p_taken p_niv p_slope p_miss p_width p_near p_dmax p_rows_iv
    p_agree_iv w_niv p_e_std""".split()
    t=columns(data,cols)
    pc=encode(t,["id","curve","ya"])
    f=first_in(pc)
    frame=t.iloc[f].copy().reset_index(drop=True)
    fixed="""piece_rows piece_dis n_slots mode_id p_agree p_agree50 p_taken p_niv p_slope p_miss p_width p_near
    p_dmax p_rows_iv p_agree_iv w_niv p_e_std""".split()
    v={c:frame[c].to_numpy(dtype=np.float32) for c in fixed}
    w=t.rows.to_numpy()
    for name,xx in [("x",t.x_ref),("ctl",t.p_ctl),("strong_r",t.p_ctl>.8),("strong_o",t.p_ctl<.2),
                    ("no",t.near_o),("nr",t.near_r),("n_o",t.n_o/t.rows),("n_r",t.n_r/t.rows),
                    ("mean_dmax",t.dmax),("wide_o",t.w_o>2),("wide_r",t.w_r>2),("identity",t.e_dd)]:
        v[name]=group_mean(pc,xx,w)
    v["x_sd"]=np.sqrt(group_mean(pc,(t.x_ref.to_numpy()-v["x"][pc])**2,w))
    for group,names in [("context","curve_edge_windows curve_span_windows well_edge_windows well_span_windows curve_mean_p curve_mean_agree curve_mean_dis curve_mean_near well_mean_p well_mean_dis window_mean_dis".split()),
                        ("shape","branch_on_far padding_mask_o mask_o_on_far padding_near o_outside4 r_outside4 o_outside4_identity r_outside4_identity o_angle_change r_angle_change o_max_width r_max_width".split())]:
        for c,arr in group_columns(cache,group,names).items():
            v[c]=arr[f] if group=="context" else group_mean(pc,arr,w)
    piece_window=encode(frame,["id","ya"])
    lane=encode(frame,["id","curve"])
    well=encode(frame,["id"])
    v["lane_nwindows"]=np.bincount(lane)[lane]
    v["window_pieces"]=np.bincount(piece_window)[piece_window]
    for codes,name in [(well,"well"),(piece_window,"window"),(lane,"lane")]:
        order=pd.Series(v["x"]).groupby(codes).rank(pct=True).to_numpy()
        v[name+"_x_rank"]=order
        v[name+"_x_relative"]=v["x"]-group_mean(codes,v["x"])[codes]
    laneorder=np.lexsort((frame.ya.to_numpy(),lane))
    for name in ["ctl","p_agree","piece_dis","p_dmax","p_near","p_e_std","x","p_slope"]:
        val=v[name]
        for direction,tag in [(-1,"next"),(1,"prev")]:
            other=np.roll(laneorder,direction)
            valid=(lane[other]==lane[laneorder]) & (abs(frame.ya.to_numpy()[other]-frame.ya.to_numpy()[laneorder])<=3200)
            tmp=np.full(len(f),np.nan,np.float32)
            tmp[laneorder[valid]]=val[other[valid]]
            v[tag+"_piece_"+name]=tmp
    return t,pc,f,pd.DataFrame(v,dtype=np.float32)


def small_predict(x,targets,train,test,seed,weight=None,objective="regression",rounds=190,leaves=23):
    xtrain=x[train]
    w=None if weight is None else weight[train].copy()
    if w is not None:
        w=np.minimum(w,np.quantile(w,.995))
        w/=w.mean()
    params=dict(objective=objective,metric="None",verbosity=-1,num_threads=THREADS,deterministic=True,force_col_wise=True,
                learning_rate=.042,num_leaves=leaves,max_bin=79,min_data_in_leaf=60,lambda_l2=10.,
                feature_fraction=.76,bagging_fraction=.85,bagging_freq=1,seed=seed)
    ds=lgb.Dataset(xtrain,label=targets[train],weight=w,params=params)
    model=lgb.train(params,ds,num_boost_round=rounds)
    return model.predict(x[test],num_threads=THREADS).astype(np.float32)


def state_oof(data,cache,seed):
    t,pc,f,x=pieces(data,cache)
    target=columns(data,["h0","n0","g0","ng","paired","f_cnt"]).iloc[f]
    out=state_predictions(t,pc,f,x,target,seed)
    np.save(cache/f"state_{seed}.npy",out)
    return out


def state_predictions(t,pc,f,x,target,seed,other=None):
    # Each state head and each interval count head trains independently on the outer training wells.
    # Their predictions meet only in the analytic score/selection step.
    x=x.to_numpy(dtype=np.float32)
    if other is None:
        val_folds=assignment(t.iloc[f],seed)
        folds=range(5)
        n=len(f)
    else:
        val_folds=np.full(len(f),-1)
        n=len(other)
        x=np.vstack([x,other])
        folds=[0]
    out=np.full((n,5),np.nan,np.float32)
    h,nn,g,ng,cl,fc=[target[c].to_numpy() for c in ("h0","n0","g0","ng","paired","f_cnt")]
    size=np.maximum((t.piece_rows*t.p_slope).to_numpy()[f],1)
    ok=(cl==1)|(cl==2)
    for k in folds:
        train=(val_folds!=k)
        idx=np.flatnonzero(val_folds==k) if other is None else np.arange(len(f),len(x))
        pred_idx=idx if other is None else idx-len(f)
        for c,y in enumerate([h/nn,g/ng,np.log(np.clip(nn/ng,.05,20)),np.log(np.clip(nn/size,.02,10)),
                              (cl==1).astype(np.float32)]):
            mask=(ok & np.isfinite(y)) if c<4 else np.isfinite(cl)
            out[pred_idx,c]=small_predict(x,y,np.flatnonzero(mask & train),idx,seed+k+c*13,
                                           objective="regression" if c<4 else "binary")
    return out


def exact_piece_values(t,pc,f,policy):
    cl=t.paired.to_numpy()
    ok=policy & ((cl==1)|(cl==2))
    h,n,g,ng=[t[c].to_numpy()[f].astype(np.float64) for c in ("h0","n0","g0","ng")]
    for out,c in [(h,"dh"),(n,"dn"),(g,"dg")]:
        out+=np.bincount(pc[ok],t[c].to_numpy()[ok],len(f))
    with np.errstate(invalid="ignore",divide="ignore"):
        fv=np.nan_to_num(2*h*g/(h*ng+n*g))
    val=np.where(fv>=.5,fv,0.)
    spur=policy & (cl==-1)
    val+=np.bincount(pc[spur],t.gain.to_numpy()[spur],len(f))
    return val


SET_CUTS=[.0,.16,.32,.43,.68,.82,1.]


def set_table(data,cache,train=True):
    t,pc,f,x=pieces(data,cache)
    target=load_training(data) if train else None
    ctl=t.p_ctl.to_numpy()>.55
    base=exact_piece_values(target,pc,f,ctl) if train else None
    results=[]
    exposures=[]
    labels=[]
    attributes=dict(prob=t.p_ctl.to_numpy(),slope=(t.n_r-t.n_o).to_numpy()/np.maximum(t.n_o+t.n_r,1),
                    near_o=t.near_o.to_numpy(),near_r=t.near_r.to_numpy(),agree=t.agree.to_numpy(),
                    displacement=t.dmax.to_numpy(),w_o=t.w_o.to_numpy(),w_r=t.w_r.to_numpy())
    attributes.update(group_columns(cache,"shape",["o_outside4","r_outside4","branch_on_far","mask_o_on_far"]))
    for cut in SET_CUTS:
        action=t.p_ctl.to_numpy()>cut
        flip=action^ctl
        count=np.bincount(pc[flip],minlength=len(f))
        mass=np.bincount(pc[flip],((t.n_r+t.n_o)*.5).to_numpy()[flip],len(f))
        frac=(mass/np.maximum((t.piece_rows*t.p_slope).to_numpy()[f],1)).astype(np.float32)
        cols=[np.full(len(f),cut,np.float32),count,frac,count/np.maximum(x.p_niv,1)]
        for v in attributes.values():
            cols.append(group_mean(pc,v,flip*t.rows.to_numpy()))
        results.append(np.column_stack([x,*cols]).astype(np.float32))
        exposures.append(frac)
        if train:
            labels.append(exact_piece_values(target,pc,f,action)-base)
    return t,pc,f,np.concatenate(results),np.array(exposures),np.array(labels)


def sets_oof(data,cache,seed):
    t,pc,f,x,expo,labels=set_table(data,cache)
    fold=assignment(t.iloc[f],seed)
    target=columns(data,["n_win","denom"]).iloc[f]
    val=(1./(target.n_win*np.maximum(target.denom,.5))).to_numpy()
    y=labels.ravel()
    allfold=np.tile(fold,len(SET_CUTS))
    w=(np.abs(labels)*val).ravel()
    pred=np.zeros(len(x),np.float32)
    for k in range(5):
        ids=np.flatnonzero(allfold==k)
        pred[ids]=small_predict(x,y>0,np.flatnonzero((allfold!=k) & (w>0) & np.isfinite(w)),ids,seed+k,w,
                                objective="binary",rounds=150,leaves=15)
    pred=pred.reshape(labels.shape)
    strength=(pred-.56)*np.sqrt(np.minimum(expo,1))
    best=strength.argmax(axis=0)
    use=strength[best,np.arange(len(f))]>0
    cuts=np.where(use,np.array(SET_CUTS)[best],.55)
    np.save(cache/f"sets_{seed}.npy",cuts[pc])
    return t.p_ctl.to_numpy()>cuts[pc]


if __name__=="__main__":
    which,stack,seed=sys.argv[1:4]
    data,cache,seed=DATA/stack,CACHE/stack,int(seed)
    if which=="sets":
        take=sets_oof(data,cache,seed)
        take_score(data,take,f"sets_{stack}_{seed}")
    elif which=="state":
        state_oof(data,cache,seed)
    print(memory_line(which+" done"),flush=True)
