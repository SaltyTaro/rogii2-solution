from features import *

import argparse
import gc
import time
import lightgbm as lgb
from sklearn.model_selection import GroupKFold


def feature_layout(cache, groups):
    return [(cache / (g+".npy"),json.loads((cache/(g+".json")).read_text())) for g in groups]


def gather(layout, idx):
    # Limit each mapping lifetime even for the 5.3M-interval apply table.
    idx = np.asarray(idx)
    assert len(idx) == 0 or np.all(idx[1:] >= idx[:-1])
    out=np.empty((len(idx),sum(len(names) for _,names in layout)),np.float32)
    col=0
    for path,names in layout:
        available=json.loads(path.with_suffix(".json").read_text())
        subset=None if names==available else [available.index(nm) for nm in names]
        for j in range(0,len(idx),32768):
            k=min(j+32768,len(idx))
            m=np.load(path,mmap_mode="r")
            batch=m[idx[j:k]]
            out[j:k,col:col+len(names)]=batch if subset is None else batch[:,subset]
            del m
        col+=len(names)
    return out


def assignment(t, seed):
    codes, names = pd.factorize(t.id,sort=True)
    folds = np.full(len(names),-1,np.int8)
    for k,(_,val) in enumerate(GroupKFold(5,shuffle=True,random_state=seed).split(names,groups=names)):
        folds[val]=k
    assert folds.min()==0 and folds.max()==4
    return folds[codes]


def raw_gain(t):
    if "h0" not in t:
        return t.gain.to_numpy().copy()
    def f(h,n,g,ng):
        with np.errstate(divide="ignore",invalid="ignore"):
            return np.nan_to_num(2*h*g/(h*ng+g*n))
    # float64 preserves the tiny increments from changing a correctly traced piece's length.
    h,n,g,ng,dh,dn,dg=[t[c].to_numpy().astype(np.float64) for c in ("h0","n0","g0","ng","dh","dn","dg")]
    delta=t.gain.to_numpy().copy()
    free=t.paired.to_numpy()==2
    delta[free]=(f(h+dh,n+dn,g+dg,ng)-f(h,n,g,ng))[free]
    return delta


def sample_training(valid, importance, rng, limit=430000):
    indices=np.flatnonzero(valid & np.isfinite(importance) & (importance>0))
    w=importance[indices]
    if len(indices)<=limit:
        return indices,w
    scale=np.sqrt(w / np.mean(w))
    lo,hi=0.,1000.
    for _ in range(32):
        mid=.5*(lo+hi)
        if np.minimum(1.,mid*scale).sum()>limit:
            hi=mid
        else:
            lo=mid
    prob=np.minimum(1.,hi*scale)
    keep=rng.random(len(indices))<prob
    return indices[keep],w[keep]/prob[keep]


def margin(p):
    p=np.clip(p,1e-5,1-1e-5)
    return np.log(p/(1-p))


def prior(t):
    return (.85*(margin(t.p_ctl.to_numpy())-margin(.55))).astype(np.float32)


def train_booster(layout, train_rows, labels, weights, initial, seed, objective="binary", rounds=285, leaves=47):
    X=gather(layout,train_rows)
    w=weights.astype(np.float64,copy=False)
    # Cap only the largest importance weights. This bounds a single thin window's influence on a split.
    w=np.minimum(w,np.quantile(w,.9985))
    w/=w.mean()
    params=dict(objective=objective,metric="None",num_threads=THREADS,verbosity=-1,deterministic=True,
                force_col_wise=True,max_bin=79,num_leaves=leaves,min_data_in_leaf=115,
                learning_rate=.046,lambda_l2=8.,feature_fraction=.82,bagging_fraction=.85,
                bagging_freq=1,histogram_pool_size=160,seed=seed,feature_fraction_seed=seed,
                bagging_seed=seed,data_random_seed=seed,boost_from_average=(initial is None))
    ds=lgb.Dataset(X,label=labels[train_rows],weight=w,init_score=None if initial is None else initial[train_rows],
                   feature_name=[nm for _,names in layout for nm in names],params=params,free_raw_data=True)
    ds.construct()
    del X
    model=lgb.train(params,ds,num_boost_round=rounds)
    model.free_dataset()
    del ds
    return model


def predict_rows(model,layout,rows,raw=True):
    out=np.empty(len(rows),np.float32)
    for j in range(0,len(rows),24576):
        k=min(j+24576,len(rows))
        out[j:k]=model.predict(gather(layout,rows[j:k]),raw_score=raw,num_threads=THREADS)
    return out


def load_training(data):
    return columns(data,"id curve ya p_ctl gain paired n_win denom h0 n0 g0 ng dh dn dg".split())


def sign_predictions(train, layout, seed, apply=None, apply_layout=None):
    t=load_training(train)
    delta=raw_gain(t)
    cls=t.paired.to_numpy()
    importance=np.abs(delta)/(t.n_win.to_numpy()*np.maximum(t.denom.to_numpy(),.5))
    importance*=np.select([cls==1,cls==2,cls==-1],[1.,1.,.25],default=0.)
    initial=prior(t)
    folds=assignment(t,seed) if apply is None else np.full(len(t),-1,np.int8)
    test=t if apply is None else columns(apply,["p_ctl"])
    pred=np.empty(len(test),np.float32)
    imps=[]
    names=[nm for _,ns in layout for nm in ns]
    for fold in (range(5) if apply is None else [0]):
        start=time.perf_counter()
        tr,w=sample_training(folds!=fold,importance,np.random.default_rng(seed+1009*fold))
        model=train_booster(layout,tr,delta>0,w,initial,seed+fold)
        indices=np.flatnonzero(folds==fold) if apply is None else np.arange(len(test),dtype=np.int32)
        correction=predict_rows(model,layout if apply is None else apply_layout,indices)
        p0=initial[indices] if apply is None else prior(test)
        pred[indices]=p0+.90*correction
        imps.append(model.feature_importance("gain"))
        del model
        gc.collect()
        print(memory_line(f"fold {fold}, train {len(tr)}, predict {len(indices)}, {time.perf_counter()-start:.1f}s"),
              flush=True)
    return pred,pd.Series(np.mean(imps,axis=0),index=names)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stack")
    p.add_argument("recipe",choices=["shape","cross"])
    p.add_argument("--seed",type=int,default=73)
    a=p.parse_args()
    data=DATA/a.stack
    cache=CACHE/a.stack
    groups=["base","context","shape"]+(["cross"] if a.recipe=="cross" else [])
    for group in groups:
        if group!="cross":
            ensure_group(data,cache,group)
    pred,imp=sign_predictions(data,feature_layout(cache,groups),a.seed)
    name=f"{a.recipe}_{a.stack}_{a.seed}"
    np.save(cache/(name+".npy"),pred)
    TABLES.mkdir(exist_ok=True)
    imp.sort_values(ascending=False).rename("gain").to_csv(TABLES/(name+"_features.csv"))
    take_score(data,pred>0,name)
