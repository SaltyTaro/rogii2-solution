from features import *

from scipy.optimize import linear_sum_assignment


def window_index(t):
    codes=encode(t,["id","ya"])
    f=first_in(codes)
    if np.any(codes[1:]<codes[:-1]):
        raise ValueError("intervals within each scoring window must be contiguous")
    return {(t.id.iat[i], int(t.ya.iat[i])):(i,j) for i,j in zip(f,np.r_[f[1:],len(t)])}


def window_arrays(t, bounds, maps):
    i,j=bounds
    off=maps["off"][i:j+1]
    start,end=int(off[0]),int(off[-1])
    iv=np.repeat(np.arange(j-i,dtype=np.int32),np.diff(off))
    y=maps["r"][start:end].astype(np.int32)
    x=maps["x"][start:end].astype(np.float32)
    x+=t.x_ref.to_numpy()[i:j][iv,None]
    curves,pc=np.unique(t.curve.to_numpy()[i:j],return_inverse=True)
    pi=pc[iv]
    shape=(len(curves),1600)
    dense=np.full((4,*shape),np.nan,np.float32)
    dense[:,pi,y]=x.T
    field=np.full(shape,np.nan,np.float32)
    inside=(y>=t.a.to_numpy()[i:j][iv]) & (y<=t.b.to_numpy()[i:j][iv])
    field[pi[inside],y[inside]]=t.p_ctl.to_numpy()[i:j][iv[inside]]
    yy=np.arange(1600)
    valid=np.isfinite(dense[0])
    left=np.maximum.accumulate(np.where(valid,yy,-10000),axis=1)
    right=np.minimum.accumulate(np.where(valid,yy,10000)[:,::-1],axis=1)[:,::-1]
    left_dist=yy-left
    right_dist=right-yy
    dist=np.minimum(left_dist,right_dist)
    gap=right-left
    weight=left_dist/np.maximum(gap,1)
    use=(dist<=8) | (gap<=56)
    lr=np.arange(len(curves))[:,None]
    ll=np.maximum(left,0)
    rr=np.minimum(right,1599)
    for k in range(4):
        v=dense[k]
        vl,vr=v[lr,ll],v[lr,rr]
        two=np.isfinite(vl+vr) & (gap<=56)
        fill=np.where(two,vl+(vr-vl)*weight,np.where(left_dist<right_dist,vl,vr))
        v[:]=np.where(np.isfinite(v),v,np.where(use,fill,np.nan))
    return dict(d=dense, dist=dist,field=field, curves=curves, pc=pc, ids=iv, pi=pi,y=y,x=x,inside=inside,
                starts=(off[:-1]-off[0]).astype(np.int32))


def pairing(one,two):
    def shape(w):
        d=w["d"]
        o=(d[0,:,::6]+d[1,:,::6])*.5
        r=(d[2,:,::6]+d[3,:,::6])*.5
        return o,r
    a,ar=shape(one)
    b,br=shape(two)
    quality=np.zeros((len(a),len(b)),np.float32)
    for j,(center,retrace) in enumerate(zip(a,ar)):
        oo=abs(center-b)
        rr=abs(retrace-br)
        ok=np.isfinite(oo)
        denom=ok.sum(1)
        good=np.fmin(oo,rr)
        metric=(.40*(oo<4)+.27*(oo<14)+.18*(good<5)+.15*(good<26))
        quality[j]=metric.sum(1)/(denom+3.)
    r,c=linear_sum_assignment(-quality)
    def matches(q,r,c):
        best=q.argmax(axis=1)
        chosen=best.copy()
        unique=q[r,c] >= np.maximum(.09,.70*q[r,best[r]])
        chosen[r[unique]]=c[unique]
        top=q[np.arange(len(q)),chosen]
        amb=q.copy()
        amb[np.arange(len(q)),chosen]=-1
        runner=np.maximum(amb.max(axis=1),0)
        return chosen,top,top-runner
    return matches(quality,r,c),matches(quality.T,c,r)


def cross_features(one,two,match):
    dense=two["d"]
    idx,qual,margin2=match
    pc,pi,y,x,starts=(one[k] for k in ("pc","pi","y","x","starts"))
    p=idx[pi]
    dist=two["dist"][p,y]
    so0,so1,sr0,sr1=dense[:,p,y]
    oo0,oo1,rr0,rr1=x.T
    interior=one["inside"]
    known = (qual[pi]>=.085) & np.isfinite(so0)
    core=np.maximum(abs(oo0-rr0),abs(oo1-rr1))>3
    good=interior & known
    features={"sibling_match":qual[pc],"sibling_match_margin":margin2[pc]}
    def avg(name,val,w=good):
        w=(np.isfinite(val)&w).astype(np.float32)
        den=np.add.reduceat(w,starts)
        num=np.add.reduceat(np.nan_to_num(val).astype(np.float32)*w,starts)
        features[name]=np.divide(num,den,out=np.full(len(den),np.nan,np.float32),where=den>0)
    avg("sibling_cover_direct",known & (dist==0),interior)
    avg("sibling_cover_estimated",known,interior)
    avg("sibling_interval",np.isfinite(two["field"][p,y]),good)
    avg("sibling_probability",two["field"][p,y],good & core)
    avg("sibling_anchor_gap",np.minimum(dist,100),good)
    avg("sibling_displacement",np.maximum(abs(so0-sr0),abs(so1-sr1)).clip(0,100),good)
    for tag,l,h in [("original",so0,so1),("retrace",sr0,sr1)]:
        do=np.maximum(abs(l-oo0),abs(h-oo1))
        dr=np.maximum(abs(l-rr0),abs(h-rr1))
        # Distances in the plane allow a steep stroke to match on a neighbouring row.
        dpo,dpr=np.full(len(y),256,np.float32),np.full(len(y),256,np.float32)
        for dy in (-4,-2,0,2,4):
            cy=np.clip(y+dy,0,1599)
            k=0 if tag=="original" else 2
            base_l,base_h=dense[k,p,cy],dense[k+1,p,cy]
            for px,out in [((oo0+oo1)*.5,dpo),((rr0+rr1)*.5,dpr)]:
                dx=np.maximum(np.maximum(base_l-px,px-base_h),0)
                np.fmin(out,dx*dx+dy*dy,out=out)
        dpo,dpr=np.sqrt(dpo),np.sqrt(dpr)
        mask=good & core
        for k,val in [("o_abs",np.minimum(do,80)),("r_abs",np.minimum(dr,80)),
                      ("o_exact",do<1.5),("r_exact",dr<1.5),
                      ("vote",((dr+1.5<do).astype(np.float32)-(do+1.5<dr))),
                      ("near_vote",((dpr<=4).astype(np.float32)-(dpo<=4))),
                      ("margin",np.minimum(do,35)-np.minimum(dr,35)),
                      ("plane_margin",dpo-dpr)]:
            avg("sibling_"+tag+"_"+k,val,mask)
        avg("sibling_"+tag+"_observed_vote", np.sign(do-dr), mask & (dist==0))
        avg("sibling_"+tag+"_inferred_vote", np.sign(do-dr), mask & (dist>0))
    return features


def build_cross(data1,cache1,data2,cache2=None):
    ds=[Path(data1),Path(data2)]
    caches=[cache1,cache2]
    for c in caches:
        if c is not None:
            c.mkdir(parents=True,exist_ok=True)
    tables=[columns(d,["id","ya","curve","a","b","x_ref","p_ctl"]) for d in ds]
    windows=[window_index(t) for t in tables]
    keys=sorted(set(windows[0]) | set(windows[1]),key=lambda k:(windows[0].get(k,(1<<40,0))[0],k))
    names=None
    for chunk in range(0,len(keys),48):
        maps=[{k:open_rows(d,k) for k in ("off","r","x")} for d in ds]
        # Feature names are established on the first shared window. Missing sibling windows get all NaN.
        for key in keys[chunk:chunk+48]:
            if key not in windows[0] or key not in windows[1]:
                continue
            obs=[window_arrays(t,w[key],m) for t,w,m in zip(tables,windows,maps)]
            pair=pairing(*obs)
            for j,c in enumerate(caches):
                if c is None:
                    continue
                feat=cross_features(obs[j],obs[1-j],pair[j])
                if names is None:
                    names=list(feat)
                    for tab,out in zip(tables,caches):
                        if out is not None:
                            create_array(out/"cross.npy",(len(tab),len(names)))
                i,end=windows[j][key]
                write_part(c/"cross.npy",i,end,np.column_stack([feat[n] for n in names]))
        del maps
    if names is None:
        raise ValueError("the two stack tables have no shared well/window")
    for j,c in enumerate(caches):
        if c is None:
            continue
        for key,(i,end) in windows[j].items():
            if key not in windows[1-j]:
                write_part(c/"cross.npy",i,end,np.nan)
        (c/"cross.json").write_text(json.dumps(names),encoding="utf-8")
    print(memory_line(f"sibling agreement, {len(keys)} windows, {len(names)} columns"),flush=True)


if __name__=="__main__":
    build_cross(DATA/"t14m",CACHE/"t14m",DATA/"t14n",CACHE/"t14n")
