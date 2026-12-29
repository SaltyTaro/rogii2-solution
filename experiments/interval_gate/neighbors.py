from cross import *


def smooth_depth(v,width):
    cum=np.concatenate([np.zeros((len(v),1),np.float32),np.cumsum(v,axis=1,dtype=np.float32)],axis=1)
    y=np.arange(v.shape[1])
    a,b=np.maximum(0,y-width),np.minimum(len(y),y+width+1)
    return (cum[:,b]-cum[:,a])/(b-a).astype(np.float32)


def ownership(obs):
    dense=obs["d"]
    o=(dense[0]+dense[1])*.5
    r=(dense[2]+dense[3])*.5
    width_o=dense[1]-dense[0]
    width_r=dense[3]-dense[2]
    field=obs["field"]
    pi,y,pc=obs["pi"],obs["y"],obs["pc"]
    interior=obs["inside"]
    starts=obs["starts"]
    px=obs["x"]
    far=interior & (np.maximum(abs(px[:,0]-px[:,2]),abs(px[:,1]-px[:,3]))>3)
    rows_out={}
    nm=["observed","known","o_old","r_old","o_new","r_new","o_decided","r_decided",
        "o_stable","r_stable","o_run12","r_run12","o_run40","r_run40","o_cross",
        "r_cross","same_rival","old_partner_prefers_r","new_partner_prefers_r",
        "o_partner_gate","r_partner_gate","o_contact_both","r_contact_both"]
    for key in nm:
        rows_out[key]=np.full(len(y),np.nan,np.float32)
    for j in range(len(o)):
        others=np.flatnonzero(np.arange(len(o))!=j)
        if not len(others):
            continue
        oo,rr=o[others],r[others]
        vo,vr=width_o[others],width_r[others]
        dec=field[others]>.55
        known=np.isfinite(oo)
        stable=abs(oo-rr)<3
        def contact(center,width,other,vother):
            gap=abs(center-other)
            d=np.maximum(.35*gap,gap-.5*(width+vother))
            return np.where(np.isfinite(d),np.exp(-np.minimum(d,80)/4),0).astype(np.float32)
        oo_o=contact(o[j],width_o[j],oo,vo)
        rr_o=contact(r[j],width_r[j],oo,vo)
        oo_r=contact(o[j],width_o[j],rr,vr)
        rr_r=contact(r[j],width_r[j],rr,vr)
        co=np.where(dec,oo_r,oo_o)
        cr=np.where(dec,rr_r,rr_o)
        co12,cr12=smooth_depth(co,6),smooth_depth(cr,6)
        co40,cr40=smooth_depth(co,20),smooth_depth(cr,20)
        best_o=(co+.6*co12+.4*co40).argmax(axis=0)
        best_r=(cr+.6*cr12+.4*cr40).argmax(axis=0)
        yy=np.arange(1600)
        co_best,cr_best=co[best_o,yy],cr[best_r,yy]
        observed=(obs["dist"][others]==0).any(axis=0)
        any_known=known.any(axis=0)
        gate=field[others]
        result=[observed,any_known,oo_o.max(0),rr_o.max(0),oo_r.max(0),rr_r.max(0),co_best,cr_best,
                (co*stable).max(0),(cr*stable).max(0),co12[best_o,yy],cr12[best_r,yy],co40[best_o,yy],
                cr40[best_r,yy],co_best-co40[best_o,yy],cr_best-cr40[best_r,yy],
                (best_o==best_r)&(co_best>.15)&(cr_best>.15),cr[best_o,yy]-co_best,cr_best-co[best_r,yy],
                gate[best_o,yy],gate[best_r,yy],(oo_o*oo_r).max(0),(rr_o*rr_r).max(0)]
        loc=pi==j
        for k,val in zip(nm,result):
            rows_out[k][loc]=val[y[loc]]
    features={}
    def avg(name,v,w):
        weight=np.isfinite(v)&w
        den=np.add.reduceat(weight.astype(np.float32),starts)
        num=np.add.reduceat(np.where(weight,v,0),starts)
        features[name]=np.divide(num,den,out=np.full(len(pc),np.nan,np.float32),where=den>0)
    for key,v in rows_out.items():
        avg("neighbour_"+key,v,far if key in ("observed","known") else far & (rows_out["known"]>0))
    for key in ("decided","stable","run12","run40","contact_both"):
        diff=rows_out["o_"+key]-rows_out["r_"+key]
        avg("neighbour_difference_"+key,diff,far & (rows_out["known"]>0))
    return features


def make_neighbors(data,cache):
    path=cache/"neighbors.npy"
    names_file=cache/"neighbors.json"
    if path.exists() and names_file.exists():
        return json.loads(names_file.read_text())
    t=columns(data,["id","ya","curve","a","b","x_ref","p_ctl"])
    windows=list(window_index(t).values())
    for start in range(0,len(windows),48):
        maps={k:open_rows(data,k) for k in ("off","r","x")}
        for i,j in windows[start:start+48]:
            obs=window_arrays(t,(i,j),maps)
            feat=ownership(obs)
            if start==0 and i==windows[0][0]:
                names=list(feat)
                create_array(path,(len(t),len(names)))
            write_part(path,i,j,np.column_stack([feat[n] for n in names]))
        del maps
    names_file.write_text(json.dumps(names),encoding="utf-8")
    print(memory_line(f"neighbour ownership, {len(names)} columns"),flush=True)
    return names


if __name__=="__main__":
    make_neighbors(DATA/sys.argv[1],CACHE/sys.argv[1])
