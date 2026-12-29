from features import *


def branch_features(data,i,j,a,b):
    off=np.array(open_rows(data,"off")[i:j+1])
    lo,hi=int(off[0]),int(off[-1])
    starts=(off[:-1]-lo).astype(np.int32)
    ids=np.repeat(np.arange(j-i,dtype=np.int32),np.diff(off))
    y=np.array(open_rows(data,"r")[lo:hi])
    x=np.array(open_rows(data,"x")[lo:hi],dtype=np.float32)
    u=np.array(open_rows(data,"u8")[lo:hi])
    e=np.array(open_rows(data,"e")[lo:hi],dtype=np.float32)
    ol,oh,rl,rh=x.T
    o,r=(ol+oh)*.5,(rl+rh)*.5
    wo,wr=oh-ol,rh-rl
    inside=(y>=a[ids])&(y<=b[ids])
    diff=np.maximum(abs(ol-rl),abs(oh-rh))
    far=inside & (diff>3)
    ag,tk,nr,no,nn=u.T
    agi,tki=ag.astype(np.int16),tk.astype(np.int16)
    same=(ag>0)&(tk>0)&((nr==1)|(abs(agi-tki)<=1))
    competing=(nr>=2)&(ag>0)&(tk>0)&(abs(agi-tki)>1)
    z={}
    def avg(name,v,m=far):
        w=np.where(np.isfinite(v),m,0).astype(np.float32)
        den=np.add.reduceat(w,starts)
        num=np.add.reduceat(np.nan_to_num(v,nan=0).astype(np.float32)*w,starts)
        z[name]=np.divide(num,den,out=np.full(len(den),np.nan,np.float32),where=den>0)
        return z[name]
    def longest(name,m):
        idx=np.arange(len(m),dtype=np.int32)
        last=np.maximum.accumulate(np.where(~m,idx,-1))
        run=np.where(m,idx-np.maximum(starts[ids]-1,last),0)
        z[name]=np.maximum.reduceat(run,starts)/(b-a+1)
    peak=np.maximum.reduceat(np.where(far,diff,0),starts)
    most=far & (diff>=.7*peak[ids])
    avg("same_mask_run",same)
    avg("same_mask_run_peak",same,most)
    avg("supported_split",competing)
    avg("split_stronger_o",agi>tki+8,far&competing)
    avg("split_advantage",(tki-agi)/255.,far&competing)
    avg("only_R_mask", (ag==0)&(tk>0))
    avg("mask_gain_peak",(tki-agi)/255.,most)
    avg("far_only_r_near_same",nn>no,far&same)
    avg("far_only_o_near_split",no>nn,far&competing)
    longest("same_mask_persistence",far&same)
    longest("split_persistence",far&competing)
    longest("no_o_mask_persistence",far&(ag==0)&(tk>0))
    longest("o_alone_near_sequence",far&(no>nn))
    longest("r_alone_near_sequence",far&(nn>no))
    for k,(cl,width,embed,mask,other) in enumerate([(o,wo,e[:,0],ag,r),(r,wr,e[:,1],tk,o)]):
        tag="o_" if k==0 else "r_"
        prev=shift_in_interval(cl,-1,ids)
        nxt=shift_in_interval(cl,1,ids)
        p4=shift_in_interval(cl,-4,ids)
        n4=shift_in_interval(cl,4,ids)
        curve=abs(p4+n4-2*cl)/np.sqrt(1+((n4-p4)/8)**2)
        straight=(curve<.65)&np.isfinite(cl)
        avg(tag+"line4",straight,far&np.isfinite(p4+n4))
        longest(tag+"line4_run",inside&straight)
        avg(tag+"line_mask",mask/255.,far&straight)
        avg(tag+"lateral_error_4",curve)
        avg(tag+"line_interpolation_gain",abs(other-(p4+n4)*.5)-abs(cl-(p4+n4)*.5))
        avg(tag+"sharp_return",((cl-prev)*(nxt-cl)<-1)&(abs(nxt-prev)<abs(cl-prev)))
        longest(tag+"vertical_run",inside&(abs(nxt-cl)<.5)&(width<1.5))
        longest(tag+"horizontal_run",inside&(width>3))
        avg(tag+"motion_on_peak",abs(nxt-prev)*.5,most)
        em=avg(tag+"pad_identity",embed,~inside)
        avg(tag+"identity_above_pad",embed-em[ids])
        avg(tag+"identity_shift_peak",embed-em[ids],most)
        avg(tag+"identity_jump",abs(embed-shift_in_interval(embed,-1,ids)))
        avg(tag+"identity_on_split",embed,far&competing)
        avg(tag+"uncovered_on_split",~np.isfinite(embed),far&competing)
    err=[]
    for dy in (-8,-4,-2,0,2,4,8):
        shifted=shift_in_interval(r,dy,ids)
        d=np.minimum(abs(o-shifted),80)
        good=far & np.isfinite(d)
        s=np.add.reduceat(np.where(good,d,0),starts)
        n=np.add.reduceat(good.astype(np.float32),starts)
        baseline=np.add.reduceat(far.astype(np.float32),starts)
        err.append(np.where(n>=np.maximum(2,.64*baseline),s/np.maximum(n,1),np.inf))
    err=np.array(err)
    best=err.argmin(axis=0)
    ok=np.isfinite(err[3])
    with np.errstate(invalid="ignore"):
        z["best_y_offset"]=np.where(ok,np.array([-8,-4,-2,0,2,4,8])[best],np.nan)
        z["y_offset_improvement"]=np.where(ok,err[3]-err.min(axis=0),np.nan)
        z["aligned_error"]=np.where(ok,err.min(axis=0),np.nan)
    return z


def make_branches(data,cache):
    path,meta=cache/"branches.npy",cache/"branches.json"
    if meta.exists() and path.exists():
        return json.loads(meta.read_text())
    t=columns(data,["a","b"])
    a,b=t.a.to_numpy(),t.b.to_numpy()
    for i in range(0,len(t),4096):
        j=min(i+4096,len(t))
        z=branch_features(data,i,j,a[i:j],b[i:j])
        if i==0:
            names=list(z)
            create_array(path,(len(t),len(names)))
        write_part(path,i,j,np.column_stack(list(z.values())))
    meta.write_text(json.dumps(names),encoding="utf-8")
    print(memory_line(f"mask branches, {len(names)} columns"),flush=True)
    return names


if __name__=="__main__":
    make_branches(DATA/sys.argv[1],CACHE/sys.argv[1])
