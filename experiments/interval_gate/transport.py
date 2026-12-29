from cross import *
from physical import *
from scipy.sparse import csr_matrix,save_npz,load_npz


def row_correspondence(a,b,match,i0,i1,n1):
    ti,qual,_=match
    pi,y,idx=a["pi"],a["y"],a["ids"]
    o0,o1,r0,r1=a["x"].T
    target_diff=np.maximum(abs(o0-r0),abs(o1-r1))
    core=a["inside"]&(target_diff>3)
    volume=np.minimum(35,1+.5*(o1-o0+r1-r0))
    den=np.add.reduceat(np.where(core,volume,0),a["starts"])
    field=np.full((len(b["curves"]),1600),-1,np.int32)
    use=b["inside"]
    field[b["pi"][use],b["y"][use]]=b["ids"][use]+i1
    partner=ti[pi]
    sibling=field[partner,y]
    bo0,bo1,br0,br1=b["d"][:,partner,y]
    ok=core&(sibling>=0)&(qual[pi]>.25)&np.isfinite(bo0+br0)
    assert np.all(sibling[ok]<n1)
    def d(l,h,bl,bh):
        return .5*(abs(l-bl)+abs(h-bh))
    straight=.5*(d(o0,o1,bo0,bo1)+d(r0,r1,br0,br1))
    swapped=.5*(d(o0,o1,br0,br1)+d(r0,r1,bo0,bo1))
    sign=np.sign(swapped-straight)
    reliability=np.exp(-np.minimum(straight,swapped)/6)*np.tanh(abs(swapped-straight)/4)
    reliability*=np.minimum(1,qual[pi]/.75)
    weight=(sign*volume*reliability/np.maximum(den[idx],1))[ok]
    keys=(i0+idx[ok]).astype(np.int64)*n1+sibling[ok]
    key,inv=np.unique(keys,return_inverse=True)
    weights=np.bincount(inv,weight,len(key)).astype(np.float32)
    keep=abs(weights)>1.e-6
    return key[keep],weights[keep]


def make_transport(data1,cache1,data2,cache2):
    ds=[data1,data2]
    cs=[cache1,cache2]
    t=[columns(d,["id","curve","ya","a","b","x_ref","p_ctl"]) for d in ds]
    wins=[window_index(tab) for tab in t]
    keys=[k for k in wins[0] if k in wins[1]]
    kk=[[],[]]
    ww=[[],[]]
    for i in range(0,len(keys),48):
        maps=[{nm:open_rows(d,nm) for nm in ("off","r","x")} for d in ds]
        for key in keys[i:i+48]:
            obs=[window_arrays(tab,win[key],m) for tab,win,m in zip(t,wins,maps)]
            pm=pairing(*obs)
            for j in range(2):
                ids,w=row_correspondence(obs[j],obs[1-j],pm[j],wins[j][key][0],wins[1-j][key][0],len(t[1-j]))
                kk[j].append(ids)
                ww[j].append(w)
        del maps
    for j,c in enumerate(cs):
        ids=np.concatenate(kk[j])
        w=np.concatenate(ww[j])
        n,m=len(t[j]),len(t[1-j])
        mat=csr_matrix((w,(ids//m,ids%m)),shape=(n,m))
        save_npz(c/"transport.npz",mat)
    print(memory_line("transport correspondence"),flush=True)


def fuse(matrix,first,second):
    cov=np.asarray(abs(matrix).sum(axis=1)).ravel()
    assert cov.max()<1.0005
    one,two=np.tanh(.5*first),np.tanh(.5*second)
    out=(1-.5*cov)*one+.5*(matrix@two)
    return out.astype(np.float32)


if __name__=="__main__":
    if sys.argv[1]=="build":
        make_transport(DATA/"t14m",CACHE/"t14m",DATA/"t14n",CACHE/"t14n")
    else:
        stack,seed=sys.argv[1],int(sys.argv[2])
        other="t14n" if stack=="t14m" else "t14m"
        po=np.load(CACHE/stack/f"style_{stack}_{seed}.npy")
        ps=np.load(CACHE/other/f"style_{other}_{seed}.npy")
        pred=fuse(load_npz(CACHE/stack/"transport.npz"),po,ps)
        name=f"transport_{stack}_{seed}"
        np.save(CACHE/stack/(name+".npy"),pred)
        take_score(DATA/stack,pred>0,name)
