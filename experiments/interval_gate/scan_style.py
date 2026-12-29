from features import *
from scipy.ndimage import uniform_filter1d
from scipy.fft import rfft,rfftfreq


def style_batch(data,start,stop,t,ii,pc,lane,ymap):
    off=np.array(open_rows(data,"off")[start:stop+1])
    z=np.repeat(np.arange(stop-start,dtype=np.int32),np.diff(off))
    lo,hi=int(off[0]),int(off[-1])
    y=np.array(open_rows(data,"r")[lo:hi])
    x=np.array(open_rows(data,"x")[lo:hi],dtype=np.float32)
    u=np.array(open_rows(data,"u8")[lo:hi])
    e=np.array(open_rows(data,"e")[lo:hi],dtype=np.float32)
    ix=ii+z
    ol,oh,rl,rh=x.T
    o,r=(ol+oh)*.5,(rl+rh)*.5
    rows=(y>=t.a.to_numpy()[ix])&(y<=t.b.to_numpy()[ix])
    dif=np.maximum(abs(ol-rl),abs(oh-rh))
    ref=(~rows)&(dif<3)&(u[:,0]>0)
    yy=ymap[ix]+y
    source=[]
    for k,(cl,w) in enumerate([(o,oh-ol),(r,rh-rl)]):
        prev=shift_in_interval(cl,-1,z)
        nxt=shift_in_interval(cl,1,z)
        dx=nxt-prev
        speed=np.digitize(abs(dx)*.5,[.35,1.5,4.,10.]).astype(np.int32)
        curv=abs(nxt+prev-2*cl)/np.sqrt(1+(dx*.5)**2)
        shape=speed*3+np.digitize(curv,[.35,1.5]).astype(np.int32)
        shape=np.where(np.isfinite(curv),shape,15)
        en=e[:,k]/np.maximum(t.p_e_std.to_numpy()[ix],.04)
        ident=np.where(np.isfinite(en),np.digitize(en,[.4,.8,1.2,1.8]),5).astype(np.int32)
        center=np.rint(np.nan_to_num(cl)+t.x_ref.to_numpy()[ix]).astype(np.int32)
        source.append((shape,ident,center,(abs(dx)<2.5)&(w<1.5)&rows, w>3, np.isfinite(cl)))
    return dict(starts=(off[:-1]-lo).astype(np.int32),pc=pc[ix],lane=lane[ix],inside=rows,far=rows&(dif>3),
                ref=ref,y=yy,source=source)


def grid_period(wide,coverage):
    rate=wide/(coverage+1.)
    residual=(rate-uniform_filter1d(rate,size=101,mode="nearest"))*np.sqrt(np.minimum(coverage,10))
    spectrum=rfft(residual,workers=1)
    freqs=rfftfreq(len(residual))
    ok=(freqs>=1/120)&(freqs<=1/10)
    ids=np.flatnonzero(ok)
    if not len(ids) or np.max(abs(spectrum[ids]))==0:
        return np.zeros(len(wide),np.float32),0.
    j=ids[np.argmax(abs(spectrum[ids]))]
    phase=np.cos(2*np.pi*freqs[j]*np.arange(len(wide))+np.angle(spectrum[j])).astype(np.float32)
    strength=abs(spectrum[j])/np.maximum(abs(residual).sum(),1.)
    return phase,float(strength)


def style_well(data,t,start,stop):
    tw=t.iloc[start:stop].reset_index(drop=True)
    pc=encode(tw,["curve","ya"])
    lane=encode(tw,["curve"])
    lo_x=int(np.floor(tw.x_ref.min()))-1024
    nx=min(65536,int(np.ceil(tw.x_ref.max()))-lo_x+1025)
    # Extremely long gaps have no observed coordinates. Windows on both sides still retain their local grid phase.
    wins=np.unique(tw.ya.to_numpy())
    positions=np.r_[0,np.cumsum(np.minimum(np.diff(wins),6400))]
    ymap=positions[np.searchsorted(wins,tw.ya.to_numpy())]
    ny=int(ymap.max())+1600
    npcs,nlanes=int(pc.max())+1,int(lane.max())+1
    # Use sparse per-lane x histograms when a very wide scan also has many lanes.
    from scipy.sparse import csr_matrix
    sparse=(nlanes*nx)>7_000_000
    xhist=[csr_matrix((nlanes,nx),dtype=np.float32) if sparse else np.zeros((nlanes,nx),np.float32) for _ in range(2)]
    hist_pc=[np.zeros((npcs,n),np.float32) for n in (16,6,16,6)]
    hist_lane=[np.zeros((nlanes,n),np.float32) for n in (16,6,16,6)]
    wide_y=np.zeros((2,ny),np.float32)
    coverage=np.zeros(ny,np.float32)
    ranges=list(range(0,len(tw),2048))
    for i in ranges:
        j=min(i+2048,len(tw))
        q=style_batch(data,start+i,start+j,tw,i,pc,lane,ymap)
        ref,pg,lg,yy=q["ref"],q["pc"],q["lane"],q["y"]
        coverage+=np.bincount(yy[q["inside"]],minlength=ny).astype(np.float32)
        for k,(sh,em,xx,vert,wide,ok) in enumerate(q["source"]):
            for h,cat in enumerate((sh,em)):
                s=2*k+h
                np.add.at(hist_pc[s],(pg[ref],cat[ref]),1)
                np.add.at(hist_lane[s],(lg[ref],cat[ref]),1)
            xx=np.clip(xx-lo_x,0,nx-1)
            if sparse:
                xhist[k]=xhist[k]+csr_matrix((np.ones(vert.sum(),np.float32),(lg[vert],xx[vert])),shape=(nlanes,nx))
            else:
                np.add.at(xhist[k],(lg[vert],xx[vert]),1)
            m=q["inside"]&wide
            wide_y[k]+=np.bincount(yy[m],minlength=ny).astype(np.float32)
    lane_of=lane[first_in(pc)]
    likelihood=[]
    for h1,h2 in zip(hist_pc,hist_lane):
        well=h2.sum(axis=0)+1
        l=(h2+50*well/well.sum())/(h2.sum(1,keepdims=True)+50)
        p=(h1+32*l[lane_of])/(h1.sum(1,keepdims=True)+32)
        likelihood.append((-np.log(p),-np.log(l)))
    whole_x=[np.asarray(h.sum(axis=0)).ravel() for h in xhist]
    sharp_x=[np.log((uniform_filter1d(h,3)+.8)/(uniform_filter1d(h,39)+.8)) for h in whole_x]
    phase,strength=grid_period(wide_y[1]+wide_y[0],coverage)
    result={}
    for i in ranges:
        j=min(i+2048,len(tw))
        q=style_batch(data,start+i,start+j,tw,i,pc,lane,ymap)
        pg,lg,yy=q["pc"],q["lane"],q["y"]
        z={}
        def avg(name,v,m):
            weight=(m&np.isfinite(v)).astype(np.float32)
            den=np.add.reduceat(weight,q["starts"])
            num=np.add.reduceat(np.nan_to_num(v).astype(np.float32)*weight,q["starts"])
            z[name]=np.divide(num,den,out=np.full(len(den),np.nan,np.float32),where=den>0)
        for k,(sh,em,xx,vert,wide,ok) in enumerate(q["source"]):
            tag="style_"+("o_" if k==0 else "r_")
            for h,(name,cat) in enumerate([("motion",sh),("embedding",em)]):
                pp,lp=likelihood[2*k+h]
                avg(tag+"piece_"+name,pp[pg,cat],q["far"]&ok)
                avg(tag+"lane_"+name,lp[lg,cat],q["far"]&ok)
            xx=np.clip(xx-lo_x,0,nx-1)
            avg(tag+"column_peak",sharp_x[k][xx],q["far"]&ok)
            own=np.asarray(xhist[k][lg,xx]).ravel()
            other=np.maximum(0,whole_x[k][xx]-own)
            avg(tag+"other_lane_column",np.log1p(other)-np.log1p(own),q["far"]&vert)
            num=np.maximum(0,wide_y[k][yy]-wide.astype(np.float32))
            den=np.maximum(1,coverage[yy]-1)
            avg(tag+"other_curves_horizontal",num/den,q["far"]&wide)
            avg(tag+"other_horizontal_count",np.log1p(num),q["far"]&wide)
            avg(tag+"grid_phase",phase[yy]*strength,q["far"]&wide)
        for k in ("piece_motion","piece_embedding","lane_motion","lane_embedding","column_peak",
                  "other_lane_column","other_curves_horizontal","grid_phase"):
            z["style_delta_"+k]=z["style_o_"+k]-z["style_r_"+k]
        z["grid_period_strength"]=np.full(j-i,strength,np.float32)
        for nm,v in z.items():
            if nm not in result:
                result[nm]=np.empty(len(tw),np.float32)
            result[nm][i:j]=v
    return result


def make_style(data,cache):
    path,meta=cache/"style.npy",cache/"style.json"
    if meta.exists() and path.exists():
        return json.loads(meta.read_text())
    t=columns(data,["id","curve","ya","a","b","x_ref","p_e_std"])
    well=encode(t,["id"])
    if np.any(well[1:]<well[:-1]):
        raise ValueError("a well must be contiguous in the interval table")
    f=first_in(well)
    for i,j in zip(f,np.r_[f[1:],len(t)]):
        z=style_well(data,t,i,j)
        if i==0:
            names=list(z)
            create_array(path,(len(t),len(names)))
        write_part(path,i,j,np.column_stack([z[nm] for nm in names]))
    meta.write_text(json.dumps(names),encoding="utf-8")
    print(memory_line(f"curve and scan reference, {len(names)} columns"),flush=True)
    return names


if __name__=="__main__":
    make_style(DATA/sys.argv[1],CACHE/sys.argv[1])
