from common import *

import json

BASE = """rows n_o n_r len_ratio agree agree_min taken miss_r dmax dmean w_o w_r near_o near_r pos piece_rows
piece_dis n_slots mode_id p_agree p_agree50 p_taken p_niv p_slope p_miss p_width p_near prev_gap next_gap
prev_rows next_rows prev_dmax next_dmax prev_agree next_agree prev_taken next_taken p_dmax p_rows_iv p_agree_iv
co_iv w_niv e_cov_o e_cov_r e_d_o e_d_r e_or e_dd p_e_std p_ctl""".split()


def open_rows(data, name):
    return np.load(Path(data) / ("rows_" + name + ".npy"), mmap_mode="r")


def create_array(path, shape, dtype=np.float32):
    m = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
    del m


def write_part(path, start, stop, values):
    m = np.load(path, mmap_mode="r+")
    m[start:stop] = values
    del m


def group_mean(pc, x, w=None):
    x = np.asarray(x, dtype=np.float32)
    valid = np.isfinite(x)
    wt = valid if w is None else np.where(valid, w, 0)
    return (np.bincount(pc, np.where(valid, x, 0) * wt) /
            np.maximum(1, np.bincount(pc, wt))).astype(np.float32)


def make_base(data, cache):
    path = cache / "base.npy"
    pf = pq.ParquetFile(Path(data) / "intervals.parquet")
    n = pf.metadata.num_rows
    create_array(path, (n, len(BASE)))
    offset = 0
    for batch in pf.iter_batches(batch_size=16384, columns=BASE, use_threads=False):
        b = batch.to_pandas(use_threads=False)
        write_part(path, offset, offset+len(b), b[BASE].to_numpy(dtype=np.float32))
        offset += len(b)
    assert offset == n
    return BASE


def make_context(data, cache):
    use = """id curve ya a b x_ref rows p_ctl agree near_o near_r mode_id n_slots piece_rows n_o n_r p_near
             p_width dmax w_o w_r e_dd piece_dis""".split()
    t = columns(data, use)
    pc, lane, window, well = (encode(t, k) for k in
                             (["id","curve","ya"],["id","curve"],["id","ya"],["id"]))
    n = len(t)
    cols = {}
    def put(name, v):
        cols[name] = np.asarray(v, dtype=np.float32)
    def agg(name, group, val, weights=None):
        put(name, group_mean(group, val, weights)[group])
    f = first_in(pc)
    a, b = t.a.to_numpy(), t.b.to_numpy()
    lp, rp = np.full(len(f), 1600, dtype=np.int32), np.zeros(len(f), np.int32)
    np.minimum.at(lp, pc, a)
    np.maximum.at(rp, pc, b)
    put("iv_y_in_span", ((a+b)*.5-lp[pc]) / np.maximum(rp[pc]-lp[pc],1))
    put("disagreement_span", rp[pc]-lp[pc]+1)
    for group, prefix in [(lane,"curve"),(well,"well")]:
        ya = t.ya.to_numpy()
        lo = np.full(group.max()+1, np.iinfo(np.int32).max, np.int32)
        hi = np.full(group.max()+1, np.iinfo(np.int32).min, np.int32)
        np.minimum.at(lo, group, ya)
        np.maximum.at(hi, group, ya)
        put(prefix+"_edge_windows",np.minimum(ya-lo[group],hi[group]-ya)/1600)
        put(prefix+"_span_windows",(hi[group]-lo[group])/1600+1)
    x = t.x_ref.to_numpy()
    mx = group_mean(pc,x,t.rows.to_numpy())
    put("piece_x_ref_delta",x-mx[pc])
    put("x_spread_piece",np.sqrt(group_mean(pc,(x-mx[pc])**2,t.rows.to_numpy()))[pc])
    put("x_position_window", x - group_mean(window,x)[window])
    p = t.p_ctl.to_numpy()
    for name, v in [("p",p),("p_strong",p>.8),("agree",t.agree),("contact_diff",t.near_o-t.near_r),
                    ("count_change",(t.n_r-t.n_o)/np.maximum(t.n_o+t.n_r,1)),("e_dd",t.e_dd),
                    ("wide_o",t.w_o>2),("wide_r",t.w_r>2)]:
        agg("piece_mean_"+name, pc, v, t.rows.to_numpy())
    for name, v in [("p",p),("agree",t.agree),("dis",t.piece_dis),("near",t.p_near)]:
        agg("curve_mean_"+name, lane, v)
    for group,prefix in [(window,"window"),(well,"well")]:
        agg(prefix+"_mean_p",group,p)
        agg(prefix+"_mean_dis",group,t.piece_dis)
    put("interval_dn_visible", t.n_r-t.n_o)
    put("points_per_row_o", t.n_o/t.rows)
    put("points_per_row_r", t.n_r/t.rows)
    path = cache / "context.npy"
    create_array(path, (n,len(cols)))
    for start in range(0,n,32768):
        stop=min(start+32768,n)
        write_part(path,start,stop,np.column_stack([v[start:stop] for v in cols.values()]))
    return list(cols)


def shift_in_interval(v, offset, ids):
    z = np.roll(v, -offset)
    ok = ids == np.roll(ids, -offset)
    if offset > 0:
        ok[-offset:] = False
    elif offset < 0:
        ok[:-offset] = False
    return np.where(ok,z,np.nan)


def row_features(data, low, high, a, b):
    offsets = np.array(open_rows(data,"off")[low:high+1])
    lo, hi = int(offsets[0]), int(offsets[-1])
    starts = (offsets[:-1]-lo).astype(np.int32)
    ids = np.repeat(np.arange(high-low,dtype=np.int32), np.diff(offsets))
    y = np.array(open_rows(data,"r")[lo:hi])
    x = np.array(open_rows(data,"x")[lo:hi], dtype=np.float32)
    u = np.array(open_rows(data,"u8")[lo:hi])
    e = np.array(open_rows(data,"e")[lo:hi], dtype=np.float32)
    o0,o1,r0,r1 = x.T
    o, r = (o0+o1)*.5, (r0+r1)*.5
    wo,wr = o1-o0,r1-r0
    ag,tk = u[:,0]/np.float32(255),u[:,1]/np.float32(255)
    nr,no,nn = u[:,2:].T
    interior = (y>=a[ids]) & (y<=b[ids])
    pad = ~interior
    mid = (y - a[ids]) / np.maximum(b[ids]-a[ids],1)
    diff = np.maximum(abs(o0-r0),abs(o1-r1))
    both = np.isfinite(diff)
    far = both & interior & (diff>4)
    features = {}

    def avg(key,val,w=interior):
        good = np.isfinite(val)
        weight = np.where(good,w,0).astype(np.float32)
        den = np.add.reduceat(weight,starts)
        num = np.add.reduceat(np.where(good,val,0).astype(np.float32)*weight,starts)
        features[key] = np.divide(num,den,out=np.full(len(den),np.nan,np.float32),where=den>0)

    def peak(key,val,w=interior):
        features[key] = np.maximum.reduceat(np.where(w & np.isfinite(val),val,-1),starts)

    avg("large_disagreement_share",diff>8,interior & both)
    avg("consistent_side",np.sign(r-o),far)
    avg("sign_switch",np.sign(r-o)!=np.sign(shift_in_interval(r-o,-1,ids)),far)
    avg("displacement_skew",abs(r-o)*np.where(mid>.5,1,-1),far)
    avg("mask_o_on_far",ag,far)
    avg("mask_r_on_far",tk,far)
    avg("mask_o_dark_on_far",ag<.15,far)
    avg("several_branches",nr>=2)
    avg("branch_on_far",nr>=2,far)
    avg("supported_alternative",ag>.6,far & (nr>=2))
    avg("unique_run_no_o",ag<.3,far & (nr==1))
    avg("only_o_near_on_far",(no==1)&(nn==0),far)
    avg("only_r_near_on_far",(nn==1)&(no==0),far)
    avg("both_near_on_far",(nn==1)&(no==1),far)
    avg("padding_branch",nr>=2,pad)
    avg("padding_mask_o",ag,pad)
    avg("padding_mask_r",tk,pad)
    avg("padding_near",no,pad)
    avg("embed_diff_far",e[:,0]-e[:,1],far)
    avg("embed_win_o_far",e[:,0]<e[:,1],far & np.isfinite(e).all(axis=1))
    avg("center_embed_diff",e[:,0]-e[:,1],far & (mid>.25) & (mid<.75))
    for tag,cl,lowx,highx,width,other_lo,other_hi,agreement,near in [
            ("o",o,o0,o1,wo,r0,r1,ag,no),("r",r,r0,r1,wr,o0,o1,tk,nn)]:
        old = shift_in_interval(cl,-1,ids)
        new = shift_in_interval(cl,1,ids)
        dx0,dx1 = cl-old,new-cl
        avg(tag+"_turns", (dx0*dx1 < -.5),interior & np.isfinite(old+new+cl))
        avg(tag+"_angle_change", abs(np.arctan(dx1)-np.arctan(dx0)))
        avg(tag+"_bend4", abs(cl-(shift_in_interval(cl,-4,ids)+shift_in_interval(cl,4,ids))*.5))
        avg(tag+"_motion", abs(dx0))
        peak(tag+"_max_width", width)
        avg(tag+"_horizontal_mass", width>3,interior*np.nan_to_num(width+1))
        avg(tag+"_padding_motion",abs(dx0),pad)
        avg(tag+"_padding_bend",abs(dx1-dx0),pad)
        avg(tag+"_break", np.maximum(abs(dx0)-(width+shift_in_interval(width,-1,ids))*.5,0)>6,
            interior & np.isfinite(dx0))
        left = np.where(np.isfinite(cl) & (y<=a[ids]),y,-4000)
        right = np.where(np.isfinite(cl) & (y>=b[ids]),y,4000)
        # Outer observed endpoints give the chord through both flanks of the disagreement.
        ii = np.arange(len(y),dtype=np.int32)
        il = np.minimum.reduceat(np.where(left>-4000,ii,len(y)),starts)
        ir = np.maximum.reduceat(np.where(right<4000,ii,-1),starts)
        good = (il<len(y)) & (ir>=0)
        il,ir = np.minimum(il,len(y)-1),np.maximum(ir,0)
        chord = cl[il][ids] + (y-y[il][ids])*(cl[ir]-cl[il])[ids] / np.maximum(y[ir]-y[il],1)[ids]
        avg(tag+"_chord_error",abs(cl-chord),interior & good[ids])
        # Sample the centre and two horizontal endpoints. Nearby rows can be within the metric's 4-px disk.
        pts = (lowx,cl,highx)
        d2 = [np.full(len(y), 1600, np.float32) for _ in pts]
        for dy in range(-4,5):
            l,h = shift_in_interval(other_lo,dy,ids), shift_in_interval(other_hi,dy,ids)
            for j,px in enumerate(pts):
                dx = np.maximum(np.maximum(l-px,px-h),0)
                np.fmin(d2[j],dx*dx+dy*dy,out=d2[j])
        outside = ((d2[0]>16).astype(np.float32) + 2*(d2[1]>16).astype(np.float32) + (d2[2]>16))*.25
        mass = np.where(interior & np.isfinite(width),1+np.nan_to_num(width),0)
        avg(tag+"_outside4",outside,mass)
        avg(tag+"_outside4_y",outside,interior & np.isfinite(width))
        avg(tag+"_outside4_mask",agreement,mass*outside)
        avg(tag+"_outside4_near",near,mass*outside)
        avg(tag+"_outside4_multi",nr>=2,mass*outside)
        avg(tag+"_outside4_identity",e[:,0 if tag=="o" else 1],mass*outside)
        avg(tag+"_distance",np.sqrt(d2[1]),mass)
        peak(tag+"_peak_distance",np.sqrt(d2[1]),interior & np.isfinite(cl))
    return features


def make_shape(data, cache):
    t=columns(data, ["a","b","iv"])
    assert np.array_equal(t.iv.to_numpy(),np.arange(len(t)))
    a,b=t.a.to_numpy(),t.b.to_numpy()
    path=cache/"shape.npy"
    for low in range(0,len(t),4096):
        high=min(low+4096,len(t))
        features=row_features(data,low,high,a[low:high],b[low:high])
        if low==0:
            names=list(features)
            create_array(path,(len(t),len(names)))
        write_part(path,low,high,np.column_stack(list(features.values())))
    return names


def ensure_group(data, cache, group):
    cache.mkdir(parents=True,exist_ok=True)
    meta=cache/(group+".json")
    if meta.exists() and (cache/(group+".npy")).exists():
        return json.loads(meta.read_text())
    fn={"base":make_base,"context":make_context,"shape":make_shape}
    names=fn[group](data,cache)
    meta.write_text(json.dumps(names),encoding="utf-8")
    print(memory_line(f"{Path(data).name} {group} ({len(names)} columns)"),flush=True)
    return names


if __name__=="__main__":
    for group in sys.argv[2:] or ["base","context","shape"]:
        ensure_group(DATA/sys.argv[1],CACHE/sys.argv[1],group)
