"""Curve linking v0: a binary curve-pixel map -> curves (polylines with null gaps).

Well-log curves are (almost) functions of depth: one x per row. So we work on horizontal runs of foreground
pixels. Runs in consecutive rows that touch (8-connectivity) are linked. Chains of 1:1 links are segments.
Merges and splits (crossings, touching curves) end segments. Segments are then joined greedily, the bottom
end of one to the top end of another, by predicted position (x + slope * dy), across gaps and junctions.

Everything heavy is numba, because maps reach 280k x 1.7k pixels and a few million runs.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def find_runs(B):
    """B uint8/bool (H, W) -> ry, rs, re (re exclusive), row_ptr (H+1), in row-major order."""
    H, W = B.shape
    n = 0
    for y in range(H):
        prev = False
        for x in range(W):
            v = B[y, x] != 0
            if v and not prev:
                n += 1
            prev = v
    ry = np.empty(n, np.int32)
    rs = np.empty(n, np.int32)
    re = np.empty(n, np.int32)
    ptr = np.zeros(H + 1, np.int64)
    k = 0
    for y in range(H):
        ptr[y] = k
        x = 0
        while x < W:
            if B[y, x] != 0:
                s = x
                while x < W and B[y, x] != 0:
                    x += 1
                ry[k], rs[k], re[k] = y, s, x
                k += 1
            else:
                x += 1
    ptr[H] = k
    return ry, rs, re, ptr


@njit(cache=True)
def link_runs(rs, re, ptr):
    """Edges between touching runs of consecutive rows (8-connectivity) -> nsucc, npred, one succ, one pred."""
    n = len(rs)
    H = len(ptr) - 1
    nsucc = np.zeros(n, np.int32)
    npred = np.zeros(n, np.int32)
    succ = np.full(n, -1, np.int64)
    pred = np.full(n, -1, np.int64)
    for y in range(H - 1):
        i, i1 = ptr[y], ptr[y + 1]
        j, j1 = ptr[y + 1], ptr[y + 2]
        while i < i1 and j < j1:
            if rs[j] <= re[i] and rs[i] <= re[j]:
                nsucc[i] += 1
                npred[j] += 1
                succ[i] = j
                pred[j] = i
            if re[i] < re[j]:
                i += 1
            else:
                j += 1
    return nsucc, npred, succ, pred


@njit(cache=True)
def build_segments(nsucc, npred, succ, pred):
    """Chains of 1:1 links -> order (run indices, segment by segment) and seg_ptr."""
    n = len(nsucc)
    nxt = np.full(n, -1, np.int64)
    has_prev = np.zeros(n, np.bool_)
    for r in range(n):
        if nsucc[r] == 1 and npred[succ[r]] == 1:
            nxt[r] = succ[r]
            has_prev[succ[r]] = True
    order = np.empty(n, np.int64)
    seg_ptr = [0]
    k = 0
    for r in range(n):
        if not has_prev[r]:
            c = r
            while c != -1:
                order[k] = c
                k += 1
                c = nxt[c]
            seg_ptr.append(k)
    return order, np.array(seg_ptr, np.int64)


@njit(cache=True)
def segment_features(ry, rs, re, order, seg_ptr, K_pos, K_slope):
    """Per segment: y0, y1, x0, x1 (mean centre over the K_pos end rows), slope0, slope1 (dx/dy fitted over
    K_slope end rows), mean width."""
    m = len(seg_ptr) - 1
    f = np.empty((m, 7), np.float64)
    for s in range(m):
        a, b = seg_ptr[s], seg_ptr[s + 1]
        L = b - a
        for end in range(2):
            k = min(K_pos, L)
            lo, hi = (a, a + k) if end == 0 else (b - k, b)
            sx = 0.0
            for t in range(lo, hi):
                sx += 0.5 * (rs[order[t]] + re[order[t]] - 1)
            f[s, 2 + end] = sx / k
            k = min(K_slope, L)
            lo, hi = (a, a + k) if end == 0 else (b - k, b)
            sy = sx = syy = sxy = 0.0
            for t in range(lo, hi):
                r = order[t]
                y = float(ry[r])
                x = 0.5 * (rs[r] + re[r] - 1)
                sy += y
                sx += x
                syy += y * y
                sxy += x * y
            my, mx = sy / k, sx / k
            var = syy / k - my * my
            f[s, 4 + end] = (sxy / k - mx * my) / var if var > 1e-9 else 0.0
        f[s, 0] = ry[order[a]]
        f[s, 1] = ry[order[b - 1]]
        w = 0.0
        for t in range(a, b):
            w += re[order[t]] - rs[order[t]]
        f[s, 6] = w / L
    return f


@njit(cache=True)
def candidate_links(f, starts_sorted, max_gap, tol0, tol_per_row, tol_max, max_slope, proj_rows, gap_w):
    """(A, B, cost) for segment A's bottom end -> segment B's top end, 1 <= B.y0 - A.y1 <= max_gap.

    End slopes of wiggly traces are noisy, so a slope is clipped to +-max_slope and projected over at most
    proj_rows rows. Most annotated gaps are 40-100 rows long with x nearly unchanged."""
    m = f.shape[0]
    y0s = f[starts_sorted, 0]
    A = []
    Bl = []
    C = []
    for a in range(m):
        y1 = f[a, 1]
        lo = np.searchsorted(y0s, y1 + 1)
        hi = np.searchsorted(y0s, y1 + max_gap, side="right")
        for t in range(lo, hi):
            b = starts_sorted[t]
            dy = f[b, 0] - y1
            d = min(dy, proj_rows)
            pa = f[a, 3] + min(max(f[a, 5], -max_slope), max_slope) * d   # A's end, projected down
            pb = f[b, 2] - min(max(f[b, 4], -max_slope), max_slope) * d   # B's start, projected up
            dx = 0.5 * (abs(pa - f[b, 2]) + abs(pb - f[a, 3]))
            tol = min(tol0 + tol_per_row * dy, tol_max)
            if dx <= tol:
                A.append(a)
                Bl.append(b)
                C.append(dx / tol + gap_w * dy / max_gap)
    return np.array(A, np.int64), np.array(Bl, np.int64), np.array(C, np.float64)


@njit(cache=True)
def rdp_mask(x, y, eps):
    """Ramer-Douglas-Peucker on one polyline: a keep mask."""
    n = len(x)
    keep = np.zeros(n, np.bool_)
    if n == 0:
        return keep
    keep[0] = keep[n - 1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        dx, dy = x[j] - x[i], y[j] - y[i]
        nrm = np.sqrt(dx * dx + dy * dy)
        best, bi = -1.0, -1
        for k in range(i + 1, j):
            if nrm > 0:
                d = abs(dy * (x[k] - x[i]) - dx * (y[k] - y[i])) / nrm
            else:
                d = np.sqrt((x[k] - x[i]) ** 2 + (y[k] - y[i]) ** 2)
            if d > best:
                best, bi = d, k
        if best > eps:
            keep[bi] = True
            stack.append((i, bi))
            stack.append((bi, j))
    return keep


@njit(cache=True)
def run_colors(img, ry, rs, re):
    """Mean RGB (0..1) of the image under each run: the ink colour of the curve."""
    n = len(ry)
    c = np.empty((n, 3), np.float64)
    for k in range(n):
        y = ry[k]
        w = re[k] - rs[k]
        for ch in range(3):
            acc = 0.0
            for x in range(rs[k], re[k]):
                acc += img[y, x, ch]
            c[k, ch] = acc / (255.0 * w)
    return c


@njit(cache=True)
def run_counts(K, ry, rs, re, k_px):
    """Curves in each run, from a per-pixel count map K (uint8): the largest v that at least k_px pixels of the run
    reach (k_px guards against single noisy pixels), at least 1."""
    n = len(ry)
    out = np.ones(n, np.int64)
    hist = np.zeros(16, np.int64)
    for k in range(n):
        hist[:] = 0
        for x in range(rs[k], re[k]):
            hist[min(K[ry[k], x], 15)] += 1
        acc = 0
        for v in range(15, 0, -1):
            acc += hist[v]
            if acc >= k_px:
                out[k] = v
                break
    return out


@njit(cache=True)
def run_embeddings(ry, rs, re, kx0, kx1, kv, kptr):
    """Embedding of each run from the U-Net's per-run table (kernel v7: runs of P >= 0.5 on even rows, x0..x1
    inclusive, rows given by kptr): the overlap-weighted mean of the table runs on the run's own row that overlap
    it, else of those on the rows just above and below. ok = False where nothing overlaps."""
    n = len(ry)
    E = kv.shape[1]
    H = len(kptr) - 1
    out = np.zeros((n, E))
    ok = np.zeros(n, np.bool_)
    for k in range(n):
        wsum = 0.0
        for pas in range(2):
            for dy in range(-pas, pas + 1, 2 if pas else 1):
                yy = ry[k] + dy
                if yy < 0 or yy >= H:
                    continue
                for i in range(kptr[yy], kptr[yy + 1]):
                    if kx0[i] > re[k] - 1:
                        break
                    ov = min(kx1[i], re[k] - 1) - max(kx0[i], rs[k]) + 1
                    if ov > 0:
                        for ch in range(E):
                            out[k, ch] += ov * kv[i, ch]
                        wsum += ov
            if wsum > 0:
                break
        if wsum > 0:
            for ch in range(E):
                out[k, ch] /= wsum
            ok[k] = True
    return out, ok


@njit(cache=True)
def segment_embeddings(order, seg_ptr, rs, re, remb, rok):
    """Width-weighted mean embedding of each segment's runs that have one; ok = False where none has."""
    m = len(seg_ptr) - 1
    E = remb.shape[1]
    out = np.zeros((m, E))
    ok = np.zeros(m, np.bool_)
    for s in range(m):
        w = 0.0
        for t in range(seg_ptr[s], seg_ptr[s + 1]):
            r = order[t]
            if rok[r]:
                ww = re[r] - rs[r]
                for ch in range(E):
                    out[s, ch] += ww * remb[r, ch]
                w += ww
        if w > 0:
            for ch in range(E):
                out[s, ch] /= w
            ok[s] = True
    return out, ok


@njit(cache=True)
def emb_link_costs(A, Bc, C, se, sok, emb_w, gate):
    """Candidate segment links + identity: cost += emb_w * embedding distance; a pair farther than gate is cut."""
    out = C.copy()
    for i in range(len(A)):
        a, b = A[i], Bc[i]
        if sok[a] and sok[b]:
            d = emb_dist(se[a], se[b])
            out[i] = np.inf if d > gate else out[i] + emb_w * d
    return out


@njit(cache=True)
def uf_find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit(cache=True)
def group_tracklets(rs, re, ptr, remb, rok, gate, xgap, max_dy, mix, slope, rgate, skip):
    """Identity-gated connectivity (method "group"): runs at most max_dy rows apart whose x-ranges come within
    xgap + slope * dy px join one tracklet, unless their own embeddings are more than rgate apart or their
    tracklets' MEAN embeddings are more than gate apart (the means: a run shared by two curves has a mixed
    embedding and must not chain them). mix = 0: a tracklet with embeddings and one without never join (the
    simulation gives untraced curves none). skip: runs that join nothing (shared by 2+ curves per the count head;
    curves pass through them later, fill_through_ink). -> tracklet root per run, and the tracklets' embedding sums
    and counts (indexed by root)."""
    n = len(rs)
    H = len(ptr) - 1
    E = remb.shape[1]
    parent = np.arange(n)
    size = np.ones(n, np.int64)
    sums = np.zeros((n, E))
    cnt = np.zeros(n)
    for k in range(n):
        if rok[k]:
            for ch in range(E):
                sums[k, ch] = remb[k, ch]
            cnt[k] = 1.0
    for y in range(H):
        for dy in range(1, max_dy + 1):
            y2 = y + dy
            if y2 >= H:
                break
            xg = xgap + slope * (dy - 1)
            for i in range(ptr[y], ptr[y + 1]):
                if skip[i]:
                    continue
                for j in range(ptr[y2], ptr[y2 + 1]):
                    if rs[j] > re[i] - 1 + xg:
                        break
                    if re[j] - 1 + xg < rs[i] or skip[j]:
                        continue
                    if rok[i] and rok[j] and emb_dist(remb[i], remb[j]) > rgate:
                        continue
                    a = uf_find(parent, i)
                    b = uf_find(parent, j)
                    if a == b:
                        continue
                    if cnt[a] > 0 and cnt[b] > 0:
                        d = 0.0
                        for ch in range(E):
                            d += (sums[a, ch] / cnt[a] - sums[b, ch] / cnt[b]) ** 2
                        if np.sqrt(d) > gate:
                            continue
                    elif not mix and (cnt[a] > 0) != (cnt[b] > 0):
                        continue
                    if size[a] < size[b]:
                        a, b = b, a
                    parent[b] = a
                    size[a] += size[b]
                    for ch in range(E):
                        sums[a, ch] += sums[b, ch]
                    cnt[a] += cnt[b]
    lab = np.empty(n, np.int64)
    for k in range(n):
        lab[k] = uf_find(parent, k)
    return lab, sums, cnt


@njit(cache=True)
def fill_through_ink(xs, ys, rs, re, ptr, fill_max, m):
    """One curve's points (sorted by y, x float) plus points in its gaps of at most fill_max rows wherever the map
    has ink within m px of the straight line between the gap's ends: the curve passes through runs it shares with
    other curves (a bundle, a crossing), at its own x clipped into the run."""
    n = len(ys)
    ox = np.empty(n + 4096)
    oy = np.empty(n + 4096, np.int64)
    k2 = 0
    for k in range(n):
        if k > 0:
            g = ys[k] - ys[k - 1]
            if 1 < g <= fill_max:
                for y in range(ys[k - 1] + 1, ys[k]):
                    x = xs[k - 1] + (xs[k] - xs[k - 1]) * (y - ys[k - 1]) / g
                    for j in range(ptr[y], ptr[y + 1]):
                        if rs[j] > x + m:
                            break
                        if re[j] - 1 + m >= x:
                            if k2 >= len(ox):
                                ox2 = np.empty(2 * len(ox))
                                oy2 = np.empty(2 * len(ox), np.int64)
                                ox2[:k2] = ox[:k2]
                                oy2[:k2] = oy[:k2]
                                ox, oy = ox2, oy2
                            ox[k2] = min(max(x, float(rs[j])), float(re[j] - 1))
                            oy[k2] = y
                            k2 += 1
                            break
        if k2 >= len(ox):
            ox2 = np.empty(2 * len(ox))
            oy2 = np.empty(2 * len(ox), np.int64)
            ox2[:k2] = ox[:k2]
            oy2[:k2] = oy[:k2]
            ox, oy = ox2, oy2
        ox[k2] = xs[k]
        oy[k2] = ys[k]
        k2 += 1
    return ox[:k2], oy[:k2]


def split_lanes(ry, rs, re, ptr, remb, rok, lab, p, skip):
    """Tracklets whose runs sit in two lanes (see DEFAULTS grp_ms) are grouped again with max_dy = grp_mdy, inside
    the tracklet only. -> the new label per run, and whether anything changed."""
    roots, tid = np.unique(lab, return_inverse=True)
    H1 = len(ptr)
    key = tid.astype(np.int64) * H1 + ry
    order = np.argsort(key, kind="stable")
    uk, start = np.unique(key[order], return_index=True)
    lo = np.minimum.reduceat(rs[order], start)
    hi = np.maximum.reduceat(re[order], start)
    tw = np.add.reduceat((re - rs)[order], start)
    t_of = uk // H1
    rows_t = np.bincount(t_of, minlength=len(roots))
    two_t = np.bincount(t_of, weights=((hi - lo) - tw > p["grp_ms"]).astype(np.float64), minlength=len(roots))
    flag = (two_t >= 100) & (two_t >= p["grp_mshare"] * rows_t)
    if not flag.any():
        return lab, False
    lab2, _, _ = group_tracklets(rs, re, ptr, remb, rok, p["grp_gate"], p["grp_xgap"], p["grp_mdy"], p["grp_mix"],
                                 p["grp_slope"], p["grp_rgate"], skip)
    f = flag[tid]
    new = lab.copy()
    _, inv = np.unique(tid[f].astype(np.int64) * (len(lab) + 1) + lab2[f], return_inverse=True)
    new[f] = len(lab) + inv        # ids above every run index: no clash with the untouched tracklets' roots
    return new, True


def group_link(B, p, img=None, K=None, E=None):
    """method "group": identity-gated tracklets (group_tracklets), then tracklets chained end-to-start across gaps
    (the segment linker's candidate rule + embedding cost, identity gate), then per-row centres -> polylines."""
    ry, rs, re, ptr = find_runs(B)
    if len(ry) == 0:
        return []
    use_emb = E is not None and p["emb_w"] > 0
    if use_emb:
        kx0, kx1, kv, kptr = emb_table(E, B.shape[0])
        if p["emb_split"]:
            ry, rs, re, ptr = split_runs_emb(ry, rs, re, kx0, kx1, kv, kptr, p["split_gate"] or p["emb_gate"])
        if p["close_px"] > 0 and p["emb_close"]:
            remb, rok = run_embeddings(ry, rs, re, kx0, kx1, kv, kptr)
            ry, rs, re, ptr = close_runs_emb(ry, rs, re, ptr, p["close_px"], remb, rok, p["emb_gate"])
        remb, rok = run_embeddings(ry, rs, re, kx0, kx1, kv, kptr)
    else:
        if p["close_px"] > 0:
            ry, rs, re, ptr = close_runs(ry, rs, re, ptr, p["close_px"])
        remb, rok = np.zeros((len(ry), 1)), np.zeros(len(ry), np.bool_)
    skip = np.zeros(len(ry), np.bool_)
    if K is not None and p["grp_cap"]:   # runs the count head gives 2+ curves: shared, not a curve of their own
        skip = run_counts(K, ry, rs, re, p["k_px"]) >= 2
    lab, sums, cnt = group_tracklets(rs, re, ptr, remb, rok, p["grp_gate"], p["grp_xgap"], p["grp_dy"],
                                     p["grp_mix"], p["grp_slope"], p["grp_rgate"], skip)
    resplit = False
    if p["grp_ms"] > 0:
        lab, resplit = split_lanes(ry, rs, re, ptr, remb, rok, lab, p, skip)
    roots, tid = np.unique(lab, return_inverse=True)
    m = len(roots)
    # per tracklet and row: the width-weighted centre of its runs
    H = B.shape[0]
    w = (re - rs).astype(np.float64)
    key = tid.astype(np.int64) * (H + 1) + ry
    uk, inv = np.unique(key, return_inverse=True)
    cx = np.bincount(inv, w * 0.5 * (rs + re - 1)) / np.bincount(inv, w)
    kt, ky = uk // (H + 1), uk % (H + 1)
    bounds = np.searchsorted(kt, np.arange(m + 1))
    f = np.zeros((m, 7))
    for t in range(m):
        y, x = ky[bounds[t]:bounds[t + 1]].astype(np.float64), cx[bounds[t]:bounds[t + 1]]
        f[t, 0], f[t, 1] = y[0], y[-1]
        k = min(p["K_pos"], len(y))
        f[t, 2], f[t, 3] = x[:k].mean(), x[-k:].mean()
        k = min(p["K_slope"], len(y))
        for end, (xx, yy) in enumerate(((x[:k], y[:k]), (x[-k:], y[-k:]))):
            f[t, 4 + end] = np.polyfit(yy, xx, 1)[0] if k > 2 and np.ptp(yy) > 0 else 0.0
        f[t, 6] = 1.0
    starts_sorted = np.argsort(f[:, 0], kind="stable")
    A, Bc, C = candidate_links(f, starts_sorted, p["max_gap"], p["tol0"], p["tol_per_row"], p["tol_max"],
                               p["max_slope"], p["proj_rows"], p["gap_w"])
    if use_emb and len(A):
        if resplit:   # the tracklets changed: their embedding means again
            st, ct = np.zeros((m, remb.shape[1])), np.bincount(tid[rok], minlength=m).astype(np.float64)
            np.add.at(st, tid[rok], remb[rok])
            se, has = st / np.maximum(ct, 1e-9)[:, None], ct > 0
        else:
            se = sums[roots] / np.maximum(cnt[roots], 1e-9)[:, None]
            has = cnt[roots] > 0
        C = emb_link_costs(A, Bc, C, np.ascontiguousarray(se), has, p["emb_w"], p["grp_gate"])
        if not p["grp_mix"]:
            C = np.where(has[A] != has[Bc], np.inf, C)
    nxt, prv = np.full(m, -1), np.full(m, -1)
    for i in np.argsort(C, kind="stable"):
        if not np.isfinite(C[i]):
            break
        a, b = A[i], Bc[i]
        if nxt[a] == -1 and prv[b] == -1:
            nxt[a], prv[b] = b, a
    groups = []
    for s in range(m):
        if prv[s] != -1:
            continue
        cxs, cys, c = [], [], s
        while c != -1:
            cxs.append(cx[bounds[c]:bounds[c + 1]])
            cys.append(ky[bounds[c]:bounds[c + 1]])
            c = nxt[c]
        xs, ys = np.concatenate(cxs), np.concatenate(cys).astype(np.int64)
        if p["grp_fill"] > 1:
            xs, ys = fill_through_ink(xs, ys, rs, re, ptr, p["grp_fill"], p["grp_fill_m"])
        groups.append(np.stack([np.rint(xs), ys], 1).astype(np.int64))
    return polylines(groups, p)


@njit(cache=True)
def emb_dist(a, b):
    s = 0.0
    for ch in range(len(a)):
        s += (a[ch] - b[ch]) ** 2
    return np.sqrt(s)


@njit(cache=True)
def split_runs_emb(ry, rs, re, kx0, kx1, kv, kptr, gate):
    """Cut each run where the table runs that overlap it change identity: a table run more than `gate` from the
    width-weighted mean of the table runs since the last cut starts a new piece (two touching curves in one run of
    the map; the kernel splits its table's runs where the pixel embedding jumps, and a thin in-between sliver joins
    the piece on its left instead of hiding the change). The table row is the run's own row if a table run overlaps
    it there, else the row above, else the row below (as run_embeddings). The cut goes midway between the facing
    edges of the two table runs. Runs stay in row-major order."""
    n = len(ry)
    H = len(kptr) - 1
    E = kv.shape[1]
    cap = n + 3 * len(kx0) + 1   # a table row serves its own row and the rows above and below: <= 3 cuts per run
    ory = np.empty(cap, np.int32)
    ors = np.empty(cap, np.int32)
    ore = np.empty(cap, np.int32)
    mu = np.zeros(E)
    k = 0
    for i in range(n):
        y, s0, e0 = ry[i], rs[i], re[i]          # run [s0, e0)
        row = -1
        for dy in (0, -1, 1):
            t = y + dy
            if t < 0 or t >= H:
                continue
            for j in range(kptr[t], kptr[t + 1]):
                if kx0[j] > e0 - 1:
                    break
                if kx1[j] >= s0:
                    row = t
                    break
            if row >= 0:
                break
        start = s0
        if row >= 0:
            prev = -1
            wsum = 0.0
            for j in range(kptr[row], kptr[row + 1]):
                if kx0[j] > e0 - 1:
                    break
                if kx1[j] < s0:
                    continue
                w = float(kx1[j] - kx0[j] + 1)
                if prev >= 0 and emb_dist(mu, kv[j]) > gate:
                    c = (kx1[prev] + kx0[j] + 1) // 2
                    if start < c < e0:
                        ory[k], ors[k], ore[k] = y, start, c
                        k += 1
                        start = c
                    wsum = 0.0
                for ch in range(E):
                    mu[ch] = (mu[ch] * wsum + kv[j, ch] * w) / (wsum + w)
                wsum += w
                prev = j
        ory[k], ors[k], ore[k] = y, start, e0
        k += 1
    ptr = np.zeros(H + 1, np.int64)
    for q in range(k):
        ptr[ory[q] + 1] += 1
    for t in range(H):
        ptr[t + 1] += ptr[t]
    return ory[:k].copy(), ors[:k].copy(), ore[:k].copy(), ptr


@njit(cache=True)
def close_runs_emb(ry, rs, re, ptr, gap, remb, rok, gate):
    """close_runs, except that two runs whose embeddings are more than `gate` apart stay separate (two curves a
    few pixels apart, as in a bundle)."""
    n = len(rs)
    keep = np.ones(n, np.bool_)
    rs2 = rs.copy()
    re2 = re.copy()
    H = len(ptr) - 1
    for y in range(H):
        a, b = ptr[y], ptr[y + 1]
        cur = a
        for j in range(a + 1, b):
            distinct = rok[cur] and rok[j] and emb_dist(remb[cur], remb[j]) > gate
            if rs2[j] - re2[cur] <= gap and not distinct:
                re2[cur] = re2[j]
                keep[j] = False
            else:
                cur = j
    idx = np.nonzero(keep)[0]
    ry3, rs3, re3 = ry[idx], rs2[idx], re2[idx]
    ptr3 = np.zeros(H + 1, np.int64)
    for k in range(len(ry3)):
        ptr3[ry3[k] + 1] += 1
    for y in range(H):
        ptr3[y + 1] += ptr3[y]
    return ry3, rs3, re3, ptr3


@njit(cache=True)
def close_runs(ry, rs, re, ptr, gap):
    """Merge runs of a row separated by at most `gap` background pixels. A model map sometimes breaks one stroke
    into two pieces for a row, and the stray piece would otherwise start a duplicate track."""
    n = len(rs)
    keep = np.ones(n, np.bool_)
    rs2 = rs.copy()
    re2 = re.copy()
    H = len(ptr) - 1
    for y in range(H):
        a, b = ptr[y], ptr[y + 1]
        cur = a
        for j in range(a + 1, b):
            if rs2[j] - re2[cur] <= gap:
                re2[cur] = re2[j]
                keep[j] = False
            else:
                cur = j
    idx = np.nonzero(keep)[0]
    ry3, rs3, re3 = ry[idx], rs2[idx], re2[idx]
    ptr3 = np.zeros(H + 1, np.int64)
    for k in range(len(ry3)):
        ptr3[ry3[k] + 1] += 1
    for y in range(H):
        ptr3[y + 1] += ptr3[y]
    return ry3, rs3, re3, ptr3


@njit(cache=True)
def track_rows(rs, re, ptr, max_gap, g0, g1, gmax, alpha, max_v, proj_rows, dup_rows, dup_width,
               rc, color_w, beta, birth_gap, rk, k_rows, remb, rok, emb_w, emb_beta, emb_gate):
    """Row-by-row multi-target tracking of curves over the runs.

    Each track has a position, a velocity (dx per row) and the row of its last observation. In each row, every
    active track predicts its x and claims the nearest run within its gate. A run can be shared by several tracks
    when their predictions fall inside it (a crossing or touching curves). Otherwise a run takes one track. An
    unclaimed run starts a track. A track that sees nothing for max_gap rows ends. When two tracks share a narrow
    run for dup_rows consecutive rows, they follow the same stroke, so the younger one ends.

    rk: curves per run (from a count map; all 1 without one). A run of capacity k may carry k tracks without them
    counting as duplicates; an unclaimed run starts k tracks, and a run that holds fewer tracks than its capacity
    for k_rows consecutive rows gets copies of its track (curves drawn on top of each other).

    remb, rok (emb_w > 0): the run's identity embedding (U-Net v7) and whether it has one. A track keeps a running
    embedding (rate emb_beta, from runs it holds alone). The distance to a run's embedding costs emb_w per unit;
    a run more than emb_gate away is another curve: it loses the touching priority, it may start a track next to a
    claimed run (birth_gap), and two tracks that far apart sharing a run are not duplicates.
    Returns observations (track, x, y, shared beyond capacity) and the number of tracks."""
    H = len(ptr) - 1
    nrun = len(rs)
    cap = 1
    for j in range(nrun):
        cap += rk[j]
    tx = np.zeros(cap)
    tv = np.zeros(cap)
    tls = np.zeros(cap, np.int64)   # extent of the track's last run
    tle = np.zeros(cap, np.int64)
    tc = np.zeros((cap, 3))         # running ink colour (used when color_w > 0)
    tlast = np.zeros(cap, np.int64)
    tdup = np.zeros(cap, np.int64)
    tunder = np.zeros(cap, np.int64)  # consecutive rows the track's run held fewer tracks than its capacity
    alive = np.zeros(cap, np.bool_)
    active = np.empty(cap, np.int64)
    na = 0
    nt = 0
    ocap = 3 * cap + 16
    ot = np.empty(ocap, np.int64)
    ox = np.empty(ocap, np.float64)
    oy = np.empty(ocap, np.int64)
    osh = np.empty(ocap, np.bool_)  # the observation's run was shared with another track
    no = 0
    claim_n = np.zeros(1024, np.int64)
    pd_ = np.empty(4096)
    pt_ = np.empty(4096, np.int64)
    pr_ = np.empty(4096, np.int64)
    take = np.full(cap, -1, np.int64)
    pred = np.zeros(cap)
    use_emb = emb_w > 0
    ED = remb.shape[1]
    te = np.zeros((cap if use_emb else 1, ED))
    tok = np.zeros(cap, np.bool_)
    claim_t = np.full(1024, -1, np.int64)   # a track holding each run of the current row
    for y in range(H):
        a, b = ptr[y], ptr[y + 1]
        nr = b - a
        # drop tracks that coasted too long
        k = 0
        for q in range(na):
            t = active[q]
            if y - tlast[t] > max_gap:
                alive[t] = False
            else:
                active[k] = t
                k += 1
        na = k
        if nr == 0:
            continue
        if nr > len(claim_n):
            claim_n = np.zeros(2 * nr, np.int64)
        if nr > len(claim_t):
            claim_t = np.full(2 * nr, -1, np.int64)
        claim_n[:nr] = 0
        claim_t[:nr] = -1
        # candidate (cost, track, run) pairs. In the next row (gap 1) the evidence is touch: the distance between
        # the track's last run and the run (0 = 8-connected). After a gap it is the distance from the predicted x.
        # Closeness to the prediction breaks ties. "touching" pairs (d == 0) may later share a run.
        npair = 0
        for q in range(na):
            t = active[q]
            gap = y - tlast[t]
            p = tx[t] + tv[t] * min(gap, proj_rows)
            pred[t] = p
            take[t] = -1
            if gap == 1:
                lo_x, hi_x = tls[t] - g0, tle[t] - 1 + g0
            else:
                g = min(g0 + g1 * (gap - 1), gmax)
                lo_x, hi_x = p - g, p + g
            lo, hi = a, b
            while lo < hi:
                mid = (lo + hi) // 2
                if re[mid] - 1 < lo_x:
                    lo = mid + 1
                else:
                    hi = mid
            j = lo
            while j < b and rs[j] <= hi_x:
                if gap == 1:
                    if rs[j] > tle[t]:
                        d = float(rs[j] - tle[t])
                    elif re[j] < tls[t]:
                        d = float(tls[t] - re[j])
                    else:
                        d = 0.0
                elif p < rs[j]:
                    d = rs[j] - p
                elif p > re[j] - 1:
                    d = p - (re[j] - 1)
                else:
                    d = 0.0
                cost = d + 0.05 * min(abs(p - 0.5 * (rs[j] + re[j] - 1)), 200.0) + 0.5 * (gap - 1)
                if color_w > 0:
                    cd = 0.0
                    for ch in range(3):
                        cd += (rc[j, ch] - tc[t, ch]) ** 2
                    cost += color_w * np.sqrt(cd)
                ed = 0.0
                if use_emb and rok[j] and tok[t]:
                    ed = emb_dist(remb[j], te[t])
                    cost += emb_w * ed
                if npair == len(pd_):
                    pd2 = np.empty(2 * npair)
                    pt2 = np.empty(2 * npair, np.int64)
                    pr2 = np.empty(2 * npair, np.int64)
                    pd2[:npair] = pd_
                    pt2[:npair] = pt_
                    pr2[:npair] = pr_
                    pd_, pt_, pr_ = pd2, pt2, pr2
                # touching pairs sort first, by cost; a touching run of another curve (embedding) does not
                pd_[npair] = cost if (d > 0 or ed > emb_gate) else -1.0 / (1.0 + cost)
                pt_[npair] = t
                pr_[npair] = j - a
                npair += 1
                j += 1
        # pass 1: one run per track, one track per run, cheapest first
        order = np.argsort(pd_[:npair], kind="mergesort")
        for o in order:
            t, r = pt_[o], pr_[o]
            if take[t] == -1 and claim_n[r] == 0:
                take[t] = r
                claim_n[r] += 1
        # pass 2: tracks left over may share a run they touch (crossing or touching curves)
        for o in order:
            t, r = pt_[o], pr_[o]
            if take[t] == -1 and pd_[o] < 0:
                take[t] = r
                claim_n[r] += 1
        for q in range(na):
            t = active[q]
            if take[t] != -1 and claim_t[take[t]] == -1:
                claim_t[take[t]] = t
        # update the tracks that took a run
        for q in range(na):
            t = active[q]
            r = take[t]
            if r == -1:
                continue
            j = a + r
            over = claim_n[r] > rk[j]
            if over and use_emb and tok[t]:  # only tracks of the same curve (close embeddings) are duplicates
                same = 0
                for q2 in range(na):
                    t2 = active[q2]
                    if t2 != t and take[t2] == r and (not tok[t2] or emb_dist(te[t], te[t2]) <= emb_gate):
                        same += 1
                over = same + 1 > rk[j]
            tunder[t] = tunder[t] + 1 if claim_n[r] < rk[j] else 0
            if claim_n[r] > 1:
                xo = min(max(pred[t], float(rs[j])), float(re[j] - 1))
                if over and re[j] - rs[j] <= dup_width:
                    tdup[t] += 1
                else:
                    tdup[t] = 0
            else:
                xo = 0.5 * (rs[j] + re[j] - 1)
                tdup[t] = 0
                if color_w > 0:  # a shared run mixes inks: learn colour only from exclusive runs
                    for ch in range(3):
                        tc[t, ch] = (1 - beta) * tc[t, ch] + beta * rc[j, ch]
                if use_emb and rok[j]:  # the same for the embedding
                    for ch in range(ED):
                        te[t, ch] = (1 - emb_beta) * te[t, ch] + emb_beta * remb[j, ch] if tok[t] else remb[j, ch]
                    tok[t] = True
            vel = (xo - tx[t]) / (y - tlast[t])
            vel = min(max(vel, -max_v), max_v)
            tv[t] = (1 - alpha) * tv[t] + alpha * vel
            tx[t] = xo
            tlast[t] = y
            tls[t] = rs[j]
            tle[t] = re[j]
            if no < ocap:
                ot[no] = t
                ox[no] = xo
                oy[no] = y
                osh[no] = over
                no += 1
        # duplicates: of the tracks sharing a narrow run too long, the younger (higher id) ends
        for q in range(na):
            t = active[q]
            if tdup[t] > dup_rows:
                r = take[t]
                older = False
                for q2 in range(na):
                    t2 = active[q2]
                    if t2 < t and take[t2] == r:
                        if use_emb and tok[t] and tok[t2] and emb_dist(te[t], te[t2]) > emb_gate:
                            continue  # two curves on top of each other, not a duplicate
                        older = True
                        break
                if older:
                    alive[t] = False
        k = 0
        for q in range(na):
            if alive[active[q]]:
                active[k] = active[q]
                k += 1
        na = k
        # under-filled runs: copy a track that has seen fewer tracks than the run's capacity for k_rows rows
        na0 = na
        for q in range(na0):
            t = active[q]
            r = take[t]
            if r == -1 or tunder[t] < k_rows:
                continue
            j = a + r
            for _ in range(rk[j] - claim_n[r]):
                t2 = nt
                nt += 1
                tx[t2], tv[t2], tlast[t2], tls[t2], tle[t2] = tx[t], tv[t], y, tls[t], tle[t]
                for ch in range(3):
                    tc[t2, ch] = tc[t, ch]
                if use_emb:
                    for ch in range(ED):
                        te[t2, ch] = te[t, ch]
                    tok[t2] = tok[t]
                tdup[t2] = 0
                tunder[t2] = 0
                alive[t2] = True
                active[na] = t2
                na += 1
                take[t2] = r
                claim_n[r] += 1
                if no < ocap:
                    ot[no], ox[no], oy[no], osh[no] = t2, tx[t], y, False
                    no += 1
            for q2 in range(na):
                if take[active[q2]] == r:
                    tunder[active[q2]] = 0
        # unclaimed runs start tracks, unless a claimed run of this row is within birth_gap (then the run is a
        # fragment of a curve that is already tracked)
        for r in range(nr):
            if claim_n[r] == 0:
                j = a + r
                near = False
                for r2 in (r - 1, r + 1):
                    if r2 < 0 or r2 >= nr or claim_n[r2] == 0:
                        continue
                    if (rs[j] - re[a + r2] if r2 < r else rs[a + r2] - re[j]) > birth_gap:
                        continue
                    t2 = claim_t[r2]
                    if use_emb and rok[j] and t2 >= 0 and tok[t2] and emb_dist(remb[j], te[t2]) > emb_gate:
                        continue  # another curve next to a tracked one (a bundle): it gets its own track
                    near = True
                if near:
                    continue
                for _ in range(rk[j]):
                    t = nt
                    nt += 1
                    tx[t] = 0.5 * (rs[j] + re[j] - 1)
                    tv[t] = 0.0
                    tlast[t] = y
                    tls[t] = rs[j]
                    tle[t] = re[j]
                    tdup[t] = 0
                    tunder[t] = 0
                    if color_w > 0:
                        for ch in range(3):
                            tc[t, ch] = rc[j, ch]
                    if use_emb:
                        for ch in range(ED):
                            te[t, ch] = remb[j, ch]
                        tok[t] = rok[j]
                    alive[t] = True
                    take[t] = r
                    active[na] = t
                    na += 1
                    if no < ocap:
                        ot[no] = t
                        ox[no] = tx[t]
                        oy[no] = y
                        osh[no] = False
                        no += 1
    return ot[:no], ox[:no], oy[:no], osh[:no], nt


DEFAULTS = dict(method="track", K_pos=5, K_slope=30, max_gap=200, tol0=12.0, tol_per_row=0.3, tol_max=120.0,
                max_slope=1.0, proj_rows=30, gap_w=0.5, min_rows=700, bridge=12, rdp_eps=0.8, max_curves=300,
                g0=45.0, g1=0.3, gmax=60.0, alpha=0.3, max_v=1.0, dup_rows=30, dup_width=100000, relink=1,
                color_w=4.0, beta=0.1,
                # against duplicate tracks on model maps: merge same-row runs <= close_px apart, no new track next
                # to a claimed run (birth_gap), and drop a track that shared its runs for > dup_drop of its life
                close_px=6, birth_gap=20, dup_drop=0.5,   # from the sweep on v1 b12 maps (0.459 -> 0.678)
                # count map (curves per pixel), when given: a run's capacity = the largest count that k_px of its
                # pixels reach; a run holding fewer tracks than that for k_rows rows gets copies of its track
                k_px=2, k_rows=5,
                # colour layers (needs img): fg pixels split by ink colour, each layer linked on its own, so that
                # curves of different colours in one stroke bundle don't merge. Neutral = chroma < layer_chroma.
                layers=0, layer_chroma=40, layer_bins=6, layer_min_px=2000,
                # identity embeddings (U-Net v7 table, link(E=...)): cost per unit of embedding distance, the
                # track's running-mean rate, the distance beyond which a run is another curve, and whether close_runs
                # keeps runs of different curves apart. emb_w = 0: off (the linker as before).
                emb_w=0.0, emb_beta=0.2, emb_gate=2.0, emb_close=1,
                # cut map runs where the table's runs under them differ by > emb_gate (method "group"): touching
                # curves in one run of the map (tables whose runs are split where the pixel embedding changes)
                emb_split=0, split_gate=0.0,   # split_gate > 0: the cut threshold instead of emb_gate
                # method "group": tracklets join runs <= grp_dy rows apart within grp_xgap px unless their mean
                # embeddings are > grp_gate apart; tracklets are then chained like segments (max_gap, tol*, emb_w)
                grp_gate=2.0, grp_xgap=2, grp_dy=2, grp_mix=0, grp_slope=0.5, grp_rgate=2.0,
                grp_fill=0, grp_fill_m=3.0,   # fill a curve's gaps <= grp_fill rows through ink within m px
                grp_cap=0,                    # with a count map (K): runs of 2+ curves join no tracklet
                # tracklets that hold TWO LANES (same-identity curves side by side: a look-alike curve in the next
                # track of a full scan, grey curves of a greyscale scan; their per-row centre is a zig-zag between
                # the lanes): in >= grp_mshare of its rows (and >= 100) a tracklet's runs leave > grp_ms px empty
                # between them -> its runs are grouped again with max_dy = grp_mdy. grp_ms = 0: off.
                grp_ms=0, grp_mshare=0.3, grp_mdy=2,
                layer_blur=0)   # box-blur the scan (odd kernel, px) before taking colours: dithered palette inks


def color_layers(img, B, chroma_min, bins, blur=0):
    """Layer id per pixel: 0 = neutral ink (black/grey), 1..bins = hue bins (red centred in bin 1), 255 = background."""
    import cv2
    if blur > 1:
        img = cv2.blur(img, (blur, blur))
    chroma = img.max(2).astype(np.int16) - img.min(2)
    hue = cv2.cvtColor(img, cv2.COLOR_RGB2HSV_FULL)[..., 0].astype(np.int32)
    lab = np.full(B.shape, 255, np.uint8)
    fg = B > 0
    lab[fg & (chroma < chroma_min)] = 0
    col = fg & (chroma >= chroma_min)
    lab[col] = 1 + ((hue[col] + 128 // bins) % 256) * bins // 256
    return lab


def polylines(groups, p):
    """groups: list of (n, 2) int arrays of (x, y) sorted by y -> curves (parts split at gaps > bridge rows),
    simplified, filtered by min_rows, the longest max_curves kept."""
    curves = []
    for q in groups:
        if len(q) == 0:
            continue
        rows = len(np.unique(q[:, 1]))
        if rows < p["min_rows"]:
            continue
        brk = np.nonzero(np.diff(q[:, 1]) > p["bridge"])[0] + 1
        out = []
        for part in np.split(q, brk):
            keep = rdp_mask(part[:, 0].astype(np.float64), part[:, 1].astype(np.float64), p["rdp_eps"])
            out.append(part[keep])
        curves.append((rows, out))
    curves.sort(key=lambda t: -t[0])
    return [c for _, c in curves[: p["max_curves"]]]


def emb_table(E, H):
    """E = (y, x0, x1, vals) from the U-Net v7 (vals uint8 = embedding * emb_q + 128, or float) -> arrays for
    run_embeddings: x0, x1 (int64), vals (float64, embedding units), row pointers (H + 1)."""
    y, x0, x1, v = E[:4]
    q = E[4] if len(E) > 4 else 24.0
    vals = (v.astype(np.float64) - 128.0) / q if v.dtype == np.uint8 else v.astype(np.float64)
    o = np.lexsort((x0, y))
    y, x0, x1, vals = y[o], x0[o], x1[o], vals[o]
    kptr = np.searchsorted(y, np.arange(H + 1)).astype(np.int64)
    return x0.astype(np.int64), x1.astype(np.int64), np.ascontiguousarray(vals), kptr


def track_link(B, p, img=None, K=None, E=None):
    ry, rs, re, ptr = find_runs(B)
    if len(ry) == 0:
        return []
    use_emb = E is not None and p["emb_w"] > 0
    if use_emb:
        kx0, kx1, kv, kptr = emb_table(E, B.shape[0])
    if p["close_px"] > 0:
        if use_emb and p["emb_close"]:
            remb, rok = run_embeddings(ry, rs, re, kx0, kx1, kv, kptr)
            ry, rs, re, ptr = close_runs_emb(ry, rs, re, ptr, p["close_px"], remb, rok, p["emb_gate"])
        else:
            ry, rs, re, ptr = close_runs(ry, rs, re, ptr, p["close_px"])
    if use_emb:
        remb, rok = run_embeddings(ry, rs, re, kx0, kx1, kv, kptr)
    else:
        remb, rok = np.zeros((1, 1)), np.zeros(1, np.bool_)
    use_color = img is not None and p["color_w"] > 0
    rc = run_colors(img, ry, rs, re) if use_color else np.zeros((1, 3))
    rk = run_counts(K, ry, rs, re, p["k_px"]) if K is not None else np.ones(len(ry), np.int64)
    ot, ox, oy, osh, nt = track_rows(rs, re, ptr, p["max_gap"], p["g0"], p["g1"], p["gmax"], p["alpha"],
                                     p["max_v"], p["proj_rows"], p["dup_rows"], p["dup_width"], rc,
                                     p["color_w"] if use_color else 0.0, p["beta"], p["birth_gap"], rk, p["k_rows"],
                                     remb, rok, p["emb_w"] if use_emb else 0.0, p["emb_beta"], p["emb_gate"])
    o = np.lexsort((oy, ot))
    ot, ox, oy, osh = ot[o], ox[o], oy[o], osh[o]
    cut = np.nonzero(np.diff(ot))[0] + 1
    pts = np.stack([np.rint(ox), oy], 1).astype(np.int64)
    groups = np.split(pts, cut)
    if p["dup_drop"] <= 1:  # tracks that mostly rode on another track's runs are duplicates
        shared = [s.mean() for s in np.split(osh, cut)]
        groups = [g for g, f in zip(groups, shared) if f <= p["dup_drop"]]
    if p["relink"]:
        groups = relink(groups, p)
    return polylines(groups, p)


def relink(groups, p):
    """Join whole tracks end-to-start with the segment linker's candidate rule (tracks broken by long gaps)."""
    m = len(groups)
    f = np.zeros((m, 7))
    for i, q in enumerate(groups):
        x, y = q[:, 0].astype(np.float64), q[:, 1].astype(np.float64)
        f[i, 0], f[i, 1] = y[0], y[-1]
        k = min(p["K_pos"], len(q))
        f[i, 2], f[i, 3] = x[:k].mean(), x[-k:].mean()
        k = min(p["K_slope"], len(q))
        for end, (xx, yy) in enumerate(((x[:k], y[:k]), (x[-k:], y[-k:]))):
            f[i, 4 + end] = np.polyfit(yy, xx, 1)[0] if k > 2 and np.ptp(yy) > 0 else 0.0
    starts_sorted = np.argsort(f[:, 0], kind="stable")
    A, Bc, C = candidate_links(f, starts_sorted, p["max_gap"] * 3, p["tol0"], p["tol_per_row"], p["tol_max"],
                               p["max_slope"], p["proj_rows"], p["gap_w"])
    nxt, prv = np.full(m, -1), np.full(m, -1)
    for i in np.argsort(C, kind="stable"):
        a, b = A[i], Bc[i]
        if nxt[a] == -1 and prv[b] == -1:
            nxt[a], prv[b] = b, a
    out = []
    for s in range(m):
        if prv[s] != -1:
            continue
        chain, c = [], s
        while c != -1:
            chain.append(groups[c])
            c = nxt[c]
        out.append(np.concatenate(chain))
    return out


def link(B, img=None, K=None, E=None, **kw):
    """B (H, W) binary curve map -> list of curves; a curve is a list of parts, a part an (n, 2) int array of x, y.
    Parts of one curve are separated by gaps longer than `bridge` rows (written as null by the writer).
    img: the RGB scan (H, W, 3) uint8, same frame as B, used for ink colour when color_w > 0.
    K: optional (H, W) uint8 map of curves per pixel (method "track" only).
    E: optional U-Net v7 embedding table (y, x0, x1, vals[, emb_q]) in B's frame, used when emb_w > 0."""
    p = DEFAULTS | kw
    B = np.ascontiguousarray(B, dtype=np.uint8)
    K = None if K is None else np.ascontiguousarray(K, dtype=np.uint8)
    if p["method"] == "track" and p["layers"] and img is not None:
        lab = color_layers(img, B, p["layer_chroma"], p["layer_bins"], p["layer_blur"])
        n = np.bincount(lab.ravel(), minlength=256)
        out = []
        for k in np.nonzero(n[:255] >= p["layer_min_px"])[0]:
            out += track_link(np.ascontiguousarray(lab == k, dtype=np.uint8), p, img, K, E)
        out.sort(key=lambda c: -sum(len(q) for q in c))
        return out[: p["max_curves"]]
    if p["method"] == "track":
        return track_link(B, p, img, K, E)
    if p["method"] == "group":
        return group_link(B, p, img, K, E)
    ry, rs, re, ptr = find_runs(B)
    if len(ry) == 0:
        return []
    use_emb = E is not None and p["emb_w"] > 0
    if use_emb:  # "segment" with identity: same-curve fragments of a row merged first, then identity-gated links
        kx0, kx1, kv, kptr = emb_table(E, B.shape[0])
        if p["close_px"] > 0 and p["emb_close"]:
            remb, rok = run_embeddings(ry, rs, re, kx0, kx1, kv, kptr)
            ry, rs, re, ptr = close_runs_emb(ry, rs, re, ptr, p["close_px"], remb, rok, p["emb_gate"])
        remb, rok = run_embeddings(ry, rs, re, kx0, kx1, kv, kptr)
    nsucc, npred, succ, pred = link_runs(rs, re, ptr)
    order, seg_ptr = build_segments(nsucc, npred, succ, pred)
    f = segment_features(ry, rs, re, order, seg_ptr, p["K_pos"], p["K_slope"])
    m = f.shape[0]
    starts_sorted = np.argsort(f[:, 0], kind="stable")
    A, Bc, C = candidate_links(f, starts_sorted, p["max_gap"], p["tol0"], p["tol_per_row"], p["tol_max"],
                               p["max_slope"], p["proj_rows"], p["gap_w"])
    if use_emb:
        se, sok = segment_embeddings(order, seg_ptr, rs, re, remb, rok)
        C = emb_link_costs(A, Bc, C, se, sok, p["emb_w"], p["emb_gate"])
    nxt = np.full(m, -1)
    prv = np.full(m, -1)
    for i in np.argsort(C, kind="stable"):  # greedy: cheapest links first, each end used once
        if not np.isfinite(C[i]):
            break
        a, b = A[i], Bc[i]
        if nxt[a] == -1 and prv[b] == -1:
            nxt[a], prv[b] = b, a
    curves = []
    for s in range(m):
        if prv[s] != -1:
            continue
        chain, c = [], s
        while c != -1:
            chain.append(c)
            c = nxt[c]
        rows = sum(f[c, 1] - f[c, 0] + 1 for c in chain)
        if rows < p["min_rows"]:
            continue
        parts, cur = [], []
        for c in chain:
            idx = order[seg_ptr[c]:seg_ptr[c + 1]]
            pts = np.stack([np.rint(0.5 * (rs[idx] + re[idx] - 1)), ry[idx]], 1).astype(np.int64)
            if cur and f[c, 0] - cur[-1][-1, 1] > p["bridge"]:
                parts.append(np.concatenate(cur))
                cur = []
            cur.append(pts)
        parts.append(np.concatenate(cur))
        out = []
        for q in parts:
            keep = rdp_mask(q[:, 0].astype(np.float64), q[:, 1].astype(np.float64), p["rdp_eps"])
            out.append(q[keep])
        curves.append((rows, out))
    curves.sort(key=lambda t: -t[0])
    return [c for _, c in curves[: p["max_curves"]]]


def warmup():
    """Compile every numba path once (call in the parent before forking workers: no cache races)."""
    seg = np.zeros((200, 40), np.uint8)
    seg[:, 20] = 1
    E0 = (np.array([0], np.int32), np.array([20], np.int16), np.array([20], np.int16), np.full((1, 8), 128, np.uint8), 24.0)
    K1 = np.ones_like(seg)
    link(seg)
    link(seg, None, K1)
    link(seg, None, None, E0, emb_w=1.0)
    link(seg, None, K1, E0, emb_w=1.0)
    link(seg, method="group")
    link(seg, None, None, E0, emb_w=1.0, method="group", grp_fill=50)
    link(seg, None, K1, E0, emb_w=1.0, method="group", grp_fill=50, grp_cap=1)
    link(seg, None, None, E0, emb_w=1.0, method="group", emb_split=1)


MAX_PART_PX = 1_900_000  # the metric rejects a gap-free part longer than 2,000,000 px


def to_json_curves(curves, dx=0, dy=0):
    """curves -> the submission's nested lists, with offsets added and a null inserted every MAX_PART_PX of length."""
    out = []
    for parts in curves:
        c = []
        for q in parts:
            if len(q) < 2:  # the metric rejects a part with fewer than two points
                continue
            if c:
                c.append(None)
            seg = np.diff(q, axis=0)
            run = 0.0
            for i, (x, y) in enumerate(q):
                if i:
                    run += float(np.hypot(*seg[i - 1]))
                    if run > MAX_PART_PX:
                        c.append(None)
                        run = 0.0
                c.append([int(x) + dx, int(y) + dy])
        if c:
            out.append(c)
    return out
