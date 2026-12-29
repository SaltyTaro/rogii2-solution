"""Section-boundary detector: the row where one log section of a scan ends and the next begins (main pass / repeat
section / second run; a ruled line or a blank band, the depth scale starts again, every curve ends). VM, CPU torch.

Annotators give every section its own zone rectangles and its own curves, so the training labels come free from the
zones of the 5,913 train wells: a boundary = rectangles end and others start right below (sections.zone_bounds).
Input: a full-width strip of the scan, 384 rows, grey, resized to 192 x 256. Output: P(boundary at the centre).

  python experiments/secdet.py build b01 b02 ...        strips of train batches -> $ROGII_MAIN/secdet/strips_<b>.npz
  python experiments/secdet.py train [--val b12]        ResNet-18 on all built batches but --val -> secdet/model.pt
  python experiments/secdet.py scan b12|test            P every 16 rows of every scan -> secdet/scan_<set>/<id>.npz
"""
import argparse
import glob
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MAIN = os.environ.get("ROGII_MAIN", "/data/rogii")
OUT = f"{MAIN}/secdet"
Image.MAX_IMAGE_PIXELS = None
SH, DS, SW = 384, 2, 256          # strip rows in the scan, row downscale, strip width after resizing
TH = SH // DS
STRIDE = int(os.environ.get("SEC_STRIDE", 16))
DENSE = os.environ.get("SEC_DENSE", "1") != "0"


def gray(path):
    im = Image.open(path)
    if im.mode != "L":
        im = im.convert("L")
    return np.asarray(im)


def small(G):
    """The scan at half the rows and SW columns (area means): a strip is TH consecutive rows of it."""
    H = G.shape[0]
    out = np.empty((max(1, H // DS), SW), np.uint8)
    step = 8192                                   # cv2 limits: resize in row blocks
    for r in range(0, H - H % DS, step):
        blk = G[r:min(r + step, H - H % DS)]
        out[r // DS:(r + len(blk)) // DS] = cv2.resize(blk, (SW, len(blk) // DS), interpolation=cv2.INTER_AREA)
    return out


def strip(D, y):
    """TH rows of D centred on scan row y (white outside the scan)."""
    r0 = int(y) // DS - TH // 2
    out = np.full((TH, SW), 255, np.uint8)
    a, b = max(r0, 0), min(r0 + TH, len(D))
    if b > a:
        out[a - r0:b - r0] = D[a:b]
    return out


def build_well(item):
    import sections as S
    wid, batch, cell, zone, seed = item
    path = f"{MAIN}/train_images_{batch}/{wid}.tif"
    try:
        D = small(gray(path))
    except Exception as e:  # noqa: BLE001
        return wid, None, repr(e)
    rng = np.random.default_rng(zlib.crc32(wid.encode()) + seed)
    z = np.asarray(json.loads(zone), float).reshape(-1, 4)
    zy0, zy1 = z[:, 1].min(), z[:, 3].max()
    zb = S.zone_bounds(zone)
    gb = S.gt_bands(cell)
    rows = []          # (row, label, kind, gap)
    ignore = []
    for a, b, _, _ in zb:
        L = b - a
        ignore.append((a - 70, b + 70))
        cs = [a + L / 2] if L <= 80 else [a + 20, b - 20]
        for c in cs:
            for j in range(3):
                rows.append((c + rng.uniform(-8, 8) if j else c, 1, "pos", L))
    near = lambda y: any(lo <= y <= hi for lo, hi in ignore)  # noqa: E731
    nulls = [g for g in gb if g["kind"] == "null" and not near((g["a"] + g["b"]) / 2)]
    for g in gb:
        if g["kind"] != "null":
            ignore.append((g["a"] - 70, g["b"] + 70))        # curves end here without a zone boundary: not a label
    for k in rng.permutation(len(nulls))[:4]:
        g = nulls[k]
        rows.append((rng.uniform(g["a"], g["b"]), 0, "null", g["len"]))
    lo, hi = zy0 + 200, zy1 - 200
    tries = 0
    n_rand = 0
    while hi > lo and n_rand < 5 and tries < 60:
        tries += 1
        y = rng.uniform(lo, hi)
        if not near(y):
            rows.append((y, 0, "rand", 0))
            n_rand += 1
    if not rows:
        return wid, None, "no rows"
    X = np.stack([strip(D, r[0]) for r in rows])
    meta = pd.DataFrame({"id": wid, "batch": batch, "row": [r[0] for r in rows], "y": [r[1] for r in rows],
                         "kind": [r[2] for r in rows], "gap": [r[3] for r in rows], "H": len(D) * DS})
    return wid, (X, meta), None


def cmd_build(a):
    os.makedirs(OUT, exist_ok=True)
    for batch in a.args:
        t0 = time.time()
        sol = pd.read_csv(f"{MAIN}/train_curves_{batch}.csv", dtype={"id": str})
        with Pool(a.jobs) as pool:
            res = pool.map(build_well, [(w, batch, c, z, 0) for w, c, z in zip(sol.id, sol.curves, sol.zone)], chunksize=2)
        ok = [r[1] for r in res if r[1] is not None]
        bad = [(r[0], r[2]) for r in res if r[1] is None]
        X = np.concatenate([o[0] for o in ok])
        meta = pd.concat([o[1] for o in ok], ignore_index=True)
        np.save(f"{OUT}/strips_{batch}.npy", X)
        meta.to_parquet(f"{OUT}/strips_{batch}.parquet")
        print(f"{batch}: {len(sol)} wells, strips {len(X)} (pos {int(meta.y.sum())} in {meta[meta.y == 1].id.nunique()} "
              f"wells, null {(meta.kind == 'null').sum()}, rand {(meta.kind == 'rand').sum()}), failed {len(bad)} "
              f"{bad[:3]}, {time.time() - t0:.0f} s", flush=True)


def model():
    import torch
    import torchvision
    m = torchvision.models.resnet18(weights=None)
    m.conv1 = torch.nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    m.fc = torch.nn.Linear(512, 1)
    return m


def augment(x, rng):
    """x: uint8 (TH, SW)."""
    if rng.random() < 0.5:
        x = x[:, ::-1]
    if rng.random() < 0.6:                       # a narrower or shifted field of view (crop / full scan / other tracks)
        w = int(SW * rng.uniform(0.55, 1.0))
        x0 = rng.integers(0, SW - w + 1)
        x = cv2.resize(np.ascontiguousarray(x[:, x0:x0 + w]), (SW, len(x)), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.3:                       # padded on a side (scans wider than their tracks)
        w = int(SW * rng.uniform(0.6, 0.95))
        y = np.full((len(x), SW), 255, np.uint8)
        x0 = rng.integers(0, SW - w + 1)
        y[:, x0:x0 + w] = cv2.resize(np.ascontiguousarray(x), (w, len(x)), interpolation=cv2.INTER_AREA)
        x = y
    x = x.astype(np.float32)
    if rng.random() < 0.15:                      # bilevel scans
        x = np.where(x < rng.uniform(140, 230), 0.0, 255.0).astype(np.float32)
    else:
        g = rng.uniform(0.6, 1.6)
        x = 255.0 * (x / 255.0) ** g
        x = np.clip((x - 255.0) * rng.uniform(0.7, 1.3) + 255.0 + rng.uniform(-12, 4), 0, 255)
    return np.ascontiguousarray(x)


def cmd_train(a):
    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    files = sorted(glob.glob(f"{OUT}/{a.src}_b*.npy"))
    Xs, Ms = [], []
    for f in files:
        Xs.append(np.load(f))
        Ms.append(pd.read_parquet(f.replace(".npy", ".parquet")))
    X = np.concatenate(Xs)
    meta = pd.concat(Ms, ignore_index=True)
    val = (meta.batch == a.val).values
    tr = np.flatnonzero(~val)
    va = np.flatnonzero(val)
    y = meta.y.values.astype(np.float32)
    print(f"train strips {len(tr)} (pos {int(y[tr].sum())}), val {a.val} {len(va)} (pos {int(y[va].sum())})", flush=True)

    class DS_(torch.utils.data.Dataset):
        def __init__(self, idx, aug):
            self.idx, self.aug = idx, aug

        def __len__(self):
            return len(self.idx)

        def __getitem__(self, k):
            i = self.idx[k]
            x = X[i]
            if len(x) > CROP:                      # mined strips: the centre moves by up to 16 scan rows
                m = (len(x) - CROP) // 2
                m += int(np.random.default_rng().integers(-8, 9)) if self.aug else 0
                x = x[m:m + CROP]
            if self.aug:
                x = augment(x, np.random.default_rng())
            else:
                x = x.astype(np.float32)
            return torch.from_numpy((x[None] / 255.0 - 0.8) / 0.3).float(), y[i]

    dl = torch.utils.data.DataLoader(DS_(tr, True), batch_size=a.bs, shuffle=True, num_workers=12, drop_last=True,
                                     persistent_workers=True)
    dv = torch.utils.data.DataLoader(DS_(va, False), batch_size=256, shuffle=False, num_workers=4)
    net = model()
    if a.init:
        net.load_state_dict(torch.load(f"{OUT}/model{a.init if a.init != 'base' else ''}.pt", map_location="cpu"))
    net = net.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
    pw = torch.tensor(float((1 - y[tr]).sum() / max(y[tr].sum(), 1)) ** 0.5)
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        tot = n = 0
        for xb, yb in dl:
            xb = xb.to(memory_format=torch.channels_last)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits(net, xb)[:, 0], yb, pos_weight=pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(xb)
            n += len(xb)
        net.eval()
        ps = []
        with torch.inference_mode():
            for xb, _ in dv:
                ps.append(torch.sigmoid(logits(net, xb.to(memory_format=torch.channels_last))[:, 0]).numpy())
        p = np.concatenate(ps)
        mv = meta.iloc[va]
        line = f"epoch {ep + 1}/{a.epochs} loss {tot / n:.4f}  val AUC {roc_auc_score(y[va], p):.4f} AP {average_precision_score(y[va], p):.4f}"
        for k in [q for q in ("null", "rand", "hard") if (mv.kind == q).any()]:
            line += f"  {k}: mean p {p[(mv.kind == k).values].mean():.3f} > .5: {(p[(mv.kind == k).values] > .5).mean():.3f}"
        line += f"  pos: > .5: {(p[(mv.kind == 'pos').values] > .5).mean():.3f}  ({time.time() - t0:.0f} s)"
        print(line, flush=True)
        torch.save(net.state_dict(), f"{OUT}/model{a.tag}.pt")
    mv = meta.iloc[va].copy()
    mv["p"] = p
    mv.to_parquet(f"{OUT}/val_{a.val}{a.tag}.parquet")
    pos = mv[mv.kind == "pos"]
    print("val positives by gap rows: share with p > .5:",
          pos.groupby(pd.cut(pos.gap, [-5, 6, 20, 80, 300, 2000])).p.agg(["size", lambda v: (v > .5).mean()]).round(3).to_dict("index"))


TALL = TH + 96                     # mined strips are taller than the model's input: room for context and jitter
CROP = TH + 64                     # what the encoder sees in training; the logit averages its centre TH // 32 feature
                                   # rows, as dense_scores does, so the zero padding at the edges stays outside


def logits(net, x):
    f = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    f = net.layer4(net.layer3(net.layer2(net.layer1(f)))).mean(dim=3)
    m = (f.shape[2] - TH // 32) // 2
    return net.fc(f[:, :, m:m + TH // 32].mean(dim=2))


def dense_scores(net, D, phases=(0, 16)):
    """P(boundary) along a downscaled scan D (h, SW) without re-reading every strip: the encoder runs on long chunks,
    its feature rows (one per 32 rows of D) are averaged over the TH // 32 rows a strip covers. One value per 32 rows
    of D and phase. Returns (scan rows of the strip centres, p), sorted."""
    import torch
    k = TH // 32
    pad = np.full((TH // 2, SW), 255, np.uint8)
    E = np.concatenate([pad, D, pad, np.full((64, SW), 255, np.uint8)])
    rows, ps = [], []
    chunk = 2048
    with torch.inference_mode():
        for ph in phases:
            s = ph
            while s + TH <= len(E):
                e = min(s + chunk, len(E))
                e = s + (e - s) // 32 * 32
                x = torch.from_numpy((E[s:e].astype(np.float32)[None, None] / 255.0 - 0.8) / 0.3)
                x = x.to(memory_format=torch.channels_last)
                f = net.maxpool(net.relu(net.bn1(net.conv1(x))))
                f = net.layer4(net.layer3(net.layer2(net.layer1(f)))).mean(dim=3)[0]          # (512, rows)
                g = f.unfold(1, k, 1).mean(dim=2).T                                            # (rows - k + 1, 512)
                ps.append(torch.sigmoid(net.fc(g)[:, 0]).numpy())
                rows.append((s + 32 * np.arange(len(g))) * DS)          # window start in E = strip centre in D
                if e + 32 > len(E):
                    break
                s = e - TH + 32
    rows, ps = np.concatenate(rows), np.concatenate(ps)
    o = np.argsort(rows, kind="stable")
    rows, ps = rows[o], ps[o]
    ok = rows < len(D) * DS
    return rows[ok].astype(np.int32), ps[ok]


def load_net(tag):
    import torch
    torch.set_num_threads(1)
    net = model()
    net.load_state_dict(torch.load(f"{OUT}/model{tag}.pt", map_location="cpu"))
    return net.eval().to(memory_format=torch.channels_last)


def tall(D, y):
    r0 = int(y) // DS - TALL // 2
    out = np.full((TALL, SW), 255, np.uint8)
    a, b = max(r0, 0), min(r0 + TALL, len(D))
    if b > a:
        out[a - r0:b - r0] = D[a:b]
    return out


def mine_well(item):
    """Positives (gap <= 300 rows), the detector's worst false alarms inside the zone, a few random strips."""
    import sections as S
    wid, batch, cell, zone, tag = item
    if "net" not in _NET:
        _NET["net"] = load_net(tag)
    try:
        D = small(gray(f"{MAIN}/train_images_{batch}/{wid}.tif"))
    except Exception as e:  # noqa: BLE001
        return wid, None, repr(e)
    rng = np.random.default_rng(zlib.crc32(wid.encode()) + 1)
    z = np.asarray(json.loads(zone), float).reshape(-1, 4)
    lo, hi = z[:, 1].min() + 200, z[:, 3].max() - 200
    zb = S.zone_bounds(zone)
    ignore = [(a - 120, b + 120) for a, b, _, _ in zb]
    ignore += [(g["a"] - 120, g["b"] + 120) for g in S.gt_bands(cell) if g["kind"] != "null"]
    rows = [((a + b) / 2 if b - a <= 80 else c, 1, "pos", b - a, 0.0)
            for a, b, _, _ in zb if b - a <= 300 for c in ([0] if b - a <= 80 else [a + 20, b - 20])]
    r, p = dense_scores(_NET["net"], D, phases=(int(rng.integers(0, 32)),))
    ok = (r > lo) & (r < hi)
    for a, b in ignore:
        ok &= (r < a) | (r > b)
    r, p = r[ok], p[ok]
    n_fa = int((p > 0.5).sum())
    taken = []
    for k in np.argsort(-p):                      # the strongest alarms, at least 200 rows apart
        if p[k] < 0.05 or len(taken) >= 10:
            break
        if all(abs(r[k] - t) > 200 for t in taken):
            taken.append(r[k])
            rows.append((float(r[k]), 0, "hard", 0, float(p[k])))
    for k in rng.permutation(len(r))[:3]:
        rows.append((float(r[k]), 0, "rand", 0, float(p[k])))
    if not rows:
        return wid, None, "no rows"
    X = np.stack([tall(D, q[0]) for q in rows])
    meta = pd.DataFrame({"id": wid, "batch": batch, "row": [q[0] for q in rows], "y": [q[1] for q in rows],
                         "kind": [q[2] for q in rows], "gap": [q[3] for q in rows], "p0": [q[4] for q in rows],
                         "n_fa": n_fa, "n_row": len(r)})
    return wid, (X, meta), None


def cmd_mine(a):
    for batch in a.args:
        t0 = time.time()
        sol = pd.read_csv(f"{MAIN}/train_curves_{batch}.csv", dtype={"id": str})
        items = [(w, batch, c, z, a.tag) for w, c, z in zip(sol.id, sol.curves, sol.zone)]
        with Pool(a.jobs) as pool:
            res = pool.map(mine_well, items, chunksize=1)
        ok = [r[1] for r in res if r[1] is not None]
        bad = [(r[0], r[2]) for r in res if r[1] is None]
        meta = pd.concat([o[1] for o in ok], ignore_index=True)
        np.save(f"{OUT}/mined_{batch}.npy", np.concatenate([o[0] for o in ok]))
        meta.to_parquet(f"{OUT}/mined_{batch}.parquet")
        w = meta.drop_duplicates("id")
        print(f"{batch}: strips {len(meta)} {meta.kind.value_counts().to_dict()}; false alarms > .5 per scored strip "
              f"{w.n_fa.sum() / w.n_row.sum():.4f}, in {(w.n_fa > 0).mean():.2f} of wells; failed {len(bad)} {bad[:2]}; "
              f"{time.time() - t0:.0f} s", flush=True)


_NET = {}


def scan_well(item):
    import torch
    wid, path, tag, which = item
    out = f"{OUT}/scan_{which}{tag}/{wid}.npz"
    if os.path.exists(out):
        return wid, 0
    if "net" not in _NET:
        _NET["net"] = load_net(tag)
    net = _NET["net"]
    try:
        G = gray(path)
    except Exception as e:  # noqa: BLE001
        print("FAILED", wid, repr(e), flush=True)
        return wid, -1
    H = G.shape[0]
    dark = (255 - G.mean(axis=1)).astype(np.uint8)            # mean darkness of every row (for snapping a cut)
    D = small(G)
    del G
    if DENSE:
        rows, p = dense_scores(net, D)
        np.savez_compressed(out, rows=rows, p=p.astype(np.float16), dark=dark, H=H)
        return wid, len(rows)
    rows = np.arange(0, H, STRIDE)
    ps = []
    with torch.inference_mode():
        for s in range(0, len(rows), 128):
            xb = np.stack([strip(D, r) for r in rows[s:s + 128]]).astype(np.float32)
            xb = torch.from_numpy((xb[:, None] / 255.0 - 0.8) / 0.3).to(memory_format=torch.channels_last)
            ps.append(torch.sigmoid(net(xb)[:, 0]).numpy())
    p = np.concatenate(ps)
    np.savez_compressed(out, rows=rows.astype(np.int32), p=p.astype(np.float16), dark=dark, H=H)
    return wid, len(rows)


def cmd_scan(a):
    which = a.args[0]
    if which == "test":
        ids = pd.read_csv(f"{MAIN}/sample_submission.csv", dtype={"id": str}).id
        paths = {}
        for d in ("test_images_01", "test_images_02"):
            for f in os.listdir(f"{MAIN}/{d}"):
                paths[f[:-4]] = f"{MAIN}/{d}/{f}"
        items = [(w, paths[w], a.tag, which) for w in ids]
    else:
        sol = pd.read_csv(f"{MAIN}/train_curves_{which}.csv", dtype={"id": str}, usecols=["id"])
        items = [(w, f"{MAIN}/train_images_{which}/{w}.tif", a.tag, which) for w in sol.id]
    os.makedirs(f"{OUT}/scan_{which}{a.tag}", exist_ok=True)
    sizes = [os.path.getsize(i[1]) for i in items]
    items = [items[k] for k in np.argsort(sizes)[::-1]]
    t0 = time.time()
    with Pool(a.jobs) as pool:
        n = 0
        for k, (wid, m) in enumerate(pool.imap_unordered(scan_well, items, chunksize=1)):
            n += max(m, 0)
            if (k + 1) % 100 == 0:
                print(f"{k + 1}/{len(items)} wells, {n} strips, {time.time() - t0:.0f} s", flush=True)
    print(f"== scan {which}: {len(items)} wells, {n} strips, {time.time() - t0:.0f} s -> {OUT}/scan_{which}{a.tag}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "mine", "train", "scan"])
    ap.add_argument("--src", default="strips")
    ap.add_argument("--init", default="")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--jobs", type=int, default=48)
    ap.add_argument("--val", default="b12")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=96)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    {"build": cmd_build, "mine": cmd_mine, "train": cmd_train, "scan": cmd_scan}[a.cmd](a)


if __name__ == "__main__":
    main()
