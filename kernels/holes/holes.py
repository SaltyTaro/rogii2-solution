"""Hole network: on which rows of a curve does the annotation have nothing?

The annotation follows a curve only where its own ink is visible: text, a thick grid line or another curve drawn over it for
more than 40 rows leaves a hole (no holes under 41 rows, thousands from 41 on). Our tracer runs through.

Input   640 rows of the strip around ONE curve (its path smoothed, +- 40 px; native resolution) + the path, hidden on some
        stretches (there the strip follows the chord). Training: the annotation's path, every hole hidden with random margins
        and as many annotated stretches hidden in the same way, so nothing but the picture tells them apart.
Output  P(no annotation here) per 4 rows; trained and used on the hidden rows only.
Use     our curves with rows hidden in two phases (200 of 320 rows), so every row is hidden at least once.

  HOLES_RUN=v1 python kernels/holes/holes.py                      tiles KAGGLE_INPUT/bXX.bin + .csv (experiments/holes_data.py)
  python kernels/holes/holes.py infer MODEL.pt SUB.csv.zip IMAGES OUT.zip     IMAGES = folders or tars with <id>.tif, comma separated
"""
import io
import json
import math
import os
import re
import sys
import tarfile
import time
import zipfile

import numpy as np
import pandas as pd

T, HW, PADW, BIN, EXT = 640, 40, 4, 4, 420         # rows, half width, spare columns for shifts, rows per output, rows looked at beyond
PERIOD, HIDE = 320, 200                             # use: rows hidden per period
NOP = 127


# --------------------------------------------------------------------------------------------- tiles (shared by training and use)
def sampled(p):
    """A polyline (n, 2) at steps of at most 1 px."""
    p = np.asarray(p, float)
    d = np.hypot(*np.diff(p, axis=0).T)
    s = np.r_[0, np.cumsum(d)]
    if s[-1] <= 0:
        return p[:1]
    t = np.linspace(0, s[-1], int(math.ceil(s[-1])) + 1)
    return np.column_stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])])


def rowpath(parts):
    """(first row, lo, hi): smallest / largest x of the curve per row, nan where it has no sample."""
    P = np.concatenate([sampled(p) for p in parts if len(p) > 1] or [np.zeros((0, 2))])
    if len(P) < 2:
        return 0, np.zeros(0), np.zeros(0)
    r = np.rint(P[:, 1]).astype(int)
    r0, n = r.min(), np.ptp(r) + 1
    lo, hi = np.full(n, np.inf), np.full(n, -np.inf)
    np.minimum.at(lo, r - r0, P[:, 0])
    np.maximum.at(hi, r - r0, P[:, 0])
    m = ~np.isfinite(lo)
    lo[m] = hi[m] = np.nan
    return int(r0), lo, hi


def cut(a, r0, y0, y1, fill=np.nan):
    """a (rows from r0 on) on the rows y0 .. y1 - 1."""
    out = np.full(y1 - y0, fill, dtype=float)
    i, j = max(y0, r0), min(y1, r0 + len(a))
    if j > i:
        out[i - y0:j - y0] = a[i - r0:j - r0]
    return out


def tile(A, lo, hi, hid, y0):
    """lo, hi, hid: rows y0 - EXT .. y0 + T + EXT (lo / hi nan = no path). -> strip (T, 2 (HW + PADW), 3), path (T, 2) int8"""
    H, Wd = A.shape[:2]
    mid = np.where(hid, np.nan, (lo + hi) / 2)
    ok = np.isfinite(mid)
    if not ok.any():
        return None
    k = np.arange(len(mid))
    c = np.interp(k, k[ok], mid[ok])
    c = np.convolve(np.pad(c, 20, mode="edge"), np.ones(41) / 41, "valid")[EXT:EXT + T]
    ci = np.rint(c).astype(int)
    w = HW + PADW
    x = ci[:, None] + np.arange(-w, w)[None]
    y = np.arange(y0, y0 + T)
    m = (x >= 0) & (x < Wd) & ((y >= 0) & (y < H))[:, None]
    s = np.where(m[:, :, None], A[np.clip(y, 0, H - 1)[:, None], np.clip(x, 0, Wd - 1)], 255).astype(np.uint8)
    a, b, h = lo[EXT:EXT + T], hi[EXT:EXT + T], hid[EXT:EXT + T]
    no = h | ~np.isfinite(a)
    p = np.full((T, 2), NOP, np.int8)
    p[:, 0] = np.where(no, NOP, np.clip(np.rint(np.where(no, 0, a) - ci + w), -100, 2 * w + 5)).astype(np.int8)
    p[:, 1] = np.where(no, -NOP, np.clip(np.rint(np.where(no, 0, b) - ci + w), -100, 2 * w + 5)).astype(np.int8)
    return s, p


# --------------------------------------------------------------------------------------------------------------------- model
def main_imports():
    global torch, nn, F, timm, cv2
    import cv2
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    globals().update(cv2=cv2, timm=timm, torch=torch, nn=nn, F=F)


def make_net(name, dim=192, pretrained=True, Q=4):
    class HoleNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = timm.create_model(name, features_only=True, pretrained=pretrained, in_chans=5)
            ch = self.enc.feature_info.channels()
            self.lat = nn.ModuleList([nn.Conv1d(2 * Q * c, dim, 1) for c in ch])
            body = []
            for d in (1, 2, 4, 8, 16, 1):
                body += [nn.Conv1d(dim, dim, 5, padding=2 * d, dilation=d), nn.GroupNorm(8, dim), nn.GELU()]
            self.body = nn.Sequential(*body)
            self.head = nn.Conv1d(dim, 1, 1)
            nn.init.constant_(self.head.bias, -1.0)
            self.register_buffer("mean", torch.tensor([.485, .456, .406, 0., 0.]).view(1, 5, 1, 1))
            self.register_buffer("std", torch.tensor([.229, .224, .225, .5, .5]).view(1, 5, 1, 1))

        def forward(self, x):
            n = x.shape[2] // BIN
            x = F.interpolate((x - self.mean) / self.std, scale_factor=(1, 2), mode="nearest")
            s = 0
            for lat, g in zip(self.lat, self.enc(x)):
                v = torch.cat([F.adaptive_avg_pool2d(g, (g.shape[2], Q)), F.adaptive_max_pool2d(g, (g.shape[2], Q))], 1).permute(0, 1, 3, 2).flatten(1, 2)
                s = s + F.interpolate(lat(v), size=n, mode="linear", align_corners=False)
            return self.head(self.body(s))[:, 0]
    return HoleNet()


def build(s, p, h, shift):
    """Device tensors: strip (B, T, W, 3) uint8, path (B, T, 2) int8, hidden (B, T) -> (B, 5, T, 2 HW) in 0..1."""
    B, _, Wt, _ = s.shape
    x = s.permute(0, 3, 1, 2).float() / 255
    col = torch.arange(Wt, device=s.device)[None, None]
    pm = ((col >= p[:, :, :1].float() - .5) & (col <= p[:, :, 1:].float() + .5)).float()[:, None]
    x = torch.cat([x, pm, h.float()[:, None, :, None].expand(B, 1, T, Wt)], 1)
    i = (shift[:, None] + torch.arange(2 * HW, device=s.device)[None])[:, None, None].expand(B, 5, T, 2 * HW)
    return torch.gather(x, 3, i)


# ------------------------------------------------------------------------------------------------------------------ training
BASE = dict(model="convnext_tiny.fb_in22k_ft_in1k", hours=1.2, batch=64, lr=2e-4, wd=.05, dim=192, workers=14, ema=.9995, val="b12", seed=0, val_every=.25)
CFG = dict(v1=BASE, smoke=BASE | dict(model="convnext_atto.d2_in1k", hours=.02, batch=16, workers=4, limit=600, val_every=.1))


def train():
    main_imports()
    RUN, IN, OUT = os.environ.get("HOLES_RUN", "smoke"), os.environ.get("KAGGLE_INPUT", "data_in"), os.environ.get("KAGGLE_OUT", "out")
    cfg = CFG[RUN]
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["seed"])
    Mt = pd.concat([pd.read_csv(f"{IN}/{f}", dtype={"id": str}).assign(batch=f[:-4]) for f in sorted(os.listdir(IN)) if re.match(r"b\d\d\.csv$", f)], ignore_index=True)
    if cfg.get("limit"):
        Mt = Mt.sample(frac=1, random_state=0).groupby("batch").head(cfg["limit"]).reset_index(drop=True)
    tr, va = np.flatnonzero(Mt.batch != cfg["val"]), np.flatnonzero(Mt.batch == cfg["val"])
    if not len(tr):
        ids = Mt.id.unique()
        tr, va = np.flatnonzero(Mt.id.isin(ids[::2])), np.flatnonzero(~Mt.id.isin(ids[::2]))
    print(f"{RUN}: {len(Mt)} tiles, train {len(tr)}, val {len(va)}, device {dev}", flush=True)
    W2 = 2 * (HW + PADW)

    class Tiles(torch.utils.data.Dataset):
        def __init__(self, idx):
            self.idx, self.f = idx, {}

        def __len__(self):
            return len(self.idx)

        def __getitem__(self, k):
            r = Mt.iloc[self.idx[k]]
            if r.batch not in self.f:
                self.f[r.batch] = np.memmap(f"{IN}/{r.batch}.bin", np.uint8, "r")
            b = self.f[r.batch]
            s = cv2.imdecode(np.asarray(b[r.off:r.off + r.len]), cv2.IMREAD_COLOR)[:, :, ::-1]
            q = np.asarray(b[r.off + r.len:r.off + r.len + 4 * T])
            p, h, y = q[:2 * T].view(np.int8).reshape(T, 2), q[2 * T:3 * T], q[3 * T:].view(np.int8)
            return torch.from_numpy(np.ascontiguousarray(s)), torch.from_numpy(p.copy()), torch.from_numpy(h.copy()), torch.from_numpy(y.copy())

    gen = torch.Generator(device=dev).manual_seed(cfg["seed"])

    def prep(b, aug):
        s, p, h, y = (v.to(dev, non_blocking=True) for v in b)
        B = len(s)
        x = build(s, p, h, torch.randint(0, 2 * PADW + 1, (B,), device=dev, generator=gen) if aug else torch.full((B,), PADW, device=dev))
        t = y.view(B, -1, BIN).float()
        hb = h.view(B, -1, BIN).float().mean(2)
        lab = torch.where((t == 1).all(2), 1., torch.where((t == 0).all(2), 0., -1.))
        w = (hb > .9) & (lab >= 0)                                       # hidden rows with a clear label
        if aug:
            r = lambda lo, hi, *q: torch.rand(B, *q, device=dev, generator=gen) * (hi - lo) + lo  # noqa: E731
            k = lambda q: (r(0, 1) < q)[:, None, None, None]  # noqa: E731
            u = lambda lo, hi: r(lo, hi)[:, None, None, None]  # noqa: E731
            f = r(0, 1) < .5
            x = torch.where(f[:, None, None, None], x.flip(3), x)
            f = r(0, 1) < .4
            x = torch.where(f[:, None, None, None], x.flip(2), x)
            lab, w = torch.where(f[:, None], lab.flip(1), lab), torch.where(f[:, None], w.flip(1), w)
            c = x[:, :3]
            g = c.mean(1, keepdim=True).expand_as(c)
            c = torch.where(k(.12), g, c)
            c = torch.where(k(.12), ((g - u(.45, .8)) * u(3, 20) + .5).clamp(0, 1), c)
            pr = torch.stack([torch.randperm(3, device=dev, generator=gen) for _ in range(B)])
            c = torch.where(k(.3), torch.gather(c, 1, pr[:, :, None, None].expand_as(c)), c)
            c = c.clamp(1e-4, 1) ** u(.7, 1.5)
            c = (1 - (1 - c) * u(.7, 1.25) - u(0, .05)).clamp(0, 1)
            x = torch.cat([c, x[:, 3:]], 1)
        return x, lab, w

    def auc(s, y):
        o = np.argsort(s)
        y = y[o].astype(bool)
        return float(((np.arange(1, len(y) + 1) * y).sum() - y.sum() * (y.sum() + 1) / 2) / max(y.sum() * (~y).sum(), 1))

    @torch.inference_mode()
    def evaluate(net):
        net.eval()
        P, Y = [], []
        for b in dv:
            x, lab, w = prep(b, False)
            with torch.autocast(dev, torch.bfloat16):
                z = net(x)
            P.append(torch.sigmoid(z.float())[w].cpu().numpy())
            Y.append(lab[w].cpu().numpy())
        p, y = np.concatenate(P), np.concatenate(Y)
        out = dict(auc=auc(p, y), base=float(y.mean()), n=len(y))
        for q in (.5, .7, .9):
            m = p >= q
            out[f"p{int(q * 100)}"], out[f"r{int(q * 100)}"] = float(y[m].mean()) if m.any() else 0., float(y[m].sum() / max(y.sum(), 1))
        return out

    L = lambda idx, t: torch.utils.data.DataLoader(Tiles(idx), batch_size=cfg["batch"], num_workers=cfg["workers"], drop_last=t, pin_memory=dev == "cuda", prefetch_factor=4)  # noqa: E731
    dv = L(va, False)
    net, ema = make_net(cfg["model"], cfg["dim"]).to(dev), make_net(cfg["model"], cfg["dim"], False).to(dev)
    ema.load_state_dict(net.state_dict())
    enc = [p for n, p in net.named_parameters() if n.startswith("enc.")]
    new = [p for n, p in net.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([dict(params=enc, lr=cfg["lr"]), dict(params=new, lr=3 * cfg["lr"])], weight_decay=cfg["wd"])
    base = [g["lr"] for g in opt.param_groups]
    budget, done, step, log, ck = cfg["hours"] * 3600, 0., 0, [], f"{OUT}/resume.pt"
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev, weights_only=False)
        net.load_state_dict(s["net"]), ema.load_state_dict(s["ema"]), opt.load_state_dict(s["opt"])
        done, step, log = s["done"], s["step"], s["log"]
        print(f"resumed at {done / 3600:.2f} h, step {step}", flush=True)
    rng = np.random.default_rng(cfg["seed"] + int(time.time()) % 1000)
    t0, lastv, lastc, acc, k = time.time() - done, done, time.time(), 0., 0
    say = lambda a, d: print(a, " ".join(f"{x} {v:.4f}" if isinstance(v, float) else f"{x} {v}" for x, v in d.items()), flush=True)  # noqa: E731
    while time.time() - t0 < budget:
        for b in L(rng.permutation(tr)[:64000], True):
            el = time.time() - t0
            if el > budget:
                break
            f = min((step + 1) / 300, 1) * (.5 * (1 + math.cos(math.pi * min(el / budget, 1))) + .01)
            for q, v in zip(opt.param_groups, base):
                q["lr"] = v * f
            net.train()
            x, lab, w = prep(b, True)
            with torch.autocast(dev, torch.bfloat16):
                z = net(x)
            loss = F.binary_cross_entropy_with_logits(z.float()[w], lab[w]) if w.any() else z.sum() * 0
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)):
                opt.step()
            step += 1
            d = min(cfg["ema"], (1 + step) / (10 + step))
            with torch.no_grad():
                a, v = list(ema.state_dict().values()), list(net.state_dict().values())
                torch._foreach_lerp_([u for u in a if u.dtype.is_floating_point], [u for u in v if u.dtype.is_floating_point], 1 - d)
            acc += loss.item()
            k += 1
            if step % 200 == 0 or (cfg.get("limit") and step % 10 == 0):
                print(f"step {step} {el / 3600:.2f} h  loss {acc / k:.4f}  {step * cfg['batch'] / max(el, 1):.0f} tiles/s", flush=True)
                acc, k = 0., 0
            if el - lastv > cfg["val_every"] * 3600:
                lastv = el
                log.append(dict(h=el / 3600, step=step, **evaluate(ema)))
                say("VAL", log[-1])
                pd.DataFrame(log).to_csv(f"{OUT}/log.csv", index=False)
            if time.time() - lastc > 600:
                lastc = time.time()
                torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), done=el, step=step, log=log), ck + ".tmp")
                os.replace(ck + ".tmp", ck)
    log.append(dict(h=(time.time() - t0) / 3600, step=step, **evaluate(ema)))
    say("FINAL VAL", log[-1])
    pd.DataFrame(log).to_csv(f"{OUT}/log.csv", index=False)
    torch.save(dict(name=cfg["model"], dim=cfg["dim"], state={a: b.half() if b.dtype.is_floating_point else b for a, b in ema.state_dict().items()}), f"{OUT}/holes.pt.tmp")
    os.replace(f"{OUT}/holes.pt.tmp", f"{OUT}/holes.pt")
    if os.path.exists(ck):
        os.remove(ck)
    json.dump(dict(run=RUN, cfg=cfg), open(f"{OUT}/done.json", "w"))
    print("DONE", flush=True)


# ----------------------------------------------------------------------------------------------------------------- use
def parse(cell):
    out = []
    for c in json.loads(cell) if isinstance(cell, str) else []:
        parts, cur = [], []
        for p in c + [None]:
            if p is None:
                if len(cur) > 1:
                    parts.append(np.asarray(cur, float))
                cur = []
            else:
                cur.append(p)
        out.append(parts)
    return out


def find_images(where):
    """{id: opener}; tars are read through their index, one handle per process."""
    out = {}
    for d in where.split(","):
        if d.endswith(".tar"):
            with tarfile.open(d) as t:
                out.update({os.path.basename(m.name)[:-4]: (d, m.offset_data, m.size) for m in t if m.name.endswith(".tif")})
        else:
            for r, _, fs in os.walk(d):
                out.update({f[:-4]: (f"{r}/{f}", 0, -1) for f in fs if f.endswith(".tif")})
    return out


def read_image(a):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    f, off, size = a
    with open(f, "rb") as h:
        h.seek(off)
        return np.asarray(Image.open(io.BytesIO(h.read(size) if size >= 0 else h.read())).convert("RGB"))


def well_tiles(A, curves):
    """Yields (slot, y0, phase, strip, path, hidden) for every curve of a well."""
    for k, parts in enumerate(curves):
        r0, lo, hi = rowpath(parts)
        if len(lo) < 41:
            continue
        for y0 in range(r0 - 80, r0 + len(lo), T - 160):
            a, b = cut(lo, r0, y0 - EXT, y0 + T + EXT), cut(hi, r0, y0 - EXT, y0 + T + EXT)
            if np.isfinite(a[EXT + 80:EXT + T - 80]).sum() < 8:
                continue
            rows = np.arange(y0 - EXT, y0 + T + EXT)
            for ph in (0, 1):
                hid = ((rows - r0 + ph * (PERIOD // 2)) % PERIOD) < HIDE
                t = tile(A, a, b, hid, y0)
                if t is not None:
                    yield k, y0, ph, t[0], t[1], hid[EXT:EXT + T]


def infer(model, sub, images, out, batch=256, workers=14):
    main_imports()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(model, map_location="cpu", weights_only=False)
    net = make_net(ck["name"], ck["dim"], False)
    net.load_state_dict({a: b.float() if b.dtype.is_floating_point else b for a, b in ck["state"].items()})
    net = net.to(dev).eval()
    S = pd.read_csv(sub, dtype={"id": str})
    where = find_images(images)
    items = sorted([(w, c) for w, c in zip(S.id, S.curves) if isinstance(c, str) and w in where], key=lambda q: -len(q[1]))
    print(f"{sub}: {len(items)} wells of {len(S)}", flush=True)
    del S

    class Wells(torch.utils.data.IterableDataset):
        def __iter__(self):
            i = torch.utils.data.get_worker_info()
            i, n = (i.id, i.num_workers) if i else (0, 1)
            for w, c in items[i::n]:
                C = parse(c)
                A = read_image(where[w])
                buf = []
                for q in well_tiles(A, C):
                    buf.append(q)
                    if len(buf) == batch:
                        yield self.pack(w, buf)
                        buf = []
                if buf:
                    yield self.pack(w, buf)

        @staticmethod
        def pack(w, b):
            return w, np.array([q[:3] for q in b]), torch.from_numpy(np.stack([q[3] for q in b])), torch.from_numpy(np.stack([q[4] for q in b])), torch.from_numpy(np.stack([q[5] for q in b]))
    got, t0, n, last = {}, time.time(), 0, 0
    dl = torch.utils.data.DataLoader(Wells(), batch_size=None, num_workers=workers, prefetch_factor=4 if workers else None)
    with torch.inference_mode():
        for w, key, s, p, h in dl:
            x = build(s.to(dev, non_blocking=True), p.to(dev), h.to(dev), torch.full((len(s),), PADW, device=dev))
            with torch.autocast(dev, torch.bfloat16):
                z = torch.sigmoid(net(x).float()) / 2 + torch.sigmoid(net(x.flip(3)).float()) / 2
            got.setdefault(w, []).append((key, (z * 255).round().byte().cpu().numpy()))
            n += len(s)
            if n - last > 50000:
                last = n
                print(f"{n} tiles, {len(got)} wells, {time.time() - t0:.0f} s", flush=True)
    with zipfile.ZipFile(out + ".part", "w") as f:                          # per well: key (slot, y0, phase), P (tiles, T / BIN)
        for w, v in got.items():
            b = io.BytesIO()
            np.savez_compressed(b, key=np.concatenate([q[0] for q in v]).astype(np.int32), P=np.concatenate([q[1] for q in v]))
            f.writestr(f"{w}.npz", b.getvalue())
    os.replace(out + ".part", out)
    print(f"{out}: {n} tiles of {len(got)} wells in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    infer(*sys.argv[2:6]) if sys.argv[1:2] == ["infer"] else train()
