"""Zone network: which tracks of a log scan did an annotator work in, and where exactly are the track borders.

The metric scores only the tracks in which at least one curve was traced (rectangles = the track's scale limits + 25 px).
A curve of an UNANNOTATED track that comes within 25 px of an annotated neighbour counts as a whole extra curve.

Input   3,072 rows of the full-width scan, 1/4 in y, 1/2 in x: 768 x 1,024 (experiments/zonenet_data.py).
Output  per block of 256 scan rows and per 2 scan px in x: P(column lies in the zone), P(left edge), P(right edge) of a
        zone rectangle; per cell of 16 rows x 4 px: P(an annotated curve passes).
Model   ImageNet ConvNeXt, a small transformer over the stride-32 map (whole-tile context), FPN, a full-width-resolution
        branch for the thin vertical lines, rows pooled per block.
Labels  the annotators' rectangles and polylines. Blocks outside the annotated depth range are ignored, so the zone
        output reads "given that this depth is scored, was this track annotated".

  ZONENET_RUN=v1 python kernels/zonenet/zonenet.py      inputs KAGGLE_INPUT/<batch>.bin + .csv, out KAGGLE_OUT
  python kernels/zonenet/zonenet.py infer MODEL.pt DIR OUTDIR      whole scans (tiles of zonenet_data.py --scan): one
        npz per well: zone, left, right (uint8, blocks of 256 rows x 2 px), curve (uint8, 16 rows x 4 px), H, W
"""
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

RUN = os.environ.get("ZONENET_RUN", "smoke")
IN = os.environ.get("KAGGLE_INPUT", "data_in")
OUT = os.environ.get("KAGGLE_OUT", "out")
BASE = dict(model="convnext_tiny.fb_in22k_ft_in1k", hours=2.2, batch=16, lr=2e-4, wd=0.05, dim=160, workers=14, sigma=1.5,
            ema=0.9995, val="b12", seed=0, val_every=0.37, w_curve=8.0, w_edge=1.0)
CFG = dict(v1=BASE, v2=BASE | dict(model="convnext_small.fb_in22k_ft_in1k", seed=1, hours=3.0, batch=12),
           smoke=BASE | dict(model="convnext_atto.d2_in1k", hours=0.06, batch=4, workers=4, limit=240, val_every=0.05))
TR, DY, DX = 3072, 4, 2                         # scan rows per tile; scan rows / px per input pixel
H, W = TR // DY, 1024
NB, BR = 12, 16                                 # blocks per tile, curve-raster rows per block
CW = 512                                        # curve-raster columns (4 scan px)


class Conv(nn.Sequential):
    def __init__(self, a, b, k=3, d=1):
        k = (k, k) if isinstance(k, int) else k
        d = (d, d) if isinstance(d, int) else d
        super().__init__(nn.Conv2d(a, b, k, padding=(k[0] // 2 * d[0], k[1] // 2 * d[1]), dilation=d), nn.GroupNorm(8, b), nn.GELU())


class ZoneNet(nn.Module):
    def __init__(self, name, dim=160, pretrained=True):
        super().__init__()
        self.enc = timm.create_model(name, features_only=True, pretrained=pretrained)
        ch = self.enc.feature_info.channels()
        self.lat = nn.ModuleList([nn.Conv2d(c, dim, 1) for c in ch])
        self.smooth = nn.ModuleList([Conv(dim, dim) for _ in ch[:-1]])
        self.tok = nn.Conv2d(ch[-1], 256, 1)
        self.pos = nn.Parameter(torch.zeros(1, 256, H // 32, W // 32))
        nn.init.trunc_normal_(self.pos, std=.02)
        layer = nn.TransformerEncoderLayer(256, 8, 768, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.ctx = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        self.untok = nn.Conv2d(256, dim, 1)
        self.f1 = nn.Sequential(nn.Conv2d(3, 32, (7, 3), (4, 1), (3, 1)), nn.GroupNorm(8, 32), nn.GELU())
        self.f2 = nn.Sequential(nn.Conv2d(32, 64, (7, 3), (4, 1), (3, 1)), nn.GroupNorm(8, 64), nn.GELU())
        self.zin = nn.Conv2d(2 * dim, dim, 1)
        self.fin = nn.Conv2d(128, dim, 1)
        self.body = nn.Sequential(*[Conv(dim, dim, (3, 7), (1, d)) for d in (1, 2, 4, 8, 16, 1)])
        self.zone = nn.Conv2d(dim, 1, 1)
        self.edge = nn.Conv2d(dim, 2, 1)
        nn.init.constant_(self.edge.bias, -4.0)
        self.cbody = nn.Sequential(Conv(dim + 32, 64), Conv(64, 64))
        self.curve = nn.Conv2d(64, 1, 1)
        nn.init.constant_(self.curve.bias, -3.0)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        """x: (B, 3, 768, 1024) in 0..1 -> zone (B, NB, W), edges (B, 2, NB, W), curve (B, 192, 512): logits."""
        x = (x - self.mean) / self.std
        fs = self.enc(x)
        t = self.tok(fs[-1]) + self.pos
        b, c, h, w = t.shape
        t = self.ctx(t.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(b, c, h, w)
        p = self.lat[-1](fs[-1]) + self.untok(t)
        for k in range(len(fs) - 2, -1, -1):
            p = self.smooth[k](self.lat[k](fs[k]) + F.interpolate(p, size=fs[k].shape[2:], mode="nearest"))
        f1 = self.f1(x)                                              # (B, 32, 192, 1024)
        f2 = self.f2(f1)                                             # (B, 64, 48, 1024)

        def blocks(g):
            r = g.shape[2] // NB
            return torch.cat([F.avg_pool2d(g, (r, 1)), F.max_pool2d(g, (r, 1))], 1)

        z = F.interpolate(self.zin(blocks(p)), size=(NB, W), mode="bilinear", align_corners=False) + self.fin(blocks(f2))
        z = self.body(z)
        u = F.interpolate(p, size=(H // 4, CW), mode="bilinear", align_corners=False)
        c = self.curve(self.cbody(torch.cat([u, F.avg_pool2d(f1, (1, 2))], 1)))
        return self.zone(z)[:, 0], self.edge(z), c[:, 0]


class Tiles(torch.utils.data.Dataset):
    def __init__(self, meta, idx):
        self.m, self.idx, self.f = meta, idx, {}

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        r = self.m.iloc[self.idx[k]]
        if r.batch not in self.f:
            self.f[r.batch] = np.memmap(f"{IN}/{r.batch}.bin", np.uint8, "r")
        b = self.f[r.batch]
        im = cv2.imdecode(np.asarray(b[r.off:r.off + r.len]), cv2.IMREAD_COLOR)[:, :, ::-1]
        ma = cv2.imdecode(np.asarray(b[r.moff:r.moff + r.mlen]), cv2.IMREAD_GRAYSCALE)
        x = np.full((H, W, 3), 255, np.uint8)
        x[:, :im.shape[1]] = im[:, :W]
        z = np.full((24, 4), 1e6, np.float32)
        for i, q in enumerate(json.loads(r.rects)[:24]):
            z[i] = q
        return (torch.from_numpy(x).permute(2, 0, 1), torch.from_numpy(z), torch.from_numpy((ma > 0).astype(np.uint8)),
                torch.tensor(float(min(r.w, W) * DX)), int(self.idx[k]))


def augment(x, z, m, wid, train, gen):
    """GPU. Small scale / shift changes (the 25 px margin is absolute: +-4 % in x), colours; rectangles move along."""
    B = len(x)
    x = x.float() / 255
    m = m.float()
    if not train:
        return x, z, m, torch.stack([torch.zeros_like(wid), wid], 1)
    r = lambda lo, hi: torch.rand(B, device=x.device, generator=gen) * (hi - lo) + lo  # noqa: E731
    one = torch.ones(B, device=x.device)
    geo = r(0, 1) < .7
    sx, sy = torch.where(geo, r(.96, 1.04), one), torch.where(geo, r(.85, 1.15), one)      # input px per output px
    room = (W * DX - wid).clamp(min=0)
    x0 = torch.where(geo, -r(-.3, 1) .clamp(min=0) * room.clamp(max=400) / DX + r(-12, 12), 0 * one)
    y0 = torch.where(geo, r(-60, 60), 0 * one)
    ty, tx = torch.meshgrid(torch.arange(H, device=x.device) + .5, torch.arange(W, device=x.device) + .5, indexing="ij")
    gy = (y0[:, None, None] + ty[None] * sy[:, None, None]) / H * 2 - 1
    gx = (x0[:, None, None] + tx[None] * sx[:, None, None]) / W * 2 - 1
    x = 1 - F.grid_sample(1 - x, torch.stack([gx, gy], -1), mode="bilinear", padding_mode="zeros", align_corners=False)
    g2 = torch.stack([gx[:, 2::4, 1::2], gy[:, 2::4, 1::2]], -1)
    m = (F.grid_sample(m[:, None], g2, mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0] > .35).float()
    z = z.clone()
    z[..., 0::2] = (z[..., 0::2] - (x0 * DX)[:, None, None]) / sx[:, None, None]
    z[..., 1::2] = (z[..., 1::2] - (y0 * DY)[:, None, None]) / sy[:, None, None]
    span = torch.stack([-x0 * DX / sx, (wid - x0 * DX) / sx], 1)
    c = lambda p: (r(0, 1) < p)[:, None, None, None]  # noqa: E731
    v = lambda lo, hi: r(lo, hi)[:, None, None, None]  # noqa: E731
    g = x.mean(1, keepdim=True).expand_as(x)
    x = torch.where(c(.22), g, x)
    x = torch.where(c(.15), ((g - v(.45, .8)) * v(3, 20) + .5).clamp(0, 1), x)
    perm = torch.stack([torch.randperm(3, device=x.device, generator=gen) for _ in range(B)])
    x = torch.where(c(.15), torch.gather(x, 1, perm[:, :, None, None].expand_as(x)), x)
    x = x.clamp(1e-4, 1) ** v(.7, 1.5)
    x = (1 - (1 - x) * v(.7, 1.25) - v(0, .05)).clamp(0, 1)
    x = torch.where(c(.25), (x + torch.randn_like(x) * v(0, .05)).clamp(0, 1), x)
    return x, z, m, span


def targets(z, span, sigma):
    """zone (B, NB, W) soft, block validity (B, NB), heat / hit / mask of the edges (B, 2, NB, W), valid raster rows."""
    ys = (torch.arange(NB * BR, device=z.device) + .5) * TR / (NB * BR)
    xs = (torch.arange(W, device=z.device) + .5) * DX
    ry = ((ys >= z[:, :, 1, None]) & (ys <= z[:, :, 3, None])).float()                       # (B, R, 192)
    rx = ((xs >= z[:, :, 0, None]) & (xs <= z[:, :, 2, None])).float()                       # (B, R, W)
    ins = (torch.einsum("bry,brx->byx", ry, rx) > 0).float()                                 # (B, 192, W)
    vr = ry.amax(1)                                                                          # (B, 192)
    B = len(z)
    n = vr.view(B, NB, BR).sum(2)
    zone = (ins * vr[:, :, None]).view(B, NB, BR, W).sum(2) / n.clamp(min=1)[:, :, None]
    cov = ry.view(B, -1, NB, BR).mean(3)                                                     # (B, R, NB)
    heat, hit, ign = [], [], []
    for k in (0, 2):
        d = (xs - z[:, :, k, None]).abs()                                                    # (B, R, W)
        e = torch.exp(-(d / DX) ** 2 / (2 * sigma ** 2))
        heat.append(torch.einsum("brx,brn->bnrx", e, (cov >= .5).float()).amax(2))
        hit.append((torch.einsum("brx,brn->bnx", (d <= DX / 2).float(), (cov >= .5).float()) > 0))
        ign.append((torch.einsum("brx,brn->bnx", (d <= 8 * DX).float(), ((cov > 0) & (cov < .5)).float()) > 0))
    inside = ((xs >= span[:, :1]) & (xs <= span[:, 1:]))                                     # columns of the scan
    heat, hit = torch.stack(heat, 1), torch.stack(hit, 1)
    ok = (n >= BR / 2)[:, None, :, None] & (~torch.stack(ign, 1) | (heat > .05))
    return zone, n >= BR / 2, heat, hit, ok, vr, inside


def losses(out, z, m, span, cfg):
    zl, el, cl = (o.float() for o in out)
    zone, bok, heat, hit, ok, vr, inside = targets(z, span, cfg["sigma"])
    w = bok[:, :, None].float() * (inside[:, None].float() * .95 + .05)
    lz = (F.binary_cross_entropy_with_logits(zl, zone, reduction="none") * w).sum() / w.sum().clamp(min=1)
    p = torch.sigmoid(el)
    pos = -((1 - p) ** 2) * F.logsigmoid(el) * hit
    neg = -((1 - heat) ** 4) * p ** 2 * F.logsigmoid(-el) * (~hit)
    le = ((pos + neg) * ok).sum() / (hit & ok).sum().clamp(min=1)
    v = vr[:, :, None]
    lc = (F.binary_cross_entropy_with_logits(cl, m, reduction="none") * v).sum() / (v.sum() * CW).clamp(min=1)
    return lz + cfg["w_edge"] * le + cfg["w_curve"] * lc, (lz.item(), le.item(), lc.item())


def auc(s, y):
    o = np.argsort(s, kind="stable")
    y = y[o]
    n1, n0 = y.sum(), (1 - y).sum()
    return float(((np.arange(1, len(y) + 1) * y).sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


@torch.inference_mode()
def evaluate(net, dl, cfg, dev):
    net.eval()
    tot, n = np.zeros(3), 0
    recP, gapP, hits, errs, cs, cy = [], [], [], [], [], []
    npos = 0
    for x, z, m, wid, _ in dl:
        x, z, m, span = augment(x.to(dev), z.to(dev), m.to(dev), wid.to(dev), False, None)
        with torch.autocast("cuda" if dev == "cuda" else "cpu", torch.bfloat16):
            out = net(x)
        _, parts = losses(out, z, m, span, cfg)
        tot += np.array(parts) * len(x)
        n += len(x)
        zone, bok, _, _, _, vr, inside = targets(z, span, cfg["sigma"])
        P = torch.sigmoid(out[0].float()).cpu().numpy()
        E = torch.sigmoid(out[1].float()).cpu().numpy()
        Z, bok, inside, zz = zone.cpu().numpy(), bok.cpu().numpy(), inside.cpu().numpy(), z.cpu().numpy()
        C = torch.sigmoid(out[2].float())[:, ::8, ::4].cpu().numpy().ravel()
        cs.append(C)
        cy.append(m[:, ::8, ::4].cpu().numpy().ravel())
        for i in range(len(P)):
            b = [k for k in range(NB) if bok[i, k] and ((Z[i, k] < .02) | (Z[i, k] > .98)).all()]
            if not b:
                continue
            k = b[len(b) // 2]                                        # one clean block per tile
            y = (k + .5) * TR / NB
            lab = Z[i, k] > .5
            run = np.flatnonzero(np.diff(np.concatenate([[0], lab.astype(np.int8), [0]])))
            for a, c in zip(run[::2], run[1::2]):
                recP.append(P[i, k, a + 15:max(c - 15, a + 16)].mean())
            gap = ~lab & inside[i]
            run = np.flatnonzero(np.diff(np.concatenate([[0], gap.astype(np.int8), [0]])))
            for a, c in zip(run[::2], run[1::2]):
                if c - a >= 75:                                       # 150 scan px: wide enough to be a track
                    gapP.append(P[i, k, a + 10:c - 10].mean())
            for s, col in ((0, 0), (1, 2)):
                t = [q[col] / DX for q in zz[i] if q[1] <= y <= q[3] and 2 < q[col] / DX < W - 2]
                npos += len(t)
                e, used = E[i, s, k].copy(), set()
                while e.max() > .03:
                    j = int(e.argmax())
                    v = float(e[j])
                    e[max(j - 5, 0):j + 6] = 0
                    d = [abs(j + .5 - q) for q in t]
                    g = int(np.argmin(d)) if d else -1
                    if d and d[g] <= 4 and g not in used:
                        used.add(g)
                        hits.append((v, 1))
                        errs.append(d[g] * DX)
                    else:
                        hits.append((v, 0))
    recP, gapP = np.array(recP), np.array(gapP)
    h = np.array(sorted(hits, reverse=True)) if hits else np.zeros((1, 2))
    tp = np.cumsum(h[:, 1])
    ap = float((tp / np.arange(1, len(h) + 1) * h[:, 1]).sum() / max(npos, 1))
    s = np.concatenate([recP, gapP])
    y = np.concatenate([np.ones(len(recP)), np.zeros(len(gapP))])
    cs, cy = np.concatenate(cs), np.concatenate(cy)
    return dict(lz=tot[0] / n, le=tot[1] / n, lc=tot[2] / n, track_auc=auc(s, y), n_track=len(recP), n_gap=len(gapP),
                track_rec=float((recP > .5).mean()) if len(recP) else 0., gap_rej=float((gapP < .5).mean()) if len(gapP) else 0.,
                gap_rej2=float((gapP < .2).mean()) if len(gapP) else 0., edge_ap=ap, edge_rec=float(tp[-1] / max(npos, 1)),
                e50=float(np.quantile(errs, .5)) if errs else 9., e90=float(np.quantile(errs, .9)) if errs else 9., curve_auc=auc(cs, cy))


def main():
    cfg = CFG[RUN]
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["seed"])
    metas = [pd.read_csv(f"{IN}/{f}", dtype={"id": str}).assign(batch=f[:-4]) for f in sorted(os.listdir(IN)) if re.match(r"b\d\d\.csv$", f)]
    Mt = pd.concat(metas, ignore_index=True)
    if cfg.get("limit"):
        Mt = Mt.sample(frac=1, random_state=0).groupby("batch").head(cfg["limit"]).reset_index(drop=True)
    tr, va = np.flatnonzero(Mt.batch != cfg["val"]), np.flatnonzero(Mt.batch == cfg["val"])
    if not len(tr):
        tr, va = va[:len(va) // 2], va[len(va) // 2:]
    wt = 1 / Mt.id.map(Mt.id.value_counts()).values[tr] ** .5                # short wells count as much as long ones
    wt = wt / wt.sum()
    print(f"{RUN}: {len(Mt)} tiles, train {len(tr)}, val {len(va)}, device {dev}", flush=True)
    dv = torch.utils.data.DataLoader(Tiles(Mt, va), batch_size=16, num_workers=cfg["workers"], pin_memory=dev == "cuda")
    net = ZoneNet(cfg["model"], cfg["dim"]).to(dev).to(memory_format=torch.channels_last)
    ema = ZoneNet(cfg["model"], cfg["dim"], pretrained=False).to(dev)
    ema.load_state_dict(net.state_dict())
    enc = [p for n, p in net.named_parameters() if n.startswith("enc.")]
    new = [p for n, p in net.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([dict(params=enc, lr=cfg["lr"]), dict(params=new, lr=3 * cfg["lr"])], weight_decay=cfg["wd"])
    base = [g["lr"] for g in opt.param_groups]
    gen = torch.Generator(device=dev).manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"] + int(time.time()) % 1000)
    budget, done, step, log = cfg["hours"] * 3600, 0.0, 0, []
    ck = f"{OUT}/resume.pt"
    if os.path.exists(ck):                                                # a recovered spot job goes on from here
        s = torch.load(ck, map_location=dev, weights_only=False)
        net.load_state_dict(s["net"]), ema.load_state_dict(s["ema"]), opt.load_state_dict(s["opt"])
        done, step, log = s["done"], s["step"], s["log"]
        print(f"resumed at {done / 3600:.2f} h, step {step}", flush=True)
    t0, lastv, lastc, acc, k = time.time() - done, done, time.time(), np.zeros(4), 0
    while True:
        idx = rng.choice(tr, min(len(tr), 20000), replace=True, p=wt)
        dl = torch.utils.data.DataLoader(Tiles(Mt, idx), batch_size=cfg["batch"], num_workers=cfg["workers"], drop_last=True,
                                         pin_memory=dev == "cuda", prefetch_factor=4)
        for x, z, m, wid, _ in dl:
            el = time.time() - t0
            if el > budget:
                break
            f = min((step + 1) / 400, 1) * (.5 * (1 + math.cos(math.pi * min(el / budget, 1))) + .01)
            for g, b in zip(opt.param_groups, base):
                g["lr"] = b * f
            net.train()
            x, z, m, span = augment(x.to(dev, non_blocking=True), z.to(dev), m.to(dev), wid.to(dev), True, gen)
            with torch.autocast("cuda" if dev == "cuda" else "cpu", torch.bfloat16):
                out = net(x.contiguous(memory_format=torch.channels_last))
            loss, parts = losses(out, z, m, span, cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            if torch.isfinite(gn):
                opt.step()
            step += 1
            d = min(cfg["ema"], (1 + step) / (10 + step))
            with torch.no_grad():
                a, b = list(ema.state_dict().values()), list(net.state_dict().values())
                torch._foreach_lerp_([u for u in a if u.dtype.is_floating_point], [u for u in b if u.dtype.is_floating_point], 1 - d)
            acc += np.array([loss.item(), *parts])
            k += 1
            if step % 250 == 0 or (cfg.get("limit") and step % 5 == 0):
                print(f"step {step} {el / 3600:.2f} h  loss {acc[0] / k:.4f} (zone {acc[1] / k:.4f} edge {acc[2] / k:.3f} curve {acc[3] / k:.4f})"
                      f"  {(step * cfg['batch']) / max(el, 1):.0f} tiles/s", flush=True)
                acc, k = np.zeros(4), 0
            if el - lastv > cfg["val_every"] * 3600:
                lastv = el
                v = evaluate(ema, dv, cfg, dev)
                log.append(dict(h=el / 3600, step=step, **v))
                print("VAL", " ".join(f"{a} {b:.4f}" if isinstance(b, float) else f"{a} {b}" for a, b in log[-1].items()), flush=True)
                pd.DataFrame(log).to_csv(f"{OUT}/log.csv", index=False)
            if time.time() - lastc > 600:
                lastc = time.time()
                torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), done=el, step=step, log=log), ck + ".tmp")
                os.replace(ck + ".tmp", ck)
        if time.time() - t0 > budget:
            break
    v = evaluate(ema, dv, cfg, dev)
    log.append(dict(h=(time.time() - t0) / 3600, step=step, **v))
    print("FINAL VAL", " ".join(f"{a} {b:.4f}" if isinstance(b, float) else f"{a} {b}" for a, b in log[-1].items()), flush=True)
    pd.DataFrame(log).to_csv(f"{OUT}/log.csv", index=False)
    torch.save(dict(name=cfg["model"], dim=cfg["dim"], state={a: b.half() if b.dtype.is_floating_point else b for a, b in ema.state_dict().items()}),
               f"{OUT}/zonenet.pt.tmp")
    os.replace(f"{OUT}/zonenet.pt.tmp", f"{OUT}/zonenet.pt")
    if os.path.exists(ck):
        os.remove(ck)
    json.dump(dict(run=RUN, cfg=cfg), open(f"{OUT}/done.json", "w"))
    print("DONE", flush=True)


class Scan(torch.utils.data.Dataset):
    def __init__(self, meta, path):
        self.m, self.path, self.f = meta, path, None

    def __len__(self):
        return len(self.m)

    def __getitem__(self, k):
        r = self.m.iloc[k]
        if self.f is None:
            self.f = np.memmap(self.path, np.uint8, "r")
        im = cv2.imdecode(np.asarray(self.f[r.off:r.off + r.len]), cv2.IMREAD_COLOR)[:, :, ::-1]
        x = np.full((H, W, 3), 255, np.uint8)
        x[:, :im.shape[1]] = im[:, :W]
        return torch.from_numpy(x).permute(2, 0, 1), k


@torch.inference_mode()
def infer(model, src, dst, batch=32, workers=14):
    """Weighted mean of the overlapping tiles on a per-well grid (the tiles start at row -512: block 0 = rows 0-255)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(model, map_location="cpu", weights_only=False)
    net = ZoneNet(ck["name"], ck["dim"], pretrained=False)
    net.load_state_dict({a: b.float() if b.dtype.is_floating_point else b for a, b in ck["state"].items()})
    net = net.to(dev).eval().to(memory_format=torch.channels_last)
    wb = np.minimum(np.arange(NB) + 1., NB - np.arange(NB)).astype(np.float32)
    wc = np.repeat(wb, BR)
    for f in sorted(os.listdir(src)):
        if not re.match(r"scan_.*\.csv$", f) or not os.path.exists(f"{src}/{f[:-4]}.bin"):
            continue
        meta = pd.read_csv(f"{src}/{f}", dtype={"id": str})
        out = f"{dst}/zone_{f[5:-4].rsplit('_', 1)[0]}"
        os.makedirs(out, exist_ok=True)
        dl = torch.utils.data.DataLoader(Scan(meta, f"{src}/{f[:-4]}.bin"), batch_size=batch, num_workers=workers, pin_memory=dev == "cuda")
        left = meta.id.value_counts().to_dict()
        acc, t0, n = {}, time.time(), 0

        def save(wid, a):
            q = lambda s, w: np.rint(255 * s / np.maximum(w, 1e-6)).clip(0, 255).astype(np.uint8)  # noqa: E731
            np.savez_compressed(f"{out}/{wid}.npz", zone=q(a["z"][0], a["wz"]), left=q(a["z"][1], a["wz"]), right=q(a["z"][2], a["wz"]),
                                curve=q(a["c"], a["wc"]), H=a["H"], W=a["W"])

        with ThreadPoolExecutor(6) as ex:
            jobs = []
            for x, k in dl:
                x = (x.to(dev, non_blocking=True).float() / 255).contiguous(memory_format=torch.channels_last)
                with torch.autocast(dev, torch.bfloat16):
                    z, e, c = net(x)
                P = torch.sigmoid(torch.cat([z[:, None], e], 1).float()).cpu().numpy()
                C = torch.sigmoid(c.float()).cpu().numpy()
                for i, j in enumerate(k.tolist()):
                    r = meta.iloc[j]
                    a = acc.get(r.id)
                    if a is None:
                        nb, nc = int(np.ceil(r.H / 256)), int(np.ceil(r.H / 16))
                        wz, wr = int(np.ceil(r.W / DX)), int(np.ceil(r.W / 4))
                        a = acc[r.id] = dict(z=np.zeros((3, nb, wz), np.float32), wz=np.zeros((nb, wz), np.float32), c=np.zeros((nc, wr), np.float32),
                                             wc=np.zeros((nc, wr), np.float32), H=int(r.H), W=int(r.W))
                    for arr, w, sy, sx, src_, wy in ((a["z"], a["wz"], 256, DX, P[i], wb), (a["c"][None], a["wc"], 16, 4, C[i][None], wc)):
                        oy, ox = int(r.y0) // sy, int(round(r.x0 / sx))
                        y0, y1 = max(oy, 0), min(oy + src_.shape[1], w.shape[0])
                        x1 = min(ox + int(r.w) * DX // sx, w.shape[1])
                        if y1 <= y0 or x1 <= ox:
                            continue
                        col = np.arange(x1 - ox, dtype=np.float32)                      # seams of wide scans: fade at inner sides
                        wx = np.ones_like(col)
                        if ox > 0:
                            wx = np.minimum(wx, (col + 1) / (200 / sx))
                        if x1 < w.shape[1]:
                            wx = np.minimum(wx, (x1 - ox - col) / (200 / sx))
                        ww = wy[y0 - oy:y1 - oy, None] * wx[None]
                        arr[:, y0:y1, ox:x1] += src_[:, y0 - oy:y1 - oy, :x1 - ox] * ww
                        w[y0:y1, ox:x1] += ww
                    left[r.id] -= 1
                    if left[r.id] == 0:
                        jobs.append(ex.submit(save, r.id, acc.pop(r.id)))
                n += len(x)
                if n // 4000 != (n - len(x)) // 4000:
                    print(f"{f}: {n}/{len(meta)} tiles {time.time() - t0:.0f} s", flush=True)
            for q in jobs:
                q.result()
        print(f"{f}: {len(meta)} tiles, {meta.id.nunique()} wells -> {out}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["infer"]:
        infer(*sys.argv[2:5])
    else:
        main()
