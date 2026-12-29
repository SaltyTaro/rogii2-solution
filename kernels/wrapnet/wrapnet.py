"""Wrap network: the rows in which one curve crosses its track by a flat line to the opposite border.

A curve that runs off the scale at one border goes on at the other one; annotators join both parts by a line that has no
ink under it, so it can only be inferred: the curve leaves here, something enters there in the same row.

Input   704 rows of one track's strip (RGB, width 384) + the path of ONE curve as a tracer has it, lines taken out
        (experiments/wrapnet_data.py; training paths come from the annotation: mostly the part on one side only).
Output  per 2 rows two logits: a line's left end / right end lies here.
Model   ImageNet ConvNeXt (4 input channels); every level pooled over four parts of the width (mean + max) to a sequence
        over rows, a fine branch at full row resolution, a dilated 1-D body. Focal loss on Gaussian heat maps.

  WRAPNET_RUN=v1 python kernels/wrapnet/wrapnet.py            inputs KAGGLE_INPUT/bXX.bin + .csv, out KAGGLE_OUT
  python kernels/wrapnet/wrapnet.py infer MODEL.pt DIR OUTDIR     DIR/pred_*.bin + .csv -> OUTDIR/<name>.npz (P: uint8)
"""
import json
import math
import os
import re
import sys
import time

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

RUN = os.environ.get("WRAPNET_RUN", "smoke")
IN = os.environ.get("KAGGLE_INPUT", "data_in")
OUT = os.environ.get("KAGGLE_OUT", "out")
BASE = dict(model="convnext_tiny.fb_in22k_ft_in1k", hours=1.4, batch=32, lr=2e-4, wd=0.05, dim=192, workers=14, sigma=1.0, ema=0.9995,
            val="b12", seed=0, val_every=0.3)
# v2: a path of the annotation that goes on beyond the border told v1 that this annotator draws no line there; a tracer's path
# stops at the border, so v1 was overconfident on our files. clip=1: nothing beyond the border is shown, in training and use.
# v3: v2 still read the convention off the last pixel (a path that goes on beyond the border touches it fully; hiding 3 more columns
# drops v2's precision at P >= 0.5 from 0.95 to 0.74). clip_in: the path is hidden within 8 scan px of either border as well.
CFG = dict(v1=BASE, v3=BASE | dict(clip=1, clip_in=8, hours=1.0, val_every=0.25), smoke3=BASE | dict(clip=1, clip_in=8, model="convnext_atto.d2_in1k", hours=0.01, batch=8, workers=4, limit=300, val_every=0.04), v2=BASE | dict(clip=1, hours=1.0, val_every=0.25), smoke2=BASE | dict(clip=1, model="convnext_atto.d2_in1k", hours=0.01, batch=8, workers=4, limit=300, val_every=0.04), smoke=BASE | dict(model="convnext_atto.d2_in1k", hours=0.05, batch=8, workers=4, limit=1500, val_every=0.04))
TR, TW, H, BIN, M = 704, 384, 640, 2, 12            # stored rows, width, training rows, rows per output step, side margin (scan px)
NL = 64                                             # lines kept per tile


class WrapNet(nn.Module):
    Q = 4

    def __init__(self, name, dim=192, pretrained=True):
        super().__init__()
        self.enc = timm.create_model(name, features_only=True, pretrained=pretrained, in_chans=4)
        ch = self.enc.feature_info.channels()
        self.lat = nn.ModuleList([nn.Conv1d(2 * self.Q * c, dim, 1) for c in ch])
        self.f1 = nn.Sequential(nn.Conv2d(4, 32, (3, 7), (1, 2), (1, 3)), nn.GroupNorm(8, 32), nn.GELU(),
                                nn.Conv2d(32, 48, (4, 7), (2, 4), (1, 3)), nn.GroupNorm(8, 48), nn.GELU())
        self.fl = nn.Conv1d(2 * 2 * self.Q * 48, dim, 1)
        body = []
        for d in (1, 2, 4, 8, 16, 1):
            body += [nn.Conv1d(dim, dim, 5, padding=2 * d, dilation=d), nn.GroupNorm(8, dim), nn.GELU()]
        self.body = nn.Sequential(*body)
        self.head = nn.Conv1d(dim, 2, 1)
        nn.init.constant_(self.head.bias, -4.0)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406, 0.]).view(1, 4, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225, .5]).view(1, 4, 1, 1))

    def pool(self, g, q=None):
        q = q or self.Q
        return torch.cat([F.adaptive_avg_pool2d(g, (g.shape[2], q)), F.adaptive_max_pool2d(g, (g.shape[2], q))], 1).permute(0, 1, 3, 2).flatten(1, 2)

    def forward(self, x):
        """x: (B, 4, rows, 384) in 0..1 -> (B, 2, rows / 2) logits."""
        n = x.shape[2] // BIN
        x = (x - self.mean) / self.std
        s = self.fl(self.pool(self.f1(x), 2 * self.Q))[:, :, :n]
        for lat, g in zip(self.lat, self.enc(x)):
            s = s + F.interpolate(lat(self.pool(g)), size=n, mode="linear", align_corners=False)
        return self.head(self.body(s))


def clipped(g, l, r, inside=0):
    """The path map without what lies beyond the borders of the track (inside > 0: nor within that many scan px of them)."""
    c = int(round((M + inside) * TW / (r - l + 2 * M)))
    c = max(c if inside else c - 1, 0)
    g[:, :c] = 0
    g[:, TW - c:] = 0
    return g


class Tiles(torch.utils.data.Dataset):
    def __init__(self, meta, idx, train, clip=0, inside=0):
        self.m, self.idx, self.train, self.f, self.clip, self.inside = meta, idx, train, {}, clip, inside

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        r = self.m.iloc[self.idx[k]]
        if r.batch not in self.f:
            self.f[r.batch] = np.memmap(f"{IN}/{r.batch}.bin", np.uint8, "r")
        b = self.f[r.batch]
        im = cv2.imdecode(np.asarray(b[r.off:r.off + r.len]), cv2.IMREAD_COLOR)[:, :, ::-1]
        g = cv2.imdecode(np.asarray(b[r.moff:r.moff + r.mlen]), cv2.IMREAD_GRAYSCALE).copy()
        if self.clip:
            g = clipped(g, r.l, r.r, self.inside)
        ln = np.full((NL, 2), 1e6, np.float32)
        v = json.loads(r.lines)[:NL]
        if v:
            ln[:len(v)] = v
            if self.train:                                         # a tracer often runs along the border between two lines
                c = int(round(M * TW / (r.r - r.l + 2 * M)))
                y = np.sort(np.array(v).mean(1))
                for a, e in zip(y[:-1], y[1:]):
                    if 6 < e - a < 400:
                        w = g[max(int(a) - 14, 0):int(a) + 3] == 1
                        side = 1 if w[:, -c - 12:].any() else 0 if w[:, :c + 12].any() else -1
                        if side >= 0:
                            p = slice(max(int(a), 0), max(int(e), 0)), (slice(TW - c - 2, TW - c) if side else slice(c - 1, c + 1))
                            g[p] = np.where(g[p] == 0, 250, g[p])
            if self.clip and self.inside:                          # (that run too)
                g = clipped(g, r.l, r.r, self.inside)
        return torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1), torch.from_numpy(g), torch.from_numpy(ln)


def augment(x, g, ln, train, gen):
    """GPU: which parts of the path are visible, holes in it, flips, stretch, colours."""
    B = len(x)
    dev = x.device
    x = x.float() / 255
    if not train:
        return torch.cat([x, (g == 1).float()[:, None]], 1), ln
    r = lambda lo, hi, *s: torch.rand(B, *s, device=dev, generator=gen) * (hi - lo) + lo  # noqa: E731
    u = r(0, 1)
    lut = torch.zeros(B, 256, device=dev)
    lut[:, 2:200] = (r(0, 1, 198) < torch.where(u < .65, 0., torch.where(u < .85, .5, 1.))[:, None]).float()
    lut[:, 1] = (u < .96).float()
    lut[:, 250] = (r(0, 1) < .2).float()
    p = torch.gather(lut, 1, g.flatten(1).long()).view(B, 1, TR, TW)
    rows = torch.arange(TR, device=dev)[None, None] + .5
    c, w = r(0, TR, 4), r(2, 30, 4) * (r(0, 1, 4) < .3)                       # holes
    p = p * (~((rows.transpose(1, 2) - c[:, None]).abs() < w[:, None]).any(2)).float()[:, None, :, None]
    one = torch.ones(B, device=dev)
    sy = torch.where(r(0, 1) < .5, r(.9, 1.1), one)
    y0 = r(0, 1) * (TR - H * sy).clamp(min=0)
    sx, x0 = torch.where(r(0, 1) < .5, r(.985, 1.015), one), r(-3, 3)
    fx, fy = torch.where(r(0, 1) < .5, -one, one), torch.where(r(0, 1) < .3, -one, one)
    ty, tx = torch.meshgrid(torch.arange(H, device=dev) + .5, torch.arange(TW, device=dev) + .5, indexing="ij")
    yy = torch.where(fy[:, None, None] > 0, ty[None], H - ty[None]) * sy[:, None, None] + y0[:, None, None]
    xx = ((torch.where(fx[:, None, None] > 0, tx[None], TW - tx[None]) - TW / 2) * sx[:, None, None] + TW / 2 + x0[:, None, None])
    grid = torch.stack([xx / TW * 2 - 1, yy / TR * 2 - 1], -1)
    v = torch.cat([1 - x, p], 1)
    v = F.grid_sample(v, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    x, p = 1 - v[:, :3], v[:, 3:]
    ln = torch.where(ln > 1e5, ln, (ln - y0[:, None, None]) / sy[:, None, None])
    ln = torch.where((fy[:, None, None] < 0) & (ln < 1e5), H - ln, ln)
    ln = torch.where(fx[:, None, None] < 0, ln.flip(2), ln)
    k = lambda q: (r(0, 1) < q)[:, None, None, None]  # noqa: E731
    s = lambda lo, hi: r(lo, hi)[:, None, None, None]  # noqa: E731
    gr = x.mean(1, keepdim=True).expand_as(x)
    x = torch.where(k(.2), gr, x)
    x = torch.where(k(.15), ((gr - s(.45, .8)) * s(3, 20) + .5).clamp(0, 1), x)
    perm = torch.stack([torch.randperm(3, device=dev, generator=gen) for _ in range(B)])
    x = torch.where(k(.3), torch.gather(x, 1, perm[:, :, None, None].expand_as(x)), x)
    x = x.clamp(1e-4, 1) ** s(.7, 1.5)
    x = (1 - (1 - x) * s(.7, 1.25) - s(0, .05)).clamp(0, 1)
    x = torch.where(k(.25), (x + torch.randn_like(x) * s(0, .05)).clamp(0, 1), x)
    return torch.cat([x, p.clamp(0, 1)], 1), ln


def targets(ln, n, sigma):
    """ln: (B, NL, 2) rows -> heat, hit (B, 2, n)."""
    y = (torch.arange(n, device=ln.device) + .5) * BIN
    d = (ln[:, :, :, None] - y).abs().amin(1)                                   # (B, 2, n)
    return torch.exp(-(d / BIN) ** 2 / (2 * sigma ** 2)), d <= BIN / 2 + 1e-3


def focal(z, heat, hit):
    z = z.float()
    p = torch.sigmoid(z)
    pos = -((1 - p) ** 2) * F.logsigmoid(z) * hit
    neg = -((1 - heat) ** 4) * p ** 2 * F.logsigmoid(-z) * (~hit)
    return (pos.sum() + neg.sum()) / hit.sum().clamp(min=1)


@torch.inference_mode()
def evaluate(net, dl, cfg, dev):
    net.eval()
    P, npos, err, loss, nb = [], 0, [], 0., 0
    for x, g, ln in dl:
        x, ln = augment(x.to(dev), g.to(dev), ln.to(dev), False, None)
        with torch.autocast("cuda" if dev == "cuda" else "cpu", torch.bfloat16):
            z = net(x)
        heat, hit = targets(ln, z.shape[2], cfg["sigma"])
        loss += focal(z, heat, hit).item()
        nb += 1
        p, ln = torch.sigmoid(z.float()).cpu().numpy(), ln.cpu().numpy()
        for i in range(len(p)):
            for s in (0, 1):
                t = [v for v in ln[i, :, s] if 30 < v < TR - 30]
                npos += len(t)
                e, used = p[i, s].copy(), set()
                e[:12] = e[-12:] = 0
                while e.max() > .04:
                    j = int(e.argmax())
                    q = float(e[j])
                    e[max(j - 2, 0):j + 3] = 0
                    d = [abs((j + .5) * BIN - v) for v in t]
                    k = int(np.argmin(d)) if d else -1
                    if d and d[k] <= 4 and k not in used:
                        used.add(k)
                        P.append((q, 1))
                        err.append(d[k])
                    elif not d or d[k] > 6:
                        P.append((q, 0))
    h = np.array(sorted(P, reverse=True)) if P else np.zeros((1, 2))
    tp = np.cumsum(h[:, 1])
    prec = tp / np.arange(1, len(h) + 1)
    out = dict(loss=loss / max(nb, 1), ap=float((prec * h[:, 1]).sum() / max(npos, 1)), n=npos, e90=float(np.quantile(err, .9)) if err else 9.)
    for q in (.3, .5, .7):
        m = h[:, 0] >= q
        out[f"p{int(q * 100)}"], out[f"r{int(q * 100)}"] = float(h[m, 1].mean()) if m.any() else 0., float(h[m, 1].sum() / max(npos, 1))
    return out


def main():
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
    print(f"{RUN}: {len(Mt)} tiles, train {len(tr)} ({(Mt.lines.values[tr] != '[]').mean():.2f} with lines), val {len(va)}, device {dev}", flush=True)
    dv = torch.utils.data.DataLoader(Tiles(Mt, va, False, cfg.get("clip", 0), cfg.get("clip_in", 0)), batch_size=32, num_workers=cfg["workers"], pin_memory=dev == "cuda")
    net = WrapNet(cfg["model"], cfg["dim"]).to(dev).to(memory_format=torch.channels_last)
    ema = WrapNet(cfg["model"], cfg["dim"], pretrained=False).to(dev)
    ema.load_state_dict(net.state_dict())
    enc = [p for n, p in net.named_parameters() if n.startswith("enc.")]
    new = [p for n, p in net.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([dict(params=enc, lr=cfg["lr"]), dict(params=new, lr=3 * cfg["lr"])], weight_decay=cfg["wd"])
    base = [g["lr"] for g in opt.param_groups]
    gen = torch.Generator(device=dev).manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"] + int(time.time()) % 1000)
    budget, done, step, log = cfg["hours"] * 3600, 0.0, 0, []
    ck = f"{OUT}/resume.pt"
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev, weights_only=False)
        net.load_state_dict(s["net"]), ema.load_state_dict(s["ema"]), opt.load_state_dict(s["opt"])
        done, step, log = s["done"], s["step"], s["log"]
        print(f"resumed at {done / 3600:.2f} h, step {step}", flush=True)
    t0, lastv, lastc, acc, k = time.time() - done, done, time.time(), 0., 0
    while time.time() - t0 < budget:
        idx = rng.permutation(tr)[:32000]
        dl = torch.utils.data.DataLoader(Tiles(Mt, idx, True, cfg.get("clip", 0), cfg.get("clip_in", 0)), batch_size=cfg["batch"], num_workers=cfg["workers"], drop_last=True, pin_memory=dev == "cuda", prefetch_factor=4)
        for x, g, ln in dl:
            el = time.time() - t0
            if el > budget:
                break
            f = min((step + 1) / 400, 1) * (.5 * (1 + math.cos(math.pi * min(el / budget, 1))) + .01)
            for q, b in zip(opt.param_groups, base):
                q["lr"] = b * f
            net.train()
            x, ln = augment(x.to(dev, non_blocking=True), g.to(dev), ln.to(dev), True, gen)
            with torch.autocast("cuda" if dev == "cuda" else "cpu", torch.bfloat16):
                z = net(x.contiguous(memory_format=torch.channels_last))
            heat, hit = targets(ln, z.shape[2], cfg["sigma"])
            loss = focal(z, heat, hit)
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
            acc += loss.item()
            k += 1
            if step % 250 == 0 or (cfg.get("limit") and step % 10 == 0):
                print(f"step {step} {el / 3600:.2f} h  loss {acc / k:.4f}  {step * cfg['batch'] / max(el, 1):.0f} tiles/s", flush=True)
                acc, k = 0., 0
            if el - lastv > cfg["val_every"] * 3600:
                lastv = el
                log.append(dict(h=el / 3600, step=step, **evaluate(ema, dv, cfg, dev)))
                print("VAL", " ".join(f"{a} {b:.4f}" if isinstance(b, float) else f"{a} {b}" for a, b in log[-1].items()), flush=True)
                pd.DataFrame(log).to_csv(f"{OUT}/log.csv", index=False)
            if time.time() - lastc > 600:
                lastc = time.time()
                torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), done=el, step=step, log=log), ck + ".tmp")
                os.replace(ck + ".tmp", ck)
    log.append(dict(h=(time.time() - t0) / 3600, step=step, **evaluate(ema, dv, cfg, dev)))
    print("FINAL VAL", " ".join(f"{a} {b:.4f}" if isinstance(b, float) else f"{a} {b}" for a, b in log[-1].items()), flush=True)
    pd.DataFrame(log).to_csv(f"{OUT}/log.csv", index=False)
    torch.save(dict(name=cfg["model"], dim=cfg["dim"], clip=cfg.get("clip", 0), clip_in=cfg.get("clip_in", 0), state={a: b.half() if b.dtype.is_floating_point else b for a, b in ema.state_dict().items()}), f"{OUT}/wrapnet.pt.tmp")
    os.replace(f"{OUT}/wrapnet.pt.tmp", f"{OUT}/wrapnet.pt")
    if os.path.exists(ck):
        os.remove(ck)
    json.dump(dict(run=RUN, cfg=cfg), open(f"{OUT}/done.json", "w"))
    print("DONE", flush=True)


class Pred(torch.utils.data.Dataset):
    def __init__(self, meta, path, clip=0, inside=0):
        self.off, self.f, self.path = meta[["off", "len", "moff", "mlen"]].values, None, path
        self.lr, self.inside = meta[["l", "r"]].values if clip else None, inside

    def __len__(self):
        return len(self.off)

    def __getitem__(self, k):
        if self.f is None:
            self.f = np.memmap(self.path, np.uint8, "r")
        a, b, c, d = self.off[k]
        im = cv2.imdecode(np.asarray(self.f[a:a + b]), cv2.IMREAD_COLOR)[:, :, ::-1]
        g = cv2.imdecode(np.asarray(self.f[c:c + d]), cv2.IMREAD_GRAYSCALE)
        if self.lr is not None:
            g = clipped(g.copy(), *self.lr[k], self.inside)
        return torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1), torch.from_numpy(g)


@torch.inference_mode()
def infer(model, src, dst, batch=64, workers=14):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(model, map_location="cpu", weights_only=False)
    net = WrapNet(ck["name"], ck["dim"], pretrained=False)
    net.load_state_dict({a: b.float() if b.dtype.is_floating_point else b for a, b in ck["state"].items()})
    net = net.to(dev).eval().to(memory_format=torch.channels_last)
    os.makedirs(dst, exist_ok=True)
    for f in sorted(os.listdir(src)):
        if not re.match(r"pred_.*\.csv$", f) or not os.path.exists(f"{src}/{f[:-4]}.bin"):
            continue
        meta = pd.read_csv(f"{src}/{f}", dtype={"id": str})
        dl = torch.utils.data.DataLoader(Pred(meta, f"{src}/{f[:-4]}.bin", ck.get("clip", 0), ck.get("clip_in", 0)), batch_size=batch, num_workers=workers, pin_memory=dev == "cuda")
        P, t0, n = np.zeros((len(meta), 2, TR // BIN), np.uint8), time.time(), 0
        for x, g in dl:
            x = torch.cat([x.to(dev, non_blocking=True).float() / 255, (g.to(dev) == 1).float()[:, None]], 1)
            with torch.autocast(dev, torch.bfloat16):
                z = net(x.contiguous(memory_format=torch.channels_last)) if os.environ.get("TTA", "1") != "1" else \
                    (net(x) + net(x.flip(3)).flip(1)) / 2
            P[n:n + len(x)] = (torch.sigmoid(z.float()) * 255).round().cpu().numpy().astype(np.uint8)
            n += len(x)
            if n // 10000 != (n - len(x)) // 10000:
                print(f"{f}: {n}/{len(meta)} {time.time() - t0:.0f} s", flush=True)
        np.savez_compressed(f"{dst}/{f[:-4]}.npz", P=P)
        meta.drop(columns=["off", "len", "moff", "mlen"]).to_csv(f"{dst}/{f}", index=False)
        print(f"{f}: {len(meta)} tiles in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["infer"]:
        infer(*sys.argv[2:5])
    else:
        main()
