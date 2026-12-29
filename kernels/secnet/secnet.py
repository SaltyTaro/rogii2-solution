"""Section-boundary network: along a scan, the rows where one log section ends (a) and the next one starts (b).

Input   a full-width strip of the scan, RGB, rows at half resolution, width resized to 512 (experiments/secnet_data.py
        makes the tiles from the annotators' zone rectangles; b12 is the validation batch).
Output  per 4 scan rows two logits: a = the upper section's last row, b = the lower section's first row.
Model   ImageNet encoder; every feature level is pooled over the width (mean + max) to a sequence over rows, summed
        with a light full-row-resolution branch, then a 1-D convolutional body (about +-250 rows of context beyond
        what the encoder sees).
Loss    penalty-reduced focal loss on Gaussian heat maps (sigma 4 rows); rows without a clean label are ignored.

  SECNET_RUN=v1 python kernels/secnet/secnet.py        inputs: KAGGLE_INPUT/<batch>.bin + .csv, out: KAGGLE_OUT
"""
import json
import math
import os
import time

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

RUN = os.environ.get("SECNET_RUN", "smoke")
IN = os.environ.get("KAGGLE_INPUT", "data_in")
OUT = os.environ.get("KAGGLE_OUT", "out")
BASE = dict(models=("convnext_tiny.fb_in22k_ft_in1k", "resnet34d.ra2_in1k"), epochs=24, batch=48, lr=4e-4, wd=0.05, neg_per_pos=2.0,
            H=512, W=512, workers=14, dim=128, sigma=4.0, ema=0.999, val="b12", seed=0)
CFG = dict(v1=BASE, smoke=BASE | dict(models=("resnet18.a1_in1k",), epochs=1, batch=8, workers=4, limit=200))
BIN = 4                 # scan rows per output step
DS = 2                  # scan rows per input row


class SecNet(nn.Module):
    def __init__(self, name, dim=128, pretrained=True):
        super().__init__()
        self.enc = timm.create_model(name, features_only=True, pretrained=pretrained)
        ch = self.enc.feature_info.channels()
        self.lat = nn.ModuleList([nn.Conv1d(2 * c, dim, 1) for c in ch])
        self.fine = nn.Sequential(nn.Conv2d(3, 24, (5, 9), (1, 4), (2, 4)), nn.BatchNorm2d(24), nn.GELU(),
                                  nn.Conv2d(24, 48, (4, 7), (2, 4), (1, 3)), nn.BatchNorm2d(48), nn.GELU())
        self.fl = nn.Conv1d(96, dim, 1)
        body = []
        for d in (1, 2, 4, 8, 1):
            body += [nn.Conv1d(dim, dim, 5, padding=2 * d, dilation=d), nn.GroupNorm(8, dim), nn.GELU()]
        self.body = nn.Sequential(*body)
        self.head = nn.Conv1d(dim, 2, 1)
        nn.init.constant_(self.head.bias, -4.0)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @staticmethod
    def pool(g):
        return torch.cat([g.mean(dim=3), g.amax(dim=3)], 1)

    def forward(self, x):
        """x: (B, 3, H, W) in 0..1 -> (B, 2, H / 2) logits."""
        n = x.shape[2] // 2
        x = (x - self.mean) / self.std
        s = self.fl(self.pool(self.fine(x)))[:, :, :n]
        for lat, g in zip(self.lat, self.enc(x)):
            s = s + F.interpolate(lat(self.pool(g)), size=n, mode="linear", align_corners=False)
        return self.head(self.body(s))


class Tiles(torch.utils.data.Dataset):
    def __init__(self, meta, idx):
        self.m, self.idx, self.f = meta, idx, {}

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        r = self.m.iloc[self.idx[k]]
        if r.batch not in self.f:
            self.f[r.batch] = np.memmap(f"{IN}/{r.batch}.bin", np.uint8, "r")
        im = cv2.imdecode(np.asarray(self.f[r.batch][r.off:r.off + r.len]), cv2.IMREAD_COLOR)[:, :, ::-1]
        ev = np.full((8, 2), 1e6, np.float32)
        ig = np.full((8, 2), 1e6, np.float32)
        for a, v in ((ev, json.loads(r.pos)), (ig, json.loads(r.ign))):
            for i, p in enumerate(v[:8]):
                a[i] = p
        return torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1), torch.from_numpy(ev), torch.from_numpy(ig), self.idx[k]


def augment(x, ev, ig, H, W, train, gen):
    """GPU: crop H of the tile's rows (with a vertical stretch), another field of view in width, flip, colours.
    ev / ig are in scan rows of the tile; returned in scan rows of the crop (after the stretch)."""
    B, _, TH, TW = x.shape
    x = x.float() / 255
    r = lambda lo, hi: torch.rand(B, device=x.device, generator=gen) * (hi - lo) + lo  # noqa: E731
    if not train:
        o = (TH - H) // 2
        return x[:, :, o:o + H], ev - o * DS, ig - o * DS
    sy = torch.where(r(0, 1) < .5, r(.85, 1.2), torch.ones(B, device=x.device))          # rows of the tile per output row
    sy = torch.minimum(sy, torch.full_like(sy, TH / H * .999))
    y0 = r(0, 1) * (TH - H * sy)
    wide = r(0, 1)
    sx = torch.where(wide < .45, r(.5, 1.), torch.where(wide < .65, r(1., 1.5), torch.ones(B, device=x.device)))
    x0 = torch.where(sx <= 1, r(0, 1) * (1 - sx), -r(0, 1) * (sx - 1)) * TW
    flip = torch.where(r(0, 1) < .5, -1., 1.)
    ty, tx = torch.meshgrid(torch.arange(H, device=x.device) + .5, torch.arange(W, device=x.device) + .5, indexing="ij")
    gy = (y0[:, None, None] + ty[None] * sy[:, None, None]) / TH * 2 - 1
    u = tx[None] / W
    u = torch.where(flip[:, None, None] > 0, u, 1 - u)
    gx = (x0[:, None, None] + u * sx[:, None, None] * TW) / TW * 2 - 1
    x = 1 - F.grid_sample(1 - x, torch.stack([gx, gy], -1), mode="bilinear", padding_mode="zeros", align_corners=False)
    ev = (ev - (y0 * DS)[:, None, None]) / sy[:, None, None]
    ig = (ig - (y0 * DS)[:, None, None]) / sy[:, None, None]
    c = lambda p: (r(0, 1) < p)[:, None, None, None]  # noqa: E731
    v = lambda lo, hi: r(lo, hi)[:, None, None, None]  # noqa: E731
    g = x.mean(1, keepdim=True).expand_as(x)
    x = torch.where(c(.25), g, x)
    x = torch.where(c(.12), (g > v(.55, .9)).float(), x)
    perm = torch.stack([torch.randperm(3, device=x.device, generator=gen) for _ in range(B)])
    x = torch.where(c(.2), torch.gather(x, 1, perm[:, :, None, None].expand_as(x)), x)
    x = x.clamp(1e-4, 1) ** v(.6, 1.7)
    x = (1 - (1 - x) * v(.6, 1.3) - v(0, .06)).clamp(0, 1)
    x = torch.where(c(.3), (x + torch.randn_like(x) * v(0, .06)).clamp(0, 1), x)
    return x, ev, ig


def targets(ev, ig, n, sigma):
    """Heat maps (B, 2, n), positives (B, 2, n) and the valid mask (B, 1, n)."""
    y = (torch.arange(n, device=ev.device) + .5) * BIN
    heat, hit = [], []
    for c in (0, 1):
        d = (ev[:, :, c, None] - y).abs()                                    # (B, 8, n)
        d = d.amin(1)
        heat.append(torch.exp(-d ** 2 / (2 * sigma ** 2)))
        hit.append(d <= BIN / 2 + 1e-3)
    ok = ~(((y >= ig[:, :, 0, None]) & (y <= ig[:, :, 1, None])).any(1))
    near = torch.stack(heat, 1).amax(1) > .05                                  # a labelled boundary beats an ignored range
    return torch.stack(heat, 1), torch.stack(hit, 1), (ok | near)[:, None]


def focal(z, heat, hit, ok):
    z = z.float()
    p = torch.sigmoid(z)
    pos = -((1 - p) ** 2) * F.logsigmoid(z) * hit
    neg = -((1 - heat) ** 4) * p ** 2 * F.logsigmoid(-z) * (~hit)
    return (pos * ok).sum() / hit.sum().clamp(min=1) + (neg * ok).sum() / hit.sum().clamp(min=1)


def peaks(p, thr, sep=10):
    """Local maxima of a 1-D probability sequence: [(bin, p)], at least sep bins apart."""
    out = []
    q = p.copy()
    while True:
        k = int(q.argmax())
        if q[k] < thr:
            return out
        out.append((k, float(q[k])))
        q[max(k - sep, 0):k + sep + 1] = 0


@torch.inference_mode()
def evaluate(net, dl, cfg, dev):
    net.eval()
    P, n_pos, err, rows = [], 0, [], 0
    for x, ev, ig, _ in dl:
        x, ev, ig = augment(x.to(dev), ev.to(dev), ig.to(dev), cfg["H"], cfg["W"], False, None)
        with torch.autocast("cuda" if dev == "cuda" else "cpu", torch.bfloat16):
            z = net(x)
        p = torch.sigmoid(z.float()).cpu().numpy()
        _, _, ok = targets(ev, ig, p.shape[2], cfg["sigma"])
        ok, ev = ok.cpu().numpy()[:, 0], ev.cpu().numpy()
        for i in range(len(p)):
            b = [e for e in ev[i, :, 1] if 60 < e < cfg["H"] * DS - 60]
            pk = [(k * BIN + BIN / 2, q) for k, q in peaks(p[i, 1], .02) if ok[i, k]]
            n_pos += len(b)
            rows += ok[i].sum() * BIN
            used = set()
            for y, q in pk:
                d = [abs(y - e) for e in b]
                j = int(np.argmin(d)) if d else -1
                if d and d[j] <= 40 and j not in used:
                    used.add(j)
                    P.append((q, 1))
                    err.append(y - b[j])
                elif all(abs(y - e) > 40 for e in ev[i, :, 1]):
                    P.append((q, 0))
    P = np.array(sorted(P, reverse=True)) if P else np.zeros((1, 2))
    tp = np.cumsum(P[:, 1])
    prec = tp / np.arange(1, len(P) + 1)
    ap = float((prec * P[:, 1]).sum() / max(n_pos, 1))
    rec = {t: float(tp[prec >= t].max() / max(n_pos, 1)) if (prec >= t).any() else 0. for t in (.99, .95, .9, .8)}
    e = np.abs(np.array(err)) if err else np.zeros(1)
    return ap, rec, dict(n_pos=n_pos, mrows=rows / 1e6, e50=float(np.quantile(e, .5)), e90=float(np.quantile(e, .9)))


def main():
    cfg = CFG[RUN]
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["seed"])
    metas = []
    for f in sorted(os.listdir(IN)):                  # csv: the GPU box has no parquet engine
        if f.endswith(".csv"):
            metas.append(pd.read_csv(f"{IN}/{f}", dtype={"id": str}).assign(batch=f[:-4]))
    M = pd.concat(metas, ignore_index=True)
    if cfg.get("limit"):
        M = M.sample(frac=1, random_state=0).groupby("batch").head(cfg["limit"]).reset_index(drop=True)
    has = (M.pos != "[]").values
    tr, va = np.flatnonzero(M.batch != cfg["val"]), np.flatnonzero(M.batch == cfg["val"])
    if not len(tr):
        tr = va
    pos, neg = tr[has[tr]], tr[~has[tr]]
    print(f"{RUN}: {len(M)} tiles, train {len(tr)} ({len(pos)} with a boundary), val {len(va)} ({has[va].sum()}), device {dev}", flush=True)
    dv = torch.utils.data.DataLoader(Tiles(M, va), batch_size=64, num_workers=cfg["workers"], pin_memory=dev == "cuda")
    log = []
    for name in cfg["models"]:
        short = name.split(".")[0]
        if os.path.exists(f"{OUT}/{short}.pt"):
            print("done already:", short, flush=True)
            continue
        gen = torch.Generator(device=dev).manual_seed(cfg["seed"])
        rng = np.random.default_rng(cfg["seed"])
        net = SecNet(name, cfg["dim"]).to(dev).to(memory_format=torch.channels_last)
        ema = SecNet(name, cfg["dim"], pretrained=False).to(dev)
        ema.load_state_dict(net.state_dict())
        dec = [p for n, p in net.named_parameters() if p.ndim > 1]
        nod = [p for n, p in net.named_parameters() if p.ndim <= 1]
        opt = torch.optim.AdamW([dict(params=dec, weight_decay=cfg["wd"]), dict(params=nod, weight_decay=0.)], lr=cfg["lr"])
        nneg = min(int(len(pos) * cfg["neg_per_pos"]), len(neg))
        spe = (len(pos) + nneg) // cfg["batch"]
        total = spe * cfg["epochs"]
        warm = min(400, total // 10 + 1)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, .5 * (1 + math.cos(math.pi * min(s / total, 1))) + .01))
        hard = np.full(len(M), .5)                                   # the highest false alarm seen in each tile so far
        t0, step = time.time(), 0
        for ep in range(cfg["epochs"]):
            w = .05 + hard[neg]
            idx = rng.permutation(np.concatenate([pos, rng.choice(neg, nneg, replace=False, p=w / w.sum())]))
            dl = torch.utils.data.DataLoader(Tiles(M, idx), batch_size=cfg["batch"], num_workers=cfg["workers"], drop_last=True, pin_memory=dev == "cuda")
            net.train()
            tot = n = 0
            for x, ev, ig, k in dl:
                x, ev, ig = augment(x.to(dev, non_blocking=True), ev.to(dev), ig.to(dev), cfg["H"], cfg["W"], True, gen)
                with torch.autocast("cuda" if dev == "cuda" else "cpu", torch.bfloat16):
                    z = net(x.contiguous(memory_format=torch.channels_last))
                heat, hit, ok = targets(ev, ig, z.shape[2], cfg["sigma"])
                loss = focal(z, heat, hit, ok)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                if torch.isfinite(gn):
                    opt.step()
                sched.step()
                step += 1
                m = min(cfg["ema"], (1 + step) / (10 + step))
                with torch.no_grad():
                    for a, b in zip(ema.state_dict().values(), net.state_dict().values()):
                        a.lerp_(b, 1 - m) if a.dtype.is_floating_point else a.copy_(b)
                    fa = (torch.sigmoid(z.float()[:, 1]) * (heat[:, 1] < .01) * ok[:, 0]).amax(1).cpu().numpy()
                hard[k.numpy()] = .5 * hard[k.numpy()] + .5 * fa
                tot += loss.item()
                n += 1
            ap, rec, info = evaluate(ema, dv, cfg, dev)
            log.append(dict(model=short, epoch=ep + 1, loss=tot / max(n, 1), ap=ap, **{f"r{int(100 * a)}": v for a, v in rec.items()}, **info, min=(time.time() - t0) / 60))
            print(f"{short} epoch {ep + 1}/{cfg['epochs']} loss {tot / max(n, 1):.4f}  val AP {ap:.4f}  recall at precision "
                  + " ".join(f"{a}: {v:.3f}" for a, v in rec.items()) + f"  row error p50 {info['e50']:.1f} p90 {info['e90']:.1f}  "
                  f"({info['n_pos']} boundaries, {info['mrows']:.2f} M rows)  {log[-1]['min']:.1f} min", flush=True)
            pd.DataFrame(log).to_csv(f"{OUT}/log.csv", index=False)
        torch.save(dict(name=name, dim=cfg["dim"], state={k: v.half() if v.dtype.is_floating_point else v for k, v in ema.state_dict().items()}), f"{OUT}/{short}.pt.tmp")
        os.replace(f"{OUT}/{short}.pt.tmp", f"{OUT}/{short}.pt")
    json.dump(dict(run=RUN, cfg={k: v for k, v in cfg.items()}), open(f"{OUT}/done.json", "w"))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
