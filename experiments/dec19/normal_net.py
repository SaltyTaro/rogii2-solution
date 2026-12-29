"""Cross-fitted estimates of perpendicular coverage for a small local move."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import localize as loc
import break_net as trainer
import contour_net
import normal as nm


def model(width, channels=nm.WIDTH):
    m = loc.Model(width, channels)
    m.net[-1] = nn.Conv2d(width, 4 * nm.N, 1)
    return m.to(memory_format=torch.channels_last)


def read(root, ids):
    return contour_net.data(root, ids, nm)


def mirror(x, fx, fy):
    if not (fx or fy):
        return x
    z = x.flip(1) if fy else x.clone()
    profile = z[..., nm.G :].view(
        *z.shape[:2], nm.SPAN, (x.shape[-1] - nm.G) // nm.SPAN
    )
    if fy:
        z[..., 3].neg_()
        z[..., 6].neg_()
        z[..., 8:16] = z[..., 8:16].flip(-1)
        z[..., 16:24] = -z[..., 16:24].flip(-1)
        z[..., 24:32] = z[..., 24:32].flip(-1)
        z[..., 32:36] = z[..., 32:36].view(*z.shape[:2], 2, 2).flip(-1).flatten(2)
        profile[..., 8:10] = profile[..., 8:10].flip(-1)
    if fx:
        z[..., 2].neg_()
        z[..., 8:16].neg_()
        profile[:] = profile.flip(-2)
    if fx != fy:
        z[..., 5].neg_()
    return z.masked_fill_(z[..., :1] < 0, -1.0)


def loss_fn(p, t, valid):
    shape = (*p.shape[:2], 4, nm.N)
    raw = p.view(*shape)
    y = t[..., :-2].view(*shape).float() / 255
    w = t[..., -2:].float().clamp(max=10).pow(0.67)
    weight = w.repeat(1, 1, 2) * w.new_tensor([1.0, 0.94, 0.39, 0.75])
    offsets = torch.arange(nm.N, dtype=torch.float32) - nm.SEARCH
    spatial = 0.65 + 0.85 * (-offsets.square() / 18).exp()
    err = F.binary_cross_entropy_with_logits(raw, y, reduction="none")
    return ((err * spatial).mean(-1) * weight).sum() / weight.sum().clamp(min=1)


@torch.inference_mode()
def predict(models, x, batch, views):
    out = []
    for b in torch.from_numpy(x).split(batch):
        if not len(b):
            continue
        xi = loc.normalize(b)
        accum = 0.0
        for fx, fy in [(False, False), (True, True), (True, False), (False, True)][
            :views
        ]:
            z = mirror(xi, fx, fy)
            for net in models:
                p = net(z).sigmoid().reshape(*xi.shape[:2], 4, nm.N)
                if fx:
                    p = p.flip(-1)
                if fy:
                    p = p.flip(1)
                accum = accum + p
        out.append((accum.flatten(0, 1) / (views * len(models))).numpy())
    y = np.concatenate(out) if out else np.empty((0, 4, nm.N), np.float32)
    if not np.isfinite(y).all():
        raise ArithmeticError("Invalid scores")
    return y.astype(np.float16)


if __name__ == "__main__":
    p = trainer.parser(__doc__)
    p.set_defaults(
        seed=19204,
        partition=19333,
        batch=112,
        epochs=8,
        pattern="*/index.npy",
        reversal=nm.N,
    )
    a = p.parse_args()
    trainer.execute(a, model, read, mirror, loss_fn, predict)
