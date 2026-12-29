"""Learn changes in local overlap from horizontal and vertical movements."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import axis
import break_net as trainer
import contour_net
import localize as loc
import tent


def model(width):
    net = loc.Model(width, axis.WIDTH)
    net.net[-1] = nn.Conv2d(width, axis.LABELS - 2, 1)
    with torch.no_grad():
        b = net.net[-1].bias.view(2, 4, tent.N)
        b[:, :2] = -4.0
        b[:, 2:] = -2.8
    return net.to(memory_format=torch.channels_last)


def data(root, keys):
    return contour_net.data(root, keys, axis)


def reflect(z, fx, fy):
    if not (fx or fy):
        return z
    x, y = z.chunk(2, dim=-1)

    def rev(v):
        return v.reshape(*v.shape[:2], 4, tent.N).flip(-1).flatten(2)

    return torch.cat((rev(x) if fx else x, rev(y) if fy else y), dim=-1)


def loss_fn(p, t, valid):
    logits = p.reshape(*p.shape[:2], 2, 4, tent.N)
    y = t[..., :-2].float().view_as(logits) / 255.0
    idx = torch.arange(tent.N, dtype=torch.float32) - tent.SEARCH
    w = (0.65 + 1.35 * (-idx.square() / 22).exp()) * (idx.abs() > 0)
    kind = logits.new_tensor([2.2, 2.2, 0.92, 1.0])
    err = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    good = t[..., -2].float() * valid
    loss = ((err * w).mean(-1) * kind).mean((-1, -2))
    return (loss * good).sum() / good.sum().clamp(min=1.0)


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
            z = contour_net.transform(xi, fx, fy)
            for net in models:
                y = reflect(net(z).sigmoid(), fx, fy)
                accum = accum + (y.flip(1) if fy else y)
        out.append((accum.reshape(-1, 2, 4, tent.N) / (views * len(models))).numpy())
    y = np.concatenate(out) if out else np.empty((0, 2, 4, tent.N), np.float32)
    if not np.isfinite(y).all():
        raise ArithmeticError("Invalid predictions")
    return y.astype(np.float16)


if __name__ == "__main__":
    p = trainer.parser(__doc__)
    p.set_defaults(
        seed=19976,
        partition=19906,
        batch=112,
        width=80,
        epochs=9,
        pattern="*/index.npy",
        reflect=reflect,
    )
    trainer.execute(
        p.parse_args(), model, data, contour_net.transform, loss_fn, predict
    )
