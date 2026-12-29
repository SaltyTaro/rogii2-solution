"""Infer how far a reversal reaches from image evidence on both arms."""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import arms
import break_net as trainer
import localize as loc


def model(width):
    net = loc.Model(width, arms.WIDTH)
    net.net[-1] = nn.Conv2d(width, 6, 1)
    return net.to(memory_format=torch.channels_last)


def read(root, ids):
    x, y = [], []
    for key in ids:
        lab = np.load(root / key / "target.npy")
        keep = lab[:, 0, 0] != 255
        x.append(np.load(root / key / "input.npy")[keep])
        y.append(lab[keep])
    return torch.from_numpy(np.concatenate(x)), torch.from_numpy(np.concatenate(y))


def mirror(x, fy, _):
    # Reflection in depth exchanges the order of the two arms.
    if not fy:
        return x
    z = x.clone()
    z[..., 3].neg_()
    z[..., 6:16] = x[..., 6:16].view(*x.shape[:2], 2, 5).flip(-2).flatten(2)
    z[..., 6:16:5].neg_()
    z[..., arms.G :] = (
        x[..., arms.G :].view(*x.shape[:2], arms.H, arms.C).flip(-2).flatten(2)
    )
    return z


def loss_fn(z, y, valid):
    t = y.float().div_(254)
    weights = z.new_tensor([1.2, 1.9, 0.4, 0.5, 0.5, 0.4])
    d = torch.arange(arms.LEFT + 1, arms.RIGHT, 2, dtype=z.dtype)
    spatial = (0.48 + 1.55 * (-d.abs() / 21).exp()).view(1, -1, 1)
    loss = F.binary_cross_entropy_with_logits(z, t, reduction="none")
    return (loss * weights * spatial).mean() * 6


@torch.inference_mode()
def predict(models, x, batch, views):
    out = []
    for b in torch.from_numpy(x).split(batch):
        if not len(b):
            continue
        xi = loc.normalize(b)
        probs = []
        for v in range(views):
            z = mirror(xi, v == 1, False)
            for net in models:
                probs.append(net(z).sigmoid())
        out.append(torch.stack(probs).mean(0).numpy())
    y = np.concatenate(out) if out else np.empty((0, arms.N, 6), np.float32)
    if not np.isfinite(y).all():
        raise ArithmeticError("Nonfinite predictions")
    return y.astype(np.float16)


if __name__ == "__main__":
    parser = trainer.parser(__doc__)
    parser.set_defaults(batch=384, epochs=8, width=64, seed=19015, reverse_seq=False)
    a = parser.parse_args()
    if a.views > 2:
        parser.error("At most two views")
    trainer.execute(a, model, read, mirror, loss_fn, predict)
