"""Learn gained and lost coverage under a tapered local translation."""

import torch
from torch.nn import functional as F

import break_net as trainer
import normal_net
import tent


def network(width, channels=tent.WIDTH):
    net = normal_net.model(width, channels)
    with torch.no_grad():
        b = net.net[-1].bias.view(4, tent.N)
        b[:2] = -4.0
        b[2:] = -2.8
    return net


def loss_fn(p, t, valid):
    logits = p.view(*p.shape[:2], 4, tent.N)
    y = t[..., :-2].float().view_as(logits) / 255.0
    idx = torch.arange(tent.N, dtype=torch.float32) - tent.SEARCH
    weight = (0.65 + 1.2 * (-idx.square() / 23.0).exp()) * (idx.abs() > 0)
    kind = logits.new_tensor([2.2, 2.2, 0.92, 1.0])
    err = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    ok = t[..., -2].float() * valid
    return (((err * weight).mean(-1) * kind).mean(-1) * ok).sum() / ok.sum().clamp(
        min=1.0
    )


if __name__ == "__main__":
    p = trainer.parser(__doc__)
    p.set_defaults(
        seed=19831,
        partition=19803,
        batch=128,
        width=72,
        epochs=9,
        pattern="*/index.npy",
        reversal=tent.N,
    )
    a = p.parse_args()
    trainer.execute(
        a, network, normal_net.read, normal_net.mirror, loss_fn, normal_net.predict
    )
