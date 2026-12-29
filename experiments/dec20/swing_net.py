"""Estimate local gains and losses by following a pen through the bundle."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import break_net as trainer
import localize as loc
import swing as s


def network(width):
    net = loc.Model(width, s.WIDTH)
    net.net[-1] = nn.Conv2d(width, s.N * 4, 1)
    with torch.no_grad():
        net.net[-1].bias.view(4, s.N)[:2] = -4.7
        net.net[-1].bias.view(4, s.N)[2:] = -2.0
    return net.to(memory_format=torch.channels_last)


def mirror(z, fx, fy):
    if not fx and not fy:
        return z
    x = z.flip(1) if fy else z.clone()
    if fx:
        x[..., 1 : 1 + s.X + 2 * s.V].neg_()
    if fy:
        x[..., 1 + s.X : 1 + s.X + s.V].neg_()
    return x.masked_fill_(x[..., :1] < 0.0, -1.0)


def read(root, ids):
    items = []
    for k in ids:
        y = np.load(root / k / "target.npy")
        use = y[..., -1].sum(1) > 30
        if use.any():
            items.append([np.load(root / k / "input.npy")[use], y[use]])
    return [torch.from_numpy(np.concatenate(v)) for v in zip(*items)]


def loss_fn(p, t, valid):
    logits = p.view(*p.shape[:2], 4, s.N)
    y = t[..., :-1].float().view_as(logits) / 255.0
    offsets = torch.arange(s.N) - s.HALF
    level = (0.53 + 1.6 * (-offsets.square() / 26.0).exp()) * (offsets != 0)
    weights = logits.new_tensor([2.2, 2.2, 0.91, 0.94])
    err = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    ok = t[..., -1].float() * valid
    return (((err * level).mean(-1) * weights).mean(-1) * ok).sum() / ok.sum().clamp(
        min=1.0
    )


@torch.inference_mode()
def predict(models, x, batch, views):
    result = []
    for block in torch.from_numpy(x).split(batch):
        xi = loc.normalize(block)
        outs = []
        for fx, fy in [(False, False), (True, True), (False, True), (True, False)][
            :views
        ]:
            xx = mirror(xi, fx, fy)
            for net in models:
                prob = net(xx).sigmoid().view(*xx.shape[:2], 4, s.N)
                if fx:
                    prob = prob.flip(-1)
                if fy:
                    prob = prob.flip(1)
                outs.append(prob)
        y = torch.stack(outs).mean(0)
        y[..., s.HALF] = 0.0
        y = y[:, :, 0] + y[:, :, 1] - y[:, :, 2] - y[:, :, 3]
        y.masked_fill_(xi[..., :1] < 0.0, 0.0)
        result.append(y.numpy())
    ans = np.concatenate(result)
    if not np.isfinite(ans).all():
        raise ValueError("Nonfinite shift")
    return ans.astype(np.float16)


if __name__ == "__main__":
    p = trainer.parser(__doc__)
    p.set_defaults(
        seed=200469,
        partition=200461,
        batch=48,
        width=72,
        epochs=10,
        pattern="*/index.npy",
        reversal=s.N,
        views=4,
    )
    trainer.execute(p.parse_args(), network, read, mirror, loss_fn, predict)
