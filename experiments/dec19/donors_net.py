"""Estimate local changes in coverage given five earlier sets of traces."""

import break_net as trainer
import contour_net
import donors
import normal_net
import tent
import tent_net


def network(width):
    return tent_net.network(width, donors.WIDTH)


def read(root, ids):
    return contour_net.data(root, ids, donors)


if __name__ == "__main__":
    p = trainer.parser(__doc__)
    p.set_defaults(
        seed=196578,
        partition=196126,
        batch=112,
        width=80,
        epochs=10,
        pattern="*/index.npy",
        reversal=tent.N,
    )
    trainer.execute(
        p.parse_args(),
        network,
        read,
        normal_net.mirror,
        tent_net.loss_fn,
        normal_net.predict,
    )
