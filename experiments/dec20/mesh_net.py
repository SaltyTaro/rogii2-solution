"""Learn the precision and recall changes of a local deformation."""

import break_net as trainer
import contour_net
import normal_net
import tent_net
import mesh


def network(width):
    return tent_net.network(width, mesh.WIDTH)


def read(root, ids):
    return contour_net.data(root, ids, mesh)


if __name__ == "__main__":
    p = trainer.parser(__doc__)
    p.set_defaults(
        seed=200326,
        partition=200303,
        batch=126,
        width=80,
        epochs=9,
        pattern="*/index.npy",
        reversal=mesh.nm.N,
    )
    trainer.execute(
        p.parse_args(),
        network,
        read,
        normal_net.mirror,
        tent_net.loss_fn,
        normal_net.predict,
    )
