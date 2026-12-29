"""Use the earlier decoder profiles on partially corrected shallow strokes."""

import donors
import shallow
import tent


def make(key):
    return tent.make(key, grid=shallow.lattice, extra=donors.add)


if __name__ == "__main__":
    tent.main(make, __doc__)
