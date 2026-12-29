"""Test a smaller support radius on the curve after the two-axis update."""

import tent

STEP = 2.55
RADIUS = 3.55
MAXMOVE = 3.6
LIMIT = 8.0


def build(key):
    return tent.make(key, STEP, RADIUS, MAXMOVE, LIMIT)


if __name__ == "__main__":
    tent.main(build, __doc__)
