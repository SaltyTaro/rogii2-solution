"""Check the longer continuations at half resolution."""

import fan


def make(key):
    return fan.make(key, scale=2)


if __name__ == "__main__":
    fan.h.main(make, __doc__)
