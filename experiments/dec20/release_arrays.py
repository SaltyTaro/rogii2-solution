"""Release generated arrays while keeping the table and log files."""

import argparse
from pathlib import Path
import os
import re


def release(root, name):
    if not re.fullmatch("[a-z][a-z0-9_]*", name):
        raise ValueError("Expected a stage name")
    path = root / name
    if path.resolve(strict=True) != path or not path.is_dir():
        raise ValueError(path)
    files = list(path.glob("*.np[zy]")) + list(path.glob("????????/*.npy"))
    if any(p.resolve() != p or not p.is_file() for p in files):
        raise ValueError("Unexpected file or symlink")
    print(name, len(files), "arrays", sum(p.stat().st_size for p in files), "bytes")
    for p in files:
        p.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stages", nargs="+")
    root = Path(os.environ["T"]).resolve(strict=True)
    if root == Path(root.anchor) or root == Path(os.environ["U"]).resolve():
        raise ValueError("Expected a separate temporary directory")
    for stage in p.parse_args().stages:
        release(root, stage)
