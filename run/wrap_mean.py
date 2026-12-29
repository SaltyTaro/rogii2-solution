"""Mean (in logits) of several wrap networks' outputs: wrap_mean.py OUT RUN [RUN ...], folders under wrapnet/."""
import glob
import os
import shutil
import sys

import numpy as np

R = os.environ.get("ROGII_DATA", "/data/rogii") + "/wrapnet"
out, runs = sys.argv[1], sys.argv[2:]
os.makedirs(f"{R}/{out}/pred", exist_ok=True)


def logit(p):
    p = np.clip(p, .002, .998)
    return np.log(p / (1 - p))


for f in sorted(glob.glob(f"{R}/{runs[0]}/pred/pred_*.npz")):
    b = os.path.basename(f)
    z = sum(logit(np.load(f"{R}/{r}/pred/{b}")["P"].astype(np.float32) / 255) for r in runs) / len(runs)
    np.savez_compressed(f"{R}/{out}/pred/{b}", P=(255 / (1 + np.exp(-z))).round().astype(np.uint8))
    shutil.copy(f[:-4] + ".csv", f"{R}/{out}/pred/")
print(out, len(os.listdir(f"{R}/{out}/pred")), "files")
