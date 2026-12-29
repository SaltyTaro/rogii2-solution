"""Scan mode of every test image (RGB, RGBA, P, 1, L) from the TIFF headers -> test_modes.csv, read by the later stages."""
import glob
import os

import pandas as pd
from PIL import Image

D = os.environ.get("ROGII_DATA", "/data/rogii")
Image.MAX_IMAGE_PIXELS = None
paths = {os.path.basename(p)[:-4]: p for p in glob.glob(f"{D}/test_images_0*/*.tif")}
ids = pd.read_csv(f"{D}/sample_submission.csv", dtype={"id": str}).id
out = pd.DataFrame({"id": ids, "mode": [Image.open(paths[i]).mode for i in ids]})
out.to_csv(f"{D}/test_modes.csv", index=False)
print(out["mode"].value_counts().to_dict())
