"""First pass of swapfix.py on the second labelled file: its out-of-fold decisions at P >= 0.4 -> eval/rt1fc-b41fs2."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
import pandas as pd  # noqa: E402

import multiplicity as MU  # noqa: E402
import swapfix as S  # noqa: E402
import zonecut as ZC  # noqa: E402
from multiplicity import MAIN  # noqa: E402

if __name__ == "__main__":
    D = pd.read_parquet(f"{S.WD}/oof_rtb4-b41fjs2.parquet")
    MU.write_sub(S.write_back(ZC.read("rt1fc-b41f", MAIN, False), S.choose(D[D.tag == "sr2"], .4), 40),
                 f"{MAIN}/eval/rt1fc-b41fs2/submission.csv.zip")
