"""Exit 0 if the last 'vs' line of a score_wells.py output shows gains on both b12 and test-mix, else 1.

  python experiments/gate_check.py SCORE_WELLS_OUTPUT.txt
"""
import re
import sys

d = re.findall(r"vs \S+: ([+-][\d.]+) / ([+-][\d.]+)", open(sys.argv[1]).read())
if not d:
    sys.exit("gate: no comparison line found")
b, m = map(float, d[-1])
ok = b > 0 and m > 0
print(f"gate: b12 {b:+.6f}  test-mix {m:+.6f} -> {'PASS' if ok else 'STOP'}")
sys.exit(0 if ok else 1)
