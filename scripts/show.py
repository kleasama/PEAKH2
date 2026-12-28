"""Table of selected keys from the JSON lines of ph2_run: python3 scripts/show.py N,P,t_factor < lines."""
import json
import sys

keys = sys.argv[1].split(",")
print(" ".join(f"{k[:11]:>11}" for k in keys))
for line in sys.stdin:
    if line.startswith("{"):
        d = json.loads(line)
        print(" ".join(f"{d[k]:>11}" if isinstance(d[k], str) else f"{d[k]:>11.4g}" for k in keys))
    else:
        print(line.rstrip())
