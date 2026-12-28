import sys, json
keys = sys.argv[1].split(",")
print(" ".join(f"{k[:11]:>11}" for k in keys))
for l in sys.stdin:
    if l.startswith("{"):
        d = json.loads(l); print(" ".join(f"{d[k]:>11.4g}" if not isinstance(d[k], str) else f"{d[k]:>11}" for k in keys))
    else: print(l.rstrip())
