"""Table of keys from the JSON lines of ph2_run: python3 scripts/show.py N,P,t_factor < lines.

1 row for the repetitions of 1 run: equal case, N, k, eps, nodes, P, t and equal bits of x (x_hash).
Lines of ph2_replay: also equal model (0: its run, 1: model).
A key with more than 1 value in a row shows its least and its largest value.
"""
import json
import sys

RUN = ("case", "N", "k", "eps", "nodes", "P", "t", "x_hash", "model")


def cell(lines, key):
    values = [d[key] for d in lines if d.get(key) is not None]
    if not values:
        return "-"
    shown = [f"{v:.4g}" if isinstance(v, float) else str(v) for v in (min(values), max(values))]
    return "..".join(dict.fromkeys(shown))


def table(lines, keys):
    """Rows of text; other lines than JSON go first."""
    runs, rows = {}, [line.rstrip() for line in lines if not line.startswith("{")]
    for d in (json.loads(line) for line in lines if line.startswith("{")):
        runs.setdefault(tuple(d.get(k) for k in RUN), []).append(d)
    cells = [["runs", *keys]] + [[str(len(r)), *(cell(r, k) for k in keys)] for r in runs.values()]
    width = [max(map(len, c)) for c in zip(*cells)]
    return rows + ["  ".join(c.rjust(w) for c, w in zip(row, width)) for row in cells]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print("\n".join(table(sys.stdin.readlines(), sys.argv[1].split(","))))
