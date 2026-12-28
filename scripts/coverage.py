"""Line coverage of src/ from a build with PEAKH2_COVERAGE: coverage.py [build dir] [minimum %].

Run ctest in the build first.  Exit 1 if the total is below the minimum (default 95 %).
"""
import json
import pathlib
import subprocess
import sys

root = pathlib.Path(__file__).resolve().parent.parent
build = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else root / 'build/coverage').resolve()
need = float(sys.argv[2]) if len(sys.argv) > 2 else 95.0

notes = sorted(build.glob('CMakeFiles/peakh2.dir/src/*.gcno'))
if not notes:
    sys.exit(f'no coverage notes in {build}')
hits = {}  # file -> line -> largest count (a header line is in more than 1 object)
for note in notes:
    data = note.with_suffix('.gcda')  # absent if no test ran the object: gcov then gives 0
    out = subprocess.run(['gcov', '--json-format', '--stdout', data if data.exists() else note],
                         cwd=build, capture_output=True, text=True, check=True).stdout
    for doc in filter(None, out.splitlines()):
        doc = json.loads(doc)
        for f in doc['files']:
            path = pathlib.Path(doc['current_working_directory'], f['file']).resolve()
            if path.parent != root / 'src' or not f['lines']:
                continue
            lines = hits.setdefault(path.name, {})
            for ln in f['lines']:
                n = ln['line_number']
                lines[n] = max(lines.get(n, 0), ln['count'])


def ranges(miss):
    out = []
    for n in miss:
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ' '.join(f'{a}-{b}' if a != b else f'{a}' for a, b in out)


total = done = 0
print('| file | lines | executed | % | missing |\n|---|---|---|---|---|')
for name, lines in sorted(hits.items()):
    miss = sorted(n for n, c in lines.items() if c == 0)
    ok = len(lines) - len(miss)
    total, done = total + len(lines), done + ok
    print(f'| {name} | {len(lines)} | {ok} | {100 * ok / len(lines):.1f} | {ranges(miss)} |')
pct = 100 * done / max(total, 1)
print(f'| **total** | {total} | {done} | **{pct:.1f}** | |')
sys.exit(pct < need)
