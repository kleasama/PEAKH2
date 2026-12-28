"""Knowledge graph check: python3 kg/check.py [--no-docs] | --show <id>.

Prints 1 line per fault, else "kg: ok".  Exit code 1 on a fault.
--no-docs accepts a missing handbook; labels are then not checked.
"""
import re
import subprocess
import sys
from pathlib import Path

import yaml

KEYS = {"id", "is", "src", "doc", "uses", "tests", "val"}
LISTS = ("src", "doc", "uses", "tests")
EDGES = ("uses", "tests")
TEX = "docs/peakh2.tex"
COVER = ("CMakeLists.txt", "CMakePresets.json", "Makefile", "pyproject.toml", "CLAUDE.md", "src/*", "tests/*",
         "bench/*", "cmake/*", "scripts/*", "kg/*.py", ".github/workflows/*.yml", ".claude/agents/*.md",
         ".claude/skills/*/SKILL.md")
CITE = ("src/*", "tests/*", "bench/*")
REF = re.compile(r"\b(?:sec|ch|tab|eq|alg|fig|prop):[A-Za-z][\w-]*")
NUM = re.compile(r"//.*\b(?:eqs?\.|[Ss]ection|[Tt]able|[Cc]hapter|Algorithm)\s*\(?\d")
AI = {".claude/agents/*.md": {"name", "description", "skills"}, ".claude/skills/*/SKILL.md": {"name", "description"}}


def load(root):
    nodes, faults = {}, []
    for f in sorted((root / "kg").rglob("*.yaml")):
        for n in yaml.safe_load(f.read_text()) or []:
            i = n.get("id")
            if not i:
                faults.append(f"{f.relative_to(root)}: node without id")
            elif i in nodes:
                faults.append(f"{i}: duplicate id")
            else:
                nodes[i] = n
    return nodes, faults


def check(root, no_docs=False):
    nodes, faults = load(root)
    labels = None  # not known
    if (root / TEX).is_file():
        labels = set(re.findall(r"\\label\{([^}]+)\}", (root / TEX).read_text()))
    elif not no_docs:
        faults.append(f"{TEX}: missing file (--no-docs accepts this)")
    used = set()
    for i, n in nodes.items():
        bad = set(n) - KEYS
        if bad:
            faults.append(f"{i}: unknown keys {sorted(bad)}")
        if not isinstance(n.get("is"), str) or len(n["is"]) > 100:
            faults.append(f"{i}: 'is' missing or over 100 chars")
        if not n.get("src") and not n.get("doc"):
            faults.append(f"{i}: no src and no doc")
        no_list = [k for k in LISTS if not isinstance(n.get(k, []), list)]
        if no_list:
            faults.append(f"{i}: not a list {no_list}")
            continue
        for e in EDGES:
            faults += [f"{i}: {e} -> missing node {t}" for t in n.get(e, []) if t not in nodes]
        if labels is not None:
            faults += [f"{i}: doc -> missing label {d}" for d in n.get("doc", []) if d not in labels]
        for s in n.get("src", []):
            path, _, sym = s.partition("#")
            if not (root / path).is_file():
                faults.append(f"{i}: src -> missing file {path}")
                continue
            used.add(path)
            if sym and not re.search(rf"(?<!\w){re.escape(sym)}(?!\w)", (root / path).read_text()):
                faults.append(f"{i}: src -> missing symbol {s}")
    faults += cycles(nodes)
    for p in files(root, COVER):
        if p not in used:
            faults.append(f"{p}: no node names this file")
    return faults + hidden(root) + cites(root, labels) + front(root)


def files(root, globs):
    return [p.relative_to(root).as_posix() for g in globs for p in sorted(root.glob(g)) if p.is_file()]


def hidden(root):
    """Files of the project that .gitignore keeps out of a commit."""
    if not (root / ".git").exists():
        return []
    r = subprocess.run(["git", "ls-files", "-oi", "--exclude-standard"], cwd=root, capture_output=True, text=True,
                       check=True)
    ignored = set(r.stdout.splitlines())
    return [f"{p}: ignored by git" for p in files(root, COVER + ("kg/**/*.yaml",)) if p in ignored]


def cites(root, labels):
    """Handbook citations in code: labels only, each defined."""
    out = []
    for r in files(root, CITE):
        for n, line in enumerate((root / r).read_text().splitlines(), 1):
            if labels is not None:
                out += [f"{r}:{n}: missing label {x}" for x in REF.findall(line) if x not in labels]
            if NUM.search(line):
                out.append(f"{r}:{n}: number in place of a label")
    return out


def front(root):
    """Front matter of agents and skills: exact keys, name = file name, each listed skill exists."""
    out = []
    skills = {p.parent.name for p in root.glob(".claude/skills/*/SKILL.md")}
    for g, keys in AI.items():
        for r in files(root, (g,)):
            m = re.match(r"---\n(.*?)\n---\n", (root / r).read_text(), re.S)
            try:
                d = yaml.safe_load(m[1]) if m else None
            except yaml.YAMLError:
                d = None
            if not isinstance(d, dict) or set(d) != keys:
                out.append(f"{r}: front matter is not {sorted(keys)}")
                continue
            p = Path(r)
            if d["name"] != (p.parent.name if p.name == "SKILL.md" else p.stem):
                out.append(f"{r}: name is not the file name")
            out += [f"{r}: missing skill {s}" for s in d.get("skills", []) if s not in skills]
    return out


def cycles(nodes):
    """1 fault per uses cycle found by depth-first search."""
    state, out = {}, []

    def edges(i):
        e = nodes[i].get("uses", [])
        return e if isinstance(e, list) else []

    def visit(i, path):
        state[i] = 1
        for j in edges(i):
            if state.get(j) == 1:
                out.append("uses cycle: " + " -> ".join(path[path.index(j):] + [j]))
            elif j in nodes and not state.get(j):
                visit(j, path + [j])
        state[i] = 2

    for i in nodes:
        if not state.get(i):
            visit(i, [i])
    return out


def show(root, i):
    nodes, _ = load(root)
    if i not in nodes:
        return None
    out = [yaml.safe_dump(nodes[i], sort_keys=False).rstrip()]
    for j, n in nodes.items():
        out += [f"<- {e} {j}: {n['is']}" for e in EDGES if i in n.get(e, [])]
    return out


def main(argv, root=Path(__file__).resolve().parents[1]):
    if argv[:1] == ["--show"] and len(argv) == 2:
        out = show(root, argv[1])
        print("\n".join(out or [f"{argv[1]}: no such node"]))
        return 0 if out else 1
    if argv not in ([], ["--no-docs"]):
        print(__doc__.splitlines()[0])
        return 2
    faults = check(root, no_docs=bool(argv))
    print("\n".join(faults) or "kg: ok")
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
