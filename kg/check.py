r"""Knowledge graph check: python3 kg/check.py | --show <id>.

Checks names only (paths, symbols, labels, ids), not the text of a node.
Prints 1 line per fault, else "kg: ok".  Exit code 1 on a fault.

Node: 1 concept, src or doc, no other keys.
  id     <area>.<concept>[.<part>], unique
  is     1 line of at most 100 characters
  src    implemented in: path or path#symbol (whole word, same case; Rss::pivot is permitted);
         the parameter of a template is not in the name: Rss::solve is Rss<T>::solve;
         path of a suite tests/test_*.cpp: the symbol is a case, TEST(symbol) or TEST_BOTH(symbol)
  doc    defined in: \label of docs/peakh2.tex
  uses   depends on: node ids, no cycle
  tests  proved by: node ids test.*
"""
import re
import sys
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

import yaml

LISTS = ("src", "doc", "uses", "tests")
KEYS = {"id", "is", *LISTS}
EDGES = ("uses", "tests")
TEX = "docs/peakh2.tex"
CODE = ("src/*", "tests/*", "bench/*", "examples/*")
SUITE = re.compile(r"tests/test_\w+\.cpp")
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


def check(root):
    nodes, faults = load(root)
    labels = set(re.findall(r"\\label\{([^}]+)\}", (root / TEX).read_text()))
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
        faults += [f"{i}: doc -> missing label {d}" for d in n.get("doc", []) if d not in labels]
        for s in n.get("src", []):
            path, _, sym = s.partition("#")
            if not (root / path).is_file():
                faults.append(f"{i}: src -> missing file {path}")
                continue
            used.add(path)
            if sym and not defines(path, sym, (root / path).read_text()):
                faults.append(f"{i}: src -> missing symbol {s}")
    faults += [f"{p}: no node names this file" for p in files(root, CODE) if p not in used]
    return faults + cycles(nodes) + cites(root, labels) + front(root)


def defines(path, sym, text):
    """True if the text holds the symbol; a name in a comment is not a test case."""
    name = re.escape(sym)
    if SUITE.fullmatch(path):
        pattern = rf"^TEST(_BOTH)?\({name}\)"
    else:
        pattern = rf"(?<!\w){name.replace('::', '(<T>)?::')}(?!\w)"
    return re.search(pattern, text, re.M)


def files(root, globs):
    return [p.relative_to(root).as_posix() for g in globs for p in sorted(root.glob(g)) if p.is_file()]


def cites(root, labels):
    """Handbook citations in code: labels only, each defined."""
    out = []
    for r in files(root, CODE):
        for n, line in enumerate((root / r).read_text().splitlines(), 1):
            out += [f"{r}:{n}: missing label {x}" for x in REF.findall(line) if x not in labels]
            if NUM.search(line):
                out.append(f"{r}:{n}: number in place of a label")
    return out


def front(root):
    """Front matter of agents and skills: required keys, name = file name, each listed skill exists."""
    out = []
    skills = {p.parent.name for p in root.glob(".claude/skills/*/SKILL.md")}
    for g, keys in AI.items():
        for r in files(root, (g,)):
            m = re.match(r"---\n(.*?)\n---\n", (root / r).read_text(), re.S)
            try:
                d = yaml.safe_load(m[1]) if m else None
            except yaml.YAMLError:
                d = None
            if not isinstance(d, dict) or not keys <= set(d):
                out.append(f"{r}: front matter needs {sorted(keys)}")
                continue
            p = Path(r)
            if d["name"] != (p.parent.name if p.name == "SKILL.md" else p.stem):
                out.append(f"{r}: name is not the file name")
            out += [f"{r}: missing skill {s}" for s in d.get("skills", []) if s not in skills]
    return out


def cycles(nodes):
    """At most 1 fault: the first cycle of uses edges."""
    uses = {i: n["uses"] for i, n in nodes.items() if isinstance(n.get("uses"), list)}
    try:
        TopologicalSorter(uses).prepare()
    except CycleError as e:
        return ["uses cycle: " + " -> ".join(reversed(e.args[1]))]
    return []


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
    if argv:
        print(__doc__.splitlines()[0])
        return 2
    faults = check(root)
    print("\n".join(faults) or "kg: ok")
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
