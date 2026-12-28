"""Tests of kg/check.py: each fault class on a small tree, and the real graph."""
import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path

import check

NODE = "- id: a\n  is: x\n  src: [src/m.cpp#foo]\n  doc: [sec:a]\n"
AGENT = "---\nname: core\ndescription: x\nskills: [kg]\n---\n"
SKILL = "---\nname: kg\ndescription: x\n---\n"


class Tree(unittest.TestCase):
    def tree(self, graph, extra=None):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        r = Path(d.name)
        t = {"docs/peakh2.tex": r"\label{sec:a}", "src/m.cpp": "void Rss::foo(int n) {}\n", "kg/g.yaml": graph}
        t.update(extra or {})
        for p, s in t.items():
            if s is None:
                continue
            (r / p).parent.mkdir(parents=True, exist_ok=True)
            (r / p).write_text(s)
        return r

    def faults(self, graph, extra=None, **kw):
        return check.check(self.tree(graph, extra), **kw)

    def run_main(self, argv, root):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = check.main(argv, root)
        return code, out.getvalue()

    def test_ok(self):
        self.assertEqual(self.faults(NODE), [])

    def test_scoped_symbol(self):
        self.assertEqual(self.faults(NODE.replace("#foo", "#Rss::foo")), [])

    def test_missing_symbol(self):
        for s in ("bar", "fo", "Foo"):
            self.assertEqual(self.faults(NODE.replace("#foo", "#" + s)), [f"a: src -> missing symbol src/m.cpp#{s}"])

    def test_missing_file(self):
        self.assertEqual(self.faults(NODE.replace("m.cpp", "z.cpp")),
                         ["a: src -> missing file src/z.cpp", "src/m.cpp: no node names this file"])

    def test_missing_label(self):
        self.assertEqual(self.faults(NODE.replace("sec:a", "sec:b")), ["a: doc -> missing label sec:b"])

    def test_no_docs(self):
        g, x = NODE.replace("sec:a", "sec:b"), {"docs/peakh2.tex": None}
        self.assertEqual(self.faults(g, x), ["docs/peakh2.tex: missing file (--no-docs accepts this)"])
        self.assertEqual(self.faults(g, x, no_docs=True), [])
        # The flag accepts a missing file only: labels of an existing file are checked.
        self.assertEqual(self.faults(g, no_docs=True), ["a: doc -> missing label sec:b"])

    def test_file_ignored_by_git(self):
        r = self.tree(NODE, {"kg/build/b.yaml": NODE.replace("id: a", "id: b"), "build/x.o": "",
                             ".gitignore": "build/\n"})
        self.assertEqual(check.check(r), [])  # not a repository
        subprocess.run(["git", "init", "-q", str(r)], check=True)
        self.assertEqual(check.check(r), ["kg/build/b.yaml: ignored by git"])
        (r / ".gitignore").write_text("/build/\n")
        self.assertEqual(check.check(r), [])

    def test_cite(self):
        s = "void foo();  // sec:a, tab:z\n// see Table 3\n"
        self.assertEqual(self.faults(NODE, {"src/m.cpp": s}),
                         ["src/m.cpp:1: missing label tab:z", "src/m.cpp:2: number in place of a label"])

    def test_dangling_edge(self):
        self.assertEqual(self.faults(NODE + "  uses: [b]\n  tests: [a, c]\n"),
                         ["a: uses -> missing node b", "a: tests -> missing node c"])

    def test_cycle(self):
        g = NODE + "  uses: [b]\n- {id: b, is: y, doc: [sec:a], uses: [c]}\n- {id: c, is: z, doc: [sec:a], uses: [b]}\n"
        self.assertEqual(self.faults(g), ["uses cycle: b -> c -> b"])

    def test_bad_node(self):
        g = NODE.replace("is: x", "is: " + "y" * 101) + "  why: z\n- {id: b, is: y}\n- {id: c, is: y, doc: sec:a}\n"
        self.assertEqual(self.faults(g), ["a: unknown keys ['why']", "a: 'is' missing or over 100 chars",
                                          "b: no src and no doc",
                                          "c: not a list ['doc']"])

    def test_duplicate_and_no_id(self):
        self.assertEqual(self.faults(NODE + NODE + "- is: z\n"), ["a: duplicate id", "kg/g.yaml: node without id"])

    def test_front_matter(self):
        a, s = ".claude/agents/core.md", ".claude/skills/kg/SKILL.md"
        g = NODE + f"- {{id: b, is: y, src: [{a}, {s}]}}\n"
        self.assertEqual(self.faults(g, {a: AGENT, s: SKILL}), [])
        self.assertEqual(self.faults(g, {a: AGENT.replace("[kg]", "[kg, zz]"), s: SKILL}), [f"{a}: missing skill zz"])
        self.assertEqual(self.faults(g, {a: AGENT.replace("core", "x"), s: SKILL}), [f"{a}: name is not the file name"])
        for bad in ("no front matter", AGENT.replace(": x", ": a: b"), AGENT.replace("name", "nom")):
            self.assertEqual(self.faults(g, {a: bad, s: SKILL}),
                             [f"{a}: front matter is not ['description', 'name', 'skills']"])

    def test_show(self):
        r = self.tree(NODE + "- id: b\n  is: y\n  doc: [sec:a]\n  uses: [a]\n")
        self.assertIn("<- uses b: y", check.show(r, "a"))
        self.assertEqual(self.run_main(["--show", "a"], r)[0], 0)
        self.assertEqual(self.run_main(["--show", "c"], r), (1, "c: no such node\n"))

    def test_main(self):
        r = self.tree(NODE)
        self.assertEqual(self.run_main([], r), (0, "kg: ok\n"))
        self.assertEqual(self.run_main(["--no-docs"], r), (0, "kg: ok\n"))
        self.assertEqual(self.run_main(["--nodocs"], r)[0], 2)
        self.assertEqual(self.run_main([], self.tree(NODE.replace("sec:a", "sec:b")))[0], 1)


class Repo(unittest.TestCase):
    def test_graph_clean(self):
        self.assertEqual(check.check(Path(__file__).resolve().parents[1]), [])


if __name__ == "__main__":
    unittest.main()
