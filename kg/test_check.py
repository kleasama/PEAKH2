"""Tests of kg/check.py: each fault class on a small tree, and the real graph."""
import contextlib
import io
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
            (r / p).parent.mkdir(parents=True, exist_ok=True)
            (r / p).write_text(s)
        return r

    def faults(self, graph, extra=None):
        return check.check(self.tree(graph, extra))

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
        new = ("src/x.cpp", "tests/x.cpp", "bench/x.cpp", "examples/x.cpp")
        self.assertEqual(self.faults(NODE, dict.fromkeys(new, "")), [f"{p}: no node names this file" for p in new])

    def test_missing_label(self):
        self.assertEqual(self.faults(NODE.replace("sec:a", "sec:b")), ["a: doc -> missing label sec:b"])

    def test_member_of_a_template(self):
        g = NODE.replace("m.cpp#foo", "m.cpp#Foo::foo")
        for text in ("void Foo::foo() {}\n", "void Foo<T>::foo() {}\n"):
            self.assertEqual(self.faults(g, {"src/m.cpp": text}), [])
        self.assertEqual(self.faults(g, {"src/m.cpp": "void Foo<T>::foo_2() {}\n"}),
                         ["a: src -> missing symbol src/m.cpp#Foo::foo"])

    def test_case_is_a_test(self):
        g = NODE.replace("src/m.cpp#foo", "src/m.cpp, tests/test_m.cpp#foo")
        for text in ("TEST(foo) {}\n", "TEST_BOTH(foo) {}\n"):
            self.assertEqual(self.faults(g, {"tests/test_m.cpp": text}), [])
        for text in ("// TEST(foo) {}\n", "void foo();\nTEST(foo_2) {}\n"):
            self.assertEqual(self.faults(g, {"tests/test_m.cpp": text}),
                             ["a: src -> missing symbol tests/test_m.cpp#foo"])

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
        a = ".claude/agents/core.md"

        def faults(agent):
            return self.faults(NODE, {a: agent, ".claude/skills/kg/SKILL.md": SKILL})

        self.assertEqual(faults(AGENT), [])
        self.assertEqual(faults(AGENT.replace("name", "tools: Read\nname")), [])
        self.assertEqual(faults(AGENT.replace("[kg]", "[kg, zz]")), [f"{a}: missing skill zz"])
        self.assertEqual(faults(AGENT.replace("core", "x")), [f"{a}: name is not the file name"])
        for bad in ("no front matter", AGENT.replace(": x", ": a: b"), AGENT.replace("name", "nom")):
            self.assertEqual(faults(bad), [f"{a}: front matter needs ['description', 'name', 'skills']"])

    def test_front_matter_of_each_file(self):
        agent, skill = ".claude/agents/x.md", ".claude/skills/kg/SKILL.md"
        extra = {".claude/agents/core.md": AGENT, agent: AGENT, skill: SKILL.replace("description", "text")}
        self.assertEqual(self.faults(NODE, extra), [f"{agent}: name is not the file name",
                                                    f"{skill}: front matter needs ['description', 'name']"])

    def test_show(self):
        r = self.tree(NODE + "- id: b\n  is: y\n  doc: [sec:a]\n  uses: [a]\n")
        self.assertIn("<- uses b: y", check.show(r, "a"))
        self.assertEqual(self.run_main(["--show", "a"], r)[0], 0)
        self.assertEqual(self.run_main(["--show", "c"], r), (1, "c: no such node\n"))

    def test_main(self):
        r = self.tree(NODE)
        self.assertEqual(self.run_main([], r), (0, "kg: ok\n"))
        self.assertEqual(self.run_main(["--foo"], r)[0], 2)
        self.assertEqual(self.run_main([], self.tree(NODE.replace("sec:a", "sec:b")))[0], 1)


class Repo(unittest.TestCase):
    def test_graph_clean(self):
        self.assertEqual(check.check(Path(__file__).resolve().parents[1]), [])


if __name__ == "__main__":
    unittest.main()
