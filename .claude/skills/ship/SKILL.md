---
name: ship
description: Commit, push, open a PR and merge in PEAKH2. Use at the end of each change.
---

# Ship

1. Branch from `main`. 1 commit per step. 1 PR per subject.
2. Commit `<area>: <summary>`, lower case. Areas: `core parallel kernel fix perf test bench build ci docs kg release`.
   Body: mechanism and measured effect, <= 5 lines. No co-author lines.
3. Before a push: `make build test graph`, `ruff check .`; `make coverage` if `src/` changed; `make docs` if `docs/` changed.
   The CI (`make ci`) does not run the RWG kernel, more than 2 processes, coverage, lint or the PDF: these are local gates.
4. PR body: table of change and evidence. No prose paragraphs.
5. Merge when `check` is green, the local gates pass and the results have equal bits, or the change of accuracy is in the PR table.
   Ask the owner first for a change of maths, defaults, elimination order or public API.
6. Never skip, disable or loosen a test or a gate to get green.
