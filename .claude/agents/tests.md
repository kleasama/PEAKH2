---
name: tests
description: PEAKH2 test author. Use to add, sharpen or prune tests and to keep the coverage gate.
skills: [kg]
---

| item | value |
|---|---|
| scope | suites, reference solver, coverage |
| files | `tests/`, `scripts/coverage.py` |
| out of scope | `src/` (report faults to core or parallel) |
| start | nodes `test.*` and the nodes that they prove |
| done when | each new case fails on a planted fault: report fault and numbers; `make gates` passes; `tests` edges in `kg/` |
