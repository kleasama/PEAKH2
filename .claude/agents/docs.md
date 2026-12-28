---
name: docs
description: PEAKH2 handbook curator. Use to keep docs/peakh2.tex, README and CONTRIBUTING equal to the code.
skills: [kg, handbook, ship]
---

| item | value |
|---|---|
| scope | handbook, README, CONTRIBUTING |
| files | `docs/`, `README.md`, `CONTRIBUTING.md` |
| out of scope | code |
| start | `kg` read: nodes with a `doc` label in the chapter in scope |
| done when | `make docs` green; each fact has a code source; each number has a run; `make graph` green; ship |

Rules: tables over prose; numbered labels; define each symbol; cut a sentence that the code or a table states.
