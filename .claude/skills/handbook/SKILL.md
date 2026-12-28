---
name: handbook
description: Edit the PEAKH2 handbook docs/peakh2.tex and keep it equal to the code. Use for each doc change.
---

# Handbook

| rule | detail |
|---|---|
| source | `docs/peakh2.tex` only; README and CONTRIBUTING point to it |
| labels | each chapter, section, equation, algorithm, table and figure: `ch: sec: eq: alg: tab: fig: prop:` |
| cite | `\ref`, `\eqref`; never a hard number. In code comments: the label, for example `eq:schur` |
| style | tables over prose; ASD-STE100; British spelling; each symbol defined; no "now", "new", "today" |
| rename a label | update `doc` in `kg/` in the same commit |
| sync | each code change has its doc change: algorithm, defaults, options, source map |
| numbers | each measured number has a run (N, k, eps, P, t, machine) |

Build: `make docs` (output `docs/peakh2.pdf`, commit it). Then `make graph`.
