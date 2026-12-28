# Contributing to PEAKH2

Handbook: `docs/peakh2.pdf` (source `docs/peakh2.tex`). Commands: `Makefile`, `CLAUDE.md`.

## Conventions

| item | rule |
|---|---|
| commit | `<area>: <summary>`, lower case (`core`, `parallel`, `kernel`, `fix`, `perf`, `test`, `bench`, `build`, `ci`, `docs`, `kg`, `release`); body: mechanism and measured effect, <= 5 lines; no co-author lines |
| C++ | C++20, namespace `ph2`; 1 contract comment per non-trivial function; no warnings with `-Wall -Wextra -Wpedantic` |
| blocks | 1 owner and 1 writer per block; sums in ascending node order |
| bits | equal bits for any process count P and thread count t: no reduction of rounded sums across processes, no order that depends on P or t |
| messages | blocks through `Exchange` or `share_*`; in a colour round send Grams, records and panels, never a product G H |
| threads | `pfor` over tasks, inner `pfor` for the tiles of a large box; BLAS has 1 thread; MPI calls from the main thread |
| tests | each fix adds a case in `tests/` that fails on the old code; coverage of `src/` >= 95 % (`make coverage`) |
| results | no loss of accuracy; give N, k, eps, P, t and the machine for each time |
| Python | `ruff check .` (rules in `pyproject.toml`) |
| docs | `peakh2.tex`, rebuilt `peakh2.pdf` and `README.md` in the same commit as the code |
| graph | `kg/` nodes match code and handbook (`make graph`) |

## Pull requests

1. Branch from `main`. 1 commit per step. 1 PR per subject.
2. Before each push:

| change | gates |
|---|---|
| all | `make build test graph`, `ruff check .` |
| `src/` | `make coverage`; memory or index code also `make asan` |
| handbook | `make docs` |

3. The CI job `check` (`make ci`) must pass.
4. Ask the owner first for a change of maths, defaults, elimination order or public API.
