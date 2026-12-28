# PEAKH2

Parallel direct solver for EM surface integral equations: H2-matrix, nested ID, RS-S LU; C++20, MPI + OpenMP.

## Load first

| step | need | read |
|---|---|---|
| 1 | a concept | `python3 kg/check.py --show <id>`; ids in `kg/**/*.yaml` |
| 2 | maths, notes | `docs/peakh2.tex` at the `doc` label of the node |
| 3 | code | the `src` path#symbol of the node |
| 4 | proof | the `tests` nodes |

Entry nodes: `solver.facade`, `h2.build`, `rss.factor`, `par.round`.

## Commands

| task | command |
|---|---|
| dependencies | `make deps` (PEAKMOM at the pinned commit) |
| build, test | `make build test` |
| own build tree | `make build test D=build/<label> JOBS=2` |
| 1 suite | `ctest --test-dir build/release -R '^test_solver' --output-on-failure` |
| 1 case | `mpirun -n 3 build/release/tests/test_solver <case>` |
| run | `mpirun -n 4 build/release/ph2_run case ellipsoid n 8000 k 5 eps 1e-4` |
| CI | `make ci` (graph, build without PEAKMOM, suites on 2 cores); coverage, lint, RWG, P > 2, PDF: local only |
| coverage | `make coverage` |
| lint, graph | `ruff check . && make graph` |
| handbook | `make docs` |

## Rules

| item | rule |
|---|---|
| ownership | each block has 1 owner and 1 writer (`par.owner`, `par.writer`) |
| bits | equal bits for any P and any t (`par.bits`) |
| messages | in a colour round only Grams, records and panels travel, never a product G H; between levels and to the root: skeleton blocks (`par.wires`) |
| order | the global elimination order (level, colour, node) is fixed (`rss.order`) |
| scaling | `build_h2` sets D from the near field; ID, couplings, near blocks and LU see `D A D` only, through `Context::entries` (`h2.equilibrate`) |
| errors | input checks run in `together` (exception on all); code that reads entries or sends blocks runs in `guarded` (a fault on 1 process ends the MPI job); there, throw `CollectiveError` only if all processes throw it (`par.errors`) |
| threads | BLAS has 1 thread inside `pfor` (`dense.blas_threads`); a large box runs as tiles whose sizes do not depend on `t` (`dense.tiles`); no lock over an inner `pfor`; MPI calls: main thread only |
| change | code, `docs/peakh2.tex` and `kg/` change together |
| tests | coverage of `src/` >= 95 %; a fix has a test that fails on the old code; do not loosen a gate |
| commit | `<area>: <summary>`, lower case; no co-author lines |
| prose | ASD-STE100, British spelling, minimum words, tables |

Agents: `.claude/agents/`. Skills: `.claude/skills/`.
