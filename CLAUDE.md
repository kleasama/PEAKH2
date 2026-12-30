# PEAKH2

Parallel direct solver for EM surface integral equations: H2-matrix, nested ID, RS-S LU; C++20, MPI + OpenMP.

@CONTRIBUTING.md

## Load first

| step | need | read |
|---|---|---|
| 1 | a concept | `python3 kg/check.py --show <id>`; ids in `kg/**/*.yaml` |
| 2 | maths, notes | `docs/peakh2.tex` at the `doc` label of the node |
| 3 | code | the `src` path#symbol of the node |
| 4 | proof | the `tests` nodes |

Entry nodes: `solver.facade`, `h2.build`, `rss.factor`, `par.round`.

## Commands

All other commands: top of the `Makefile`. As root, for `mpirun`:
`export OMP_NUM_THREADS=1 OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1`.

| task | command |
|---|---|
| 1 suite | `ctest --test-dir build/release -R '^test_solver' --output-on-failure` (`test_solver.p3t1`: P = 3, t = 1) |
| 1 case | `mpirun --oversubscribe --bind-to none -n 3 build/release/tests/test_solver <case>` |
| run | `mpirun --oversubscribe --bind-to none -n 4 build/release/ph2_run case ellipsoid n 8000 k 5 eps 1e-4` |
| other work on the same machine | `make` with `D=build/<label> JOBS=2` |
