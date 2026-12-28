---
name: build-test
description: Build PEAKH2 and run all suites, 1 suite, 1 case, the sanitizers or the coverage gate. Use after a change to src/, tests/ or CMake.
---

# Build and test

| step | command | when |
|---|---|---|
| dependencies | `make deps` | first build, new PEAKMOM pin |
| build | `make build` | always |
| all suites | `make test` | before a push |
| 1 suite | `ctest --test-dir build/release -R '^test_solver' --output-on-failure` | during a fix |
| 1 case | `mpirun -n 3 build/release/tests/test_solver same_bits_as_one_process` | during a fix |
| sanitizers | `make asan` | change of memory or index code |
| coverage | `make coverage` (gate 95 %) | new or removed code |
| shared machine | add `D=build/<label> JOBS=2` | other agents build at the same time |

Rules:
- As root: `export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1`. More processes than cores: `mpirun --oversubscribe --bind-to none`.
- `ph2_test(<file> PROCS 1 2 3 THREADS 2 ARG a)` in `tests/unit.cmake` or `tests/solver.cmake` adds a suite. ctest name: `<file>.p<P>t<t>`, with `ARG`: `<file>.<a>.p<P>t<t>`.
- `TEST(name)` in a suite adds a case. All processes run each case.
- A fix adds a case that fails on the old code.
