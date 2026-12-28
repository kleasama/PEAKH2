# PEAKH2

Parallel direct solver for electromagnetic surface integral equations. The matrix is complex and not symmetric.

| step | method |
|---|---|
| compress | H2-matrix: nested interpolative decomposition, then Gram recompression |
| factor | RS-S LU (recursive strong skeletonisation), colour by colour |
| solve | forward and backward sweep, many right-hand sides |
| parallel | MPI + OpenMP, 1 owner per block; equal bits for any process and thread count |
| entries | RWG functions through PEAKMOM (EFIE, MFIE, CFIE); synthetic point kernels |

## Build

```sh
make deps          # PEAKMOM -> deps/peakmom; from a local clone: PEAKMOM=<path>
make build test    # programs in build/release
```

Tools: GCC >= 13 (C++, Fortran), CMake >= 3.22, Ninja, Open MPI, OpenBLAS, Python 3 with PyYAML.
Ubuntu 24.04: `apt install g++ gfortran cmake ninja-build libopenmpi-dev openmpi-bin libopenblas-dev python3-yaml`.

## Run

```sh
export OMP_NUM_THREADS=1
mpirun -n 4 build/release/ph2_run case ellipsoid n 8000 k 5 eps 1e-4
mpirun -n 4 build/release/ph2_run case rwg n 10 k 3 alpha 0.5 dense 1   # CFIE sphere, error against dense LU
```

Output: 1 JSON line. `python3 scripts/show.py N,P,t_build,t_factor,residual` prints a table from these lines.
`make bench` runs P = 1, 2, 4 and the replay model (`ph2_replay`).

## Options of `ph2_run` (name value pairs)

| name | default | meaning |
|---|---|---|
| `case` | ellipsoid | `ellipsoid`, `sphere`, `plates`: second-kind point kernel; `first`: first kind; `rwg`: sphere; `rwg_plate` |
| `n` | 8000 | points; `rwg`: edge divisions (30 n^2 unknowns); `rwg_plate`: n x n cells |
| `k` | 1 | wavenumber; the bodies have a size of about 1 |
| `eps` | 1e-4 | target tolerance |
| `eta` | 2 | admissibility: far if max diameter <= eta x distance |
| `nleaf` | 50 | maximum leaf size |
| `alpha` | 0.5 | `rwg`: 1 EFIE, 0 MFIE, between: CFIE |
| `nrhs` | 1 | right-hand sides |
| `dense` | 0 | 1: error against dense LU |
| `gap` | 0 | > 0: cut the tree at coordinate gaps (multi-sheet bodies) |
| `sample` | 1 | scale of the first far-field sample; larger for a sparse far field |
| `check` | 16 | near and random far columns (each) that test the ID; a box that fails keeps its columns and gets 1.5 x the sample; 0: no test |
| `equilibrate` | 1 | scale A to D A D, D from the near field, for meshes with small and large elements; 0: off |
| `id` | 20 | ID tolerance = eps / id |
| `guard` | 2e-5 | smallest pivot ratio (at least 1e-12); weaker directions go to the skeleton |
| `screen` | 200 | skip updates below eps x scale / screen; 0: never |
| `root` | 96 | column tile of the root LU |

Threads: `OMP_NUM_THREADS`.

## C++ use

```cpp
#include "solver.hpp"
ph2::Options o;                      // o.eps = 1e-4
ph2::Solver s(kernel, o);            // kernel: a ph2::Kernel; MPI_COMM_WORLD
s.build();
s.factor();
ph2::Mat x = s.solve(s.scatter(b));  // local rows
ph2::Mat full = s.gather(x);         // small problems
```

| item | rule |
|---|---|
| kernel | entries finite; relative noise below `eps` / 20, else the build is slow |
| wrong input on 1 of several processes | exception on all |
| later error on 1 of several processes | 1 line on `stderr`, then the MPI job ends; on 1 process: exception |
| singular matrix | `Stats::root_pivot` below 1e-9 |

## Results

4 cores of 1 virtual machine, ellipsoid, `k` 10, `eps` 1e-4; P processes, t threads:

| N | P | t | build (s) | LU (s) | solve (s) | residual | largest memory of 1 process (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 000 | 1 | 1 | 6.7 | 4.1 | 0.14 | 8e-5 | 536 |
| 32 000 | 1 | 4 | 2.2 | 1.4 | 0.06 | 8e-5 | 517 |
| 128 000 | 4 | 1 | 8.6 | 5.7 | 0.24 | 9e-5 | 481 |
| 512 000 | 1 | 4 | 30.3 | 20.6 | 1.23 | 6e-5 | 6098 |
| 512 000 | 4 | 1 | 29.1 | 16.1 | 0.97 | 6e-5 | 1719 |

Sphere against the Mie series (RWG, CFIE, N = 12 000, `k` 10): far-field error 0.6 %.

No run on more than 1 node exists. The replay model shows the limit of the LU with many processes: section "Scaling".

Handbook: `docs/peakh2.pdf`. Contributors: `CONTRIBUTING.md`. AI sessions: `CLAUDE.md`.
