# PEAKH2

Parallel direct solver for electromagnetic surface integral equations. The matrix is complex and not symmetric.

| step | method |
|---|---|
| entries | RWG (Rao-Wilton-Glisson) functions on perfect conductors: electric (EFIE), magnetic (MFIE) or combined (CFIE) field integral equation, integrals from [PEAKMOM](https://github.com/kleasama/peakmom); or your own matrix |
| compress | H2-matrix: nested interpolative decomposition (ID), then Gram recompression |
| factor, solve | RS-S LU (recursive skeletonisation with strong admissibility), colour by colour; many right-hand sides |
| parallel | MPI + OpenMP; equal bits for any process and thread count on 1 CPU type |

## Build

```sh
make deps          # PEAKMOM -> deps/peakmom; from a local clone: PEAKMOM=<path>
make build test    # programs in build/release
```

Tools: GCC >= 13 (C++, Fortran), CMake >= 3.22, Ninja, Open MPI, OpenBLAS, Python 3 with PyYAML.
Ubuntu 24.04: `apt install g++ gfortran cmake ninja-build libopenmpi-dev openmpi-bin libopenblas-dev python3-yaml`.

| CMake option | default | use |
|---|---|---|
| `PEAKH2_MARCH` | `native` | CPU type. If a compute node has an older CPU than the build machine: the type of the oldest node, for example `x86-64-v3` |
| `PEAKH2_PEAKMOM` | `ON` | `OFF`: no RWG kernel; needs no Fortran and no `make deps` |

Set them before `make build`: `cmake --preset release -DPEAKH2_MARCH=x86-64-v3`.

## Run

```sh
export OMP_NUM_THREADS=1
# as root in a container: export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
mpirun -n 4 build/release/ph2_run case ellipsoid n 8000 k 5 eps 1e-4     # point kernel, 2 s
mpirun -n 4 build/release/ph2_run case rwg n 5 k 3 alpha 0.5 dense 1     # CFIE sphere, N = 750, error against dense LU
mpirun -n 4 build/release/ph2_scatter examples/sphere.off 1              # OFF file, k = 1: radar cross section
```

The point kernel is a synthetic Nystrom matrix on an ellipsoid with cheap entries, for tests and scaling.
`ph2_run help` prints all cases, options and output keys. Output: 1 JSON line for each run; the main keys are `t_build`,
`t_factor`, `t_solve` (s), `residual` (200 rows; about `eps`, larger for the EFIE on a fine mesh), `MB_factor`
(all processes) and `MB_rss_max` (largest process).
`python3 scripts/show.py N,P,t_build,t_factor,residual < runs.jsonl` prints a table of these lines.

`make bench` runs the pairs P x t of `RUNS`, `REPEAT` times, and the replay model. The model (`ph2_replay help`) needs
1 process and gives the times for more processes and threads than the machine has.

## Processes and threads

Processes x threads <= cores. Both work; try the pairs with `make bench`. Open MPI binds each process to 1 core if
P <= 2, so give `--bind-to none`: `OMP_NUM_THREADS=4 mpirun --bind-to none -n 1 build/release/ph2_run n 32000 k 10`.

| case | setting |
|---|---|
| large node, several nodes | 1 process for each CPU socket, threads on its cores: each process keeps 80 bytes x N of geometry and tree |
| cores shared with other programs | `GOMP_SPINCOUNT=1000` (GCC): without it the LU can be 10 times slower; no cost on a quiet node |
| more processes x threads than cores (tests only) | `--oversubscribe` and `OMP_WAIT_POLICY=passive` |

## C++ use

CMake: `add_subdirectory(peakh2)`, `target_link_libraries(app peakh2)`.

```cpp
#include "solver.hpp"

struct MyKernel : ph2::Kernel {  // your own matrix; entry is your function
  std::vector<double> p;         // 3 x N: 1 point for each unknown
  int size() const override { return int(p.size() / 3); }
  std::vector<double> points() const override { return p; }
  void block(const std::vector<int>& rows, const std::vector<int>& cols, ph2::Mat& out) const override {
    for (std::size_t j = 0; j < cols.size(); j++)
      for (std::size_t i = 0; i < rows.size(); i++) out(int(i), int(j)) = entry(rows[i], cols[j]);
  }
};

void run(const ph2::Kernel& a, const ph2::Mat& b) {  // after MPI_Init_thread with MPI_THREAD_FUNNELED
  ph2::Options o;
  o.eps = 1e-4;
  ph2::Solver s(a, o);                         // must end before MPI_Finalize
  s.build();
  s.factor();
  const ph2::Mat x = s.solve(s.scatter(b));    // rows of this process
  const ph2::Mat full = s.gather(x);           // all rows on each process: small problems
}
```

RWG functions on your mesh: `ph2::RwgKernel a(mesh, k, alpha)`; alpha is 1 for the EFIE, 0 for the MFIE, between for
the CFIE. Complete program: `examples/scatter.cpp`.

| item | rule |
|---|---|
| convention | time factor exp(-i omega t), SI units, wave number `k` in rad/m |
| mesh of `RwgKernel` | vertices in m; neighbour triangles share vertex numbers, a seam of double vertices is an open edge; MFIE and CFIE: closed surface, normals outward. The only check: no edge has more than 2 triangles. Another fault of the mesh gives a wrong result with a good residual |
| edges | at most 0.1 wavelengths. `eps` does not contain the error of the mesh. On a fine mesh the error of the solution is above `eps`: EFIE with more than 10 edges for each wavelength, CFIE with more than about 20, where it is smaller (handbook, "Accuracy"). Then use the CFIE on closed bodies, or a smaller `eps` |
| 2 close sheets, thin body, a fine and a coarse half | `gap` 0.2: else the number of rounds of the LU grows with N |
| leaf size | RWG: `nleaf` 90 can make the build 10 to 20 % faster |
| your `block` | threads call it at the same time: it writes to `out` only; an entry has the same bits in each call; entries finite, relative noise below `eps` / 20, else the build is slow |
| all processes | equal options, points and entries; the points can differ by rounding; no check of the entries |
| wrong input on 1 of several processes; options or points that differ | exception on all |
| later error on 1 of several processes | 1 line on `stderr`, then the MPI job ends; on 1 process: exception |
| singular matrix | exception on all if a pivot of the root is 0; else no message: `sampled_residual` is above 10 `eps` (runs with `eps` <= 1e-4) |

## Results

4 cores of a virtual machine, `eps` 1e-4: point kernel at 2.6 GHz, RWG on another machine at 2.1 GHz. P processes,
t threads. The largest process has the given memory.

| kernel | N | k (1/m) | P x t | build (s) | LU (s) | solve (s) | residual | memory (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| point kernel | 128 000 | 10 | 1 x 4 | 6.7 | 5.0 | 0.20 | 9e-5 | 1686 |
| point kernel | 128 000 | 10 | 4 x 1 | 8.0 | 4.4 | 0.17 | 9e-5 | 436 |
| point kernel | 512 000 | 10 | 4 x 1 | 28.2 | 15.7 | 0.90 | 6e-5 | 1524 |
| RWG, CFIE sphere | 12 000 | 10 | 1 x 4 | 11.2 | 2.2 | 0.04 | 7e-5 | 758 |
| RWG, CFIE sphere | 48 000 | 10 | 1 x 4 | 46.6 | 10.5 | 0.58 | 1e-4 | 2444 |

Plan 50 to 65 kB of memory for each RWG unknown (CFIE sphere, `eps` 1e-4, 1 process). The far field of the RWG sphere
with N = 12 000 agrees with the Mie series to 0.6 %. No run on more than 1 node or 4 cores exists: handbook, "All limits".

Handbook: `docs/peakh2.pdf`. Contributors: `CONTRIBUTING.md`. AI sessions: `CLAUDE.md`.
