# PEAKH2

Parallel direct solver for electromagnetic surface integral equations. The matrix is complex and not symmetric.

| step | method |
|---|---|
| compress | H2-matrix: nested interpolative decomposition, then Gram recompression |
| factor | RS-S LU (recursive strong skeletonisation), colour by colour |
| solve | forward and backward sweep, many right-hand sides |
| parallel | MPI + OpenMP, 1 owner per block; equal bits for any process and thread count on 1 CPU type |
| entries | RWG functions on perfect conductors (no dielectrics): EFIE, MFIE, CFIE; integrals from the library [PEAKMOM](https://github.com/kleasama/peakmom), far triangle pairs in SIMD blocks of 8; in the build each process computes a pair with a common vertex only 1 time. Or synthetic point kernels, or your own matrix |

## Build

```sh
make deps          # PEAKMOM -> deps/peakmom; from a local clone: PEAKMOM=<path>
make build test    # programs in build/release
```

Tools: GCC >= 13 (C++, Fortran), CMake >= 3.22, Ninja, Open MPI, OpenBLAS, Python 3 with PyYAML.
Ubuntu 24.04: `apt install g++ gfortran cmake ninja-build libopenmpi-dev openmpi-bin libopenblas-dev python3-yaml`.

| CMake option | default | use |
|---|---|---|
| `PEAKH2_MARCH` | `native` | CPU type of the program. If a compute node has an older CPU than the build machine: the type of the oldest node, for example `x86-64-v3` |
| `PEAKH2_PEAKMOM` | `ON` | `OFF`: no RWG kernel; needs no Fortran and no `make deps` |

Set them 1 time before `make build`: `cmake --preset release -DPEAKH2_MARCH=x86-64-v3`.

## Run

```sh
export OMP_NUM_THREADS=1
# as root in a container: export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
mpirun -n 4 build/release/ph2_run case ellipsoid n 8000 k 5 eps 1e-4     # 2 s
mpirun -n 4 build/release/ph2_run case rwg n 5 k 3 alpha 0.5 dense 1     # CFIE sphere, N = 750, error against dense LU: 3 s
```

Output: 1 JSON line for each run.

| key | meaning |
|---|---|
| `N`, `P`, `t` | unknowns, processes, threads |
| `t_build`, `t_factor`, `t_solve` | wall time (s) |
| `residual` | relative residual on 200 rows; about `eps` |
| `error` | error against dense LU; -1: not computed (`dense 0`) |
| `n_root`, `kmax` | size of the dense root, largest skeleton |
| `min_pivot`, `root_pivot`, `guarded` | smallest pivot ratio of the boxes, of the root; boxes with a weak pivot |
| `resampled` | failed ID tests: rows and columns of a box count apart, each repetition counts |
| `MB_factor` | factors, sum over the processes |
| `MB_peak_max` | largest matrix data of 1 process |
| `MB_rss_max`, `MB_rss_factor` | memory of the largest process: peak, after the LU |
| `MB_msg_*`, `msgs_factor` | data sent; messages of the LU |
| `symbolic` ... `recomp` | time of the build phases (s) |
| `gram` ... `rootlu` | time of the LU phases (s) |

`python3 scripts/show.py N,P,t_build,t_factor,residual < runs.jsonl` prints a table from these lines.
`make bench` runs P = 1, 2, 4 and the replay model (`ph2_replay`).

## Options of `ph2_run` (name value pairs)

| name | default | meaning |
|---|---|---|
| `case` | ellipsoid | `ellipsoid`, `sphere`, `plates`: second-kind point kernel; `first`: first kind; `rwg`: sphere; `rwg_plate` |
| `n` | 8000 | points; `rwg`: edge divisions (30 n^2 unknowns); `rwg_plate`: n x n cells |
| `k` | 1 | wave number (1/m); sphere, ellipsoid: largest semi-axis 1 m, length 2 m; plates: side 1 m |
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

## Processes and threads

Processes x threads <= cores. Open MPI binds each process to 1 core if P <= 2, so give `--bind-to none`:

```sh
OMP_NUM_THREADS=4 mpirun --bind-to none -n 1 build/release/ph2_run case ellipsoid n 32000 k 10
```

| case | setting |
|---|---|
| several nodes | 1 process for each CPU socket or node, threads on its cores: each process keeps 150 bytes x N of geometry and tree |
| more processes x threads than cores (tests only) | `--oversubscribe` and `OMP_WAIT_POLICY=passive`; without the second one, waiting threads block the working threads |

## C++ use

```cpp
#include "solver.hpp"

int main(int argc, char** argv) {
  int level;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &level);
  {
    const ph2::PointKernel a(ph2::ellipsoid(8000, {1, 0.6, 0.35}), 5);  // or ph2::RwgKernel, or your own ph2::Kernel
    ph2::Options o;
    o.eps = 1e-4;
    ph2::Solver s(a, o);
    s.build();
    s.factor();
    ph2::Mat b(a.size(), 1);
    for (int i = 0; i < b.rows(); i++) b(i, 0) = 1.0;
    const ph2::Mat x = s.solve(s.scatter(b));  // rows of this process
    const ph2::Mat full = s.gather(x);         // all rows on each process: small problems
  }  // the solver ends before MPI_Finalize
  MPI_Finalize();
}
```

RWG functions with a plane wave: handbook, section "Use". Your own matrix (`entry` is your function):

```cpp
struct MyKernel : ph2::Kernel {
  std::vector<double> p;  // 3 x N: 1 point for each unknown
  int size() const override { return int(p.size() / 3); }
  std::vector<double> points() const override { return p; }
  void block(const std::vector<int>& rows, const std::vector<int>& cols, ph2::Mat& out) const override {
    for (std::size_t j = 0; j < cols.size(); j++)
      for (std::size_t i = 0; i < rows.size(); i++) out(int(i), int(j)) = entry(rows[i], cols[j]);
  }
};
```

CMake: `add_subdirectory(peakh2)`, `target_link_libraries(app peakh2)`.

| item | rule |
|---|---|
| kernel | threads call `block` at the same time: it writes to `out` only, no work arrays in the class; an entry has the same bits in each call; entries finite; relative noise below `eps` / 20, else the build is slow |
| wrong input on 1 of several processes | exception on all |
| later error on 1 of several processes | 1 line on `stderr`, then the MPI job ends; on 1 process: exception |
| singular matrix | exception on all if a pivot of the root is 0; else `s.context().st.root_pivot` below 1e-9 after `factor()` |

## Results

4 cores of 1 virtual machine, ellipsoid, `k` 10, `eps` 1e-4; P processes, t threads:

| N | P | t | build (s) | LU (s) | solve (s) | residual | largest memory of 1 process (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 000 | 1 | 1 | 5.4 | 2.9 | 0.09 | 8e-5 | 475 |
| 32 000 | 1 | 4 | 1.6 | 1.2 | 0.04 | 8e-5 | 483 |
| 128 000 | 1 | 4 | 6.7 | 5.0 | 0.20 | 9e-5 | 1686 |
| 128 000 | 4 | 1 | 8.0 | 4.4 | 0.17 | 9e-5 | 436 |
| 512 000 | 1 | 4 | 27.9 | 21.1 | 1.04 | 6e-5 | 5872 |
| 512 000 | 4 | 1 | 28.2 | 15.7 | 0.90 | 6e-5 | 1524 |

Sphere against the Mie series (RWG, CFIE, N = 12 000, `k` 10): far-field error 0.6 %.

No run on more than 1 node exists. The replay model shows the limit of the LU with many processes: handbook, section "Scaling".

Handbook: `docs/peakh2.pdf`. Contributors: `CONTRIBUTING.md`. AI sessions: `CLAUDE.md`.
