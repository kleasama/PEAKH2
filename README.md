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

`build/release/ph2_run help` prints all options with their defaults and the meaning of each output key.

| option | default | meaning |
|---|---|---|
| `case` | ellipsoid | point kernels: `ellipsoid`, `sphere`, `plates` (second kind), `first` (first kind); RWG: `rwg` (sphere), `rwg_plate` (EFIE) |
| `n` | 8000 | points; `rwg`: edge divisions (30 n^2 unknowns); `rwg_plate`: n x n cells |
| `k` | 1 | wave number (1/m); the bodies have a length of 2 m, the plates a side of 1 m |
| `alpha` | 0.5 | `rwg`: 1 EFIE, 0 MFIE, between: CFIE |
| `nrhs` | 1 | right-hand sides |
| `dense` | 0 | 1: also the error against dense LU |

The other options set `ph2::Options` (handbook, section "Options"): `eps`, `eta`, ...; `id` sets `id_factor`, `root` sets
`root_tile`. Output: 1 JSON line for each run.

| key | meaning |
|---|---|
| `t_build`, `t_factor`, `t_solve` | wall time (s) |
| `residual` | relative residual on 200 rows; about `eps` |
| `MB_factor` | factors, sum over the processes |
| `MB_rss_max` | memory of the largest process |

`python3 scripts/show.py N,P,t_build,t_factor,residual < runs.jsonl` prints a table from these lines: 1 row for the
repetitions of a run, with the least and the largest value.
`make bench` runs the pairs P x t of `RUNS`, `REPEAT` times, and the replay model (`ph2_replay`).

`ph2_replay` takes `case`, `n`, `k` and the solver options, runs with 1 process and 1 thread and prints model times and
speedups for the pairs P x t (P = 1, 2, 4, ..., `pmax`; t = 1, 2, 4, ..., `threads`):

```sh
build/release/ph2_replay n 32000 k 10 pmax 64 threads 16 > model.jsonl     # 15 s
python3 scripts/show.py model,P,t,t_build,t_factor,t_solve,speedup_build,speedup_factor,speedup_solve < model.jsonl
```

## Processes and threads

Processes x threads <= cores. Open MPI binds each process to 1 core if P <= 2, so give `--bind-to none`:

```sh
OMP_NUM_THREADS=4 mpirun --bind-to none -n 1 build/release/ph2_run case ellipsoid n 32000 k 10
```

| case | setting |
|---|---|
| several nodes | 1 process for each CPU socket or node, threads on its cores: each process keeps 80 bytes x N of geometry and tree |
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

RWG functions on your own mesh: `examples/scatter.cpp` reads an OFF file and prints the radar cross section
(`build/release/ph2_scatter examples/sphere.off 1`). Your own matrix (`entry` is your function):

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
| mesh | vertices in m, each vertex once: neighbour triangles share it; normals outward; closed for MFIE and CFIE; edges at most 0.1 wavelengths |
| kernel | threads call `block` at the same time: it writes to `out` only, no work arrays in the class; an entry has the same bits in each call; entries finite; relative noise below `eps` / 20, else the build is slow |
| wrong input on 1 of several processes; options or points that differ between the processes | exception on all; the points can differ by rounding; the entries must be equal, without a check |
| later error on 1 of several processes | 1 line on `stderr`, then the MPI job ends; on 1 process: exception |
| singular matrix | exception on all if a pivot of the root is 0; else `s.context().st.root_pivot` below 1e-9 after `factor()` |

## Results

4 cores of a virtual Xeon, 2.6 GHz; best of 2 runs or more (handbook, section "Scaling"). Ellipsoid, `k` 10, `eps` 1e-4;
P processes, t threads:

| N | P | t | build (s) | LU (s) | solve (s) | residual | largest memory of 1 process (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 000 | 1 | 1 | 5.4 | 2.9 | 0.09 | 8e-5 | 475 |
| 32 000 | 1 | 4 | 1.6 | 1.2 | 0.04 | 8e-5 | 483 |
| 128 000 | 1 | 4 | 6.7 | 5.0 | 0.20 | 9e-5 | 1686 |
| 128 000 | 4 | 1 | 8.0 | 4.4 | 0.17 | 9e-5 | 436 |
| 512 000 | 1 | 4 | 27.9 | 21.1 | 1.04 | 6e-5 | 5872 |
| 512 000 | 4 | 1 | 28.2 | 15.7 | 0.90 | 6e-5 | 1524 |

Sphere against the Mie series (`ph2_run case rwg n 20 k 10`: CFIE, N = 12 000): far-field error 0.6 % (key `mie`).

No run on more than 1 node exists. The replay model shows the limit of the LU with many processes: handbook, section "Scaling".

Handbook: `docs/peakh2.pdf`. Contributors: `CONTRIBUTING.md`. AI sessions: `CLAUDE.md`.
