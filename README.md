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
Ubuntu 24.04: `apt install g++ gfortran cmake ninja-build libopenmpi-dev openmpi-bin libopenblas-openmp-dev python3-yaml`.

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
`ph2_run help` prints all cases, options and output keys. The RWG cases are `rwg` (sphere, N = 30 n^2), `rwg_cube` (cube,
N = 18 n^2) and `rwg_plate` (EFIE, n x n cells). Output: 1 JSON line for each run; the main keys:

| key | value |
|---|---|
| `t_build`, `t_factor`, `t_solve` | times (s) |
| `residual` | relative residual on 200 rows, largest value of the columns. CFIE, MFIE, second kind, elements of equal size: at most about `eps`; EFIE on a fine mesh: larger. Above 100 `eps`: do not use the solution |
| `condition` | estimate of s \|(D A D)^-1\| (handbook, "Use"); limit of the error of x for RWG functions of equal size and for the second kind: `eps` x `condition`; first kind, own matrix: larger (handbook, "All limits"); at 1 or more no digit is safe |
| `MB_factor`, `MB_rss_max` | factors of all processes; memory of the largest process |
| `saved_build`, `saved_factor` | memory saved against the dense matrix: 100 (1 - peak memory of all processes / 16 N^2 bytes) %, until the end of the build and of the LU. The peak includes the libraries, MPI (about 19 MB for each process) and the data of the kernel: negative for small N (RWG, N = 2430: 0 and -46 %) |

`python3 scripts/show.py N,P,t_build,t_factor,residual < runs.jsonl` prints a table of these lines.

`make bench` runs the pairs P x t of `RUNS`, `REPEAT` times, and the replay model. The model (`ph2_replay help`) needs
1 process and gives the times for more processes and threads than the machine has.

## Processes and threads

Processes x threads <= cores. Both work; try the pairs with `make bench`. Open MPI binds each process to 1 core if
P <= 2, so give `--bind-to none`: `OMP_NUM_THREADS=4 mpirun --bind-to none -n 1 build/release/ph2_run n 32000 k 10`.

<!-- MEASURE (libraries): OMP_NUM_THREADS=4 mpirun --bind-to none -n 1 build/release/ph2_run case ellipsoid n 32000 k 10 nleaf 50 lu_factor 1 screen 200; the same with nleaf 30; case rwg n 20 k 10 nleaf 50 lu_factor 1 screen 200 (4 runs each, in turn; keys t_factor, MB_rss_max) -->
| case | setting |
|---|---|
| large node, several nodes | 1 process for each CPU socket, threads on its cores: each process keeps 70 bytes x N of geometry and tree |
| 2 or more threads | the OpenMP build of OpenBLAS (package above). The pthread build, `libopenblas-dev`, gives equal bits, but it has 1 lock for all BLAS calls: the LU 1x4 needs 2 to 20 % more time, the most for small leaves. If both are installed the system takes the pthread build; to change this: `update-alternatives --config libopenblas.so.0-x86_64-linux-gnu` |
| 2 or more threads, free memory | `LD_PRELOAD=libjemalloc.so.2` (package `libjemalloc2`): the heap of glibc has locks too. LU 1x4: 8 to 34 % less time, but 9 to 41 % more memory of the process |
| cores shared with other programs | `GOMP_SPINCOUNT=1000` (GCC): without it the LU can be 10 times slower; no cost on a quiet node |
| more processes x threads than cores (tests only) | `--oversubscribe` and `OMP_WAIT_POLICY=passive` |

Percentages: measured with `nleaf` 30 and 50 and the LU tolerance `eps`.

Several nodes: `RUNS="1x16 2x16 4x16" N=128000 K=10 scripts/nodes.sh hosts` runs the pairs P x t with 1 process in each
NUMA domain and prints a table. `hosts` has 1 node name in each line; ssh needs no password. With Slurm: no hosts file.
The script stops if the program, a library or the CPU type differs between nodes, if messages go over TCP
(`NET=10.0.0.0/24` permits it), if `x_hash` differs or if `residual` is above 10 `eps`. All variables: top of the script.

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
  ph2::Solver s(a, o);                             // must end before MPI_Finalize
  s.build();
  s.factor();
  const ph2::Local x = s.solve(s.scatter(b));      // rows of this process, tree order
  const ph2::Mat full = s.gather(x);               // all rows on each process: small problems
}
```

Single precision for the blocks and the factors; kernel, vectors and all other calls are the same, in double:

```cpp
  ph2::Solver<float> s(a, o);                      // eps 3e-5 or more
```

A class member or a function parameter needs the type `ph2::Solver<>` (double) or `ph2::Solver<float>`. `ph2_run`:
`precision single`. Handbook: "Single and double precision".

| item | `Solver<float>` |
|---|---|
| memory | half for the factors (table in "Results"); up to that of double for points that almost coincide |
| error | limit as in double: about `eps` times the condition. Equal to double in "Results"; can be more than 100 times larger for weak pivots: points that almost coincide, small diagonal blocks next to large blocks |
| EFIE with more than about 57 (`eps` 1e-4) or 31 (3e-5) edges for each wavelength | the root grows with N: less gain; with 100 edges the LU is slower than in double |

Large problems: fill `ph2::Local` from `s.dofs()`, the DoF number of each local row, without the full vector. A `Local`
is only for the solver that gave it.

RWG functions on your mesh: `#include "kernel_rwg.hpp"`, `ph2::RwgKernel a(mesh, k, alpha)`; alpha is 1 for the EFIE,
0 for the MFIE, between for the CFIE. Complete program: `examples/scatter.cpp`.

| item | rule |
|---|---|
| convention | time factor exp(-i omega t), SI units, wave number `k` in rad/m; loss: imaginary part above 0; below 0 is an exception |
| mesh of `RwgKernel` | vertices in m, numbers from 0, each point once; edges at most 1 wavelength, with at most 2 triangles; alpha < 1: closed, normals outwards. A fault, also 2 vertices nearer than 1e-6 of the shortest edge, is an exception with the numbers of the triangle or the vertices. Alpha 1: no message for a gap in a closed body; check N = 1.5 x triangles |
| radar cross section | 4 pi abs(F)^2 in m^2, F = `a.far_field(x, pol, dir)`, incident wave of 1 V/m |
| current | `x[n]`: A/m across the edge `a.edge(n)`, from triangle plus to triangle minus |
| edges | at most 0.1 wavelengths; the error of the mesh comes on top of `eps`. EFIE with more than about 20 edges for each wavelength, or small elements near large ones (`residual` and `condition` do not show it): the error of x is above `eps`. Use the CFIE on closed bodies, or a smaller `eps` (handbook, "Accuracy") |
| thin body, 2 close sheets | parallel to an axis: `gap` 0.3 cuts between the sides; a leaf can then be larger than `nleaf`. Not parallel: turn the coordinates, else the number of rounds of the LU grows with N |
| RWG cells of very different widths, body not thin | `gap` 0 (always at the median) is more accurate |
| leaf size | `nleaf` 64 fits RWG functions and small `eps`. Smooth point kernel at `eps` 1e-4: 32 needs up to 29 % less memory |
| your `block` | threads call it at the same time: it writes to `out` only; an entry has the same bits in each call; entries finite, relative noise below `eps` / 20, else the build is slow |
| all processes | equal options, points and entries; the points can differ by rounding; no check of the entries |
| wrong input on 1 of several processes; options or points that differ | exception on all |
| later error on 1 of several processes | 1 line on `stderr`, then the MPI job ends; on 1 process: exception |
| vector with a value that is not finite; a `count` of `sampled_residual` that differs between the processes | `std::invalid_argument` on all processes |
| singular matrix | exception on all if a pivot of the root is 0; else `eps` x `s.condition_estimate()` is 1 or more (3 solves) |

## Results

<!-- MEASURE again: make bench N=128000 K=10 RUNS="1x4 4x1" EPS="1e-4 nleaf 50"; N=512000 K=10 RUNS="4x1" EPS="1e-4 nleaf 50"; CASE=rwg N=20 K=10 RUNS="1x4" EPS="1e-4 nleaf 50"; CASE=rwg N=40 K=10 RUNS="1x4" EPS="1e-4 nleaf 50" -->
4 cores of a virtual machine at 2.1 GHz, `eps` 1e-4, `nleaf` 50, commit 7cc4bd4 with the LU tolerance `eps`, but the
solve of this version. The default `eps` / 10 needs 19 % more memory for the factors and 30 to 35 % more LU time (point
kernel, N = 32 000). P processes, t threads. The largest process has the given memory.

| kernel | N | k (1/m) | P x t | build (s) | LU (s) | solve (s) | residual | memory (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| point kernel | 128 000 | 10 | 1 x 4 | 7.9 | 4.5 | 0.09 | 8e-5 | 1719 |
| point kernel | 128 000 | 10 | 4 x 1 | 6.5 | 2.7 | 0.10 | 8e-5 | 461 |
| point kernel | 512 000 | 10 | 4 x 1 | 26.8 | 9.9 | 0.44 | 6e-5 | 1601 |
| RWG, CFIE sphere | 12 000 | 10 | 1 x 4 | 9.1 | 2.0 | 0.02 | 6e-5 | 757 |
| RWG, CFIE sphere | 48 000 | 10 | 1 x 4 | 36.6 | 8.7 | 0.09 | 1e-4 | 2429 |

<!-- MEASURE again: OMP_NUM_THREADS=1 mpirun -n P build/release/ph2_run case ellipsoid n N k 10; case rwg n 14 k 5; n 20 k 10; n 40 k 10 (keys saved_build, saved_factor) -->
Memory saved against the dense matrix (16 N^2 bytes): peak memory of all processes until the end of the build and of the
LU, default options, `eps` 1e-4, 1 thread.

| kernel | N | k (1/m) | P | dense matrix (MB) | saved, build (%) | saved, LU (%) |
|---|---:|---:|---:|---:|---:|---:|
| point kernel | 8 000 | 10 | 1 | 1 024 | 85.0 | 80.0 |
| point kernel | 32 000 | 10 | 1 | 16 384 | 97.0 | 96.1 |
| point kernel | 32 000 | 10 | 4 | 16 384 | 96.6 | 95.6 |
| point kernel | 128 000 | 10 | 1 | 262 144 | 99.3 | 99.2 |
| RWG, CFIE sphere | 5 880 | 5 | 1 | 553 | 66.8 | 42.2 |
| RWG, CFIE sphere | 5 880 | 5 | 4 | 553 | 50.5 | 28.7 |
| RWG, CFIE sphere | 12 000 | 10 | 1 | 2 304 | 78.3 | 66.3 |
| RWG, CFIE sphere | 12 000 | 10 | 4 | 2 304 | 73.6 | 62.6 |
| RWG, CFIE sphere | 48 000 | 10 | 1 | 36 864 | 96.2 | 93.1 |

<!-- MEASURE again: OMP_NUM_THREADS=1 build/release/ph2_run case ellipsoid n 16000 k 5 precision double (single); case rwg n 14 (n 20) k 3 alpha 0.5; case rwg n 20 k 3 alpha 1 -->
Single against double precision: `eps` 1e-4, 1 thread, 5 runs or more, least to largest value. Error of x in units of
`eps`.

| kernel | N | k (1/m) | precision | build (s) | LU (s) | solve (s) | factors (MB) | process (MB) | error |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| point kernel | 16 000 | 5 | double | 2.0 to 2.1 | 1.64 to 1.70 | 0.036 to 0.039 | 263 | 322 to 323 | 0.43 |
| point kernel | 16 000 | 5 | single | 1.8 to 2.2 | 1.46 to 1.60 | 0.020 to 0.023 | 131 | 175 | 0.44 |
| RWG, CFIE sphere | 5 880 | 3 | double | 7.6 to 8.4 | 1.75 to 1.97 | 0.023 to 0.024 | 174 | 293 to 295 | 0.13 |
| RWG, CFIE sphere | 5 880 | 3 | single | 7.4 to 7.6 | 1.31 to 1.33 | 0.012 to 0.013 | 87 | 161 to 162 | 0.14 |
| RWG, CFIE sphere | 12 000 | 3 | double | 15.8 to 16.1 | 4.32 to 4.40 | 0.048 to 0.052 | 380 | 575 to 578 | 0.20 |
| RWG, CFIE sphere | 12 000 | 3 | single | 15.4 to 16.4 | 3.22 to 3.36 | 0.028 to 0.031 | 190 | 305 to 306 | 0.21 |
| RWG, EFIE sphere | 12 000 | 3 | double | 11.5 to 11.7 | 4.97 to 5.08 | 0.051 to 0.055 | 407 | 606 to 608 | 4.2 |
| RWG, EFIE sphere | 12 000 | 3 | single | 11.0 to 11.5 | 3.71 to 3.94 | 0.030 to 0.034 | 203 | 320 to 321 | 4.1 |

Plan 53 to 65 kB of memory for each RWG unknown (CFIE sphere, `eps` 1e-4, 1 process). The far field of the RWG sphere
with N = 12 000 agrees with the Mie series to 0.6 %. No run on more than 1 node or 4 cores exists: handbook, "All limits".

Handbook: `make docs` builds `docs/peakh2.pdf`. Contributors: `CONTRIBUTING.md`. AI sessions: `CLAUDE.md`.
