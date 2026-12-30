// Contract of the solver: accuracy against dense LU, and equal bits for any process and thread count.
#include <omp.h>

#include <algorithm>
#include <fstream>
#include <tuple>

#include "solver_ref.hpp"

extern "C" int openblas_get_num_threads() __attribute__((weak));
using namespace ref;

TEST(error_follows_the_tolerance) {
  const PointKernel a(ellipsoid(1500, {1, 0.6, 0.35}), 5);
  const Mat b = rhs(a.size(), 2), ref = dense_solve(dense(a), b);
  for (double eps : {1e-3, 1e-5, 1e-7}) {
    Options o;
    o.eps = eps, o.nleaf = 32;
    Solver s(a, o);
    s.build();
    s.factor();
    // 0.4 eps; a fill threshold of 10 eps gives 1.3 to 2.4 eps
    CHECK_LE(rel_diff(s.gather(s.solve(s.scatter(b))), ref), eps);
  }
}

// ctest sets OPENBLAS_NUM_THREADS=1; a user does not.  With more BLAS threads the LU needs 2.8 times the time.
TEST(solver_uses_1_blas_thread) {
  if (!openblas_get_num_threads) return;
  set_blas_threads(3);
  const PointKernel a(ellipsoid(20, {1, 0.6, 0.35}), 5);
  const Solver s(a, Options{});
  CHECK(openblas_get_num_threads() == 1);
}

#if defined(__linux__) && defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
// Memory of the process that the matrices do not explain (bytes).
double unexplained_memory() {
  std::ifstream f("/proc/self/status");
  for (std::string w; f >> w;)
    if (double kib; w == "VmRSS:" && f >> kib) return kib * 1024 - double(mem::current());
  throw std::runtime_error("no VmRSS");
}
TEST(factor_gives_the_free_memory_back) {
  Options o;
  o.eps = 1e-4;
  const PointKernel a(ellipsoid(8000, {1, 0.6, 0.35}), 5);
  Solver s(a, o);
  mem::release();  // else the free pages of the other cases hide the value
  const double before = unexplained_memory();
  s.build();
  s.factor();
  CHECK(s.h2().near.empty() && s.h2().coup.empty());
  // 1 process: 10 to 14 MB; 21 to 24 MB with aligned_alloc in Mat: only this process count finds it.
  const double part = check::procs() == 1 ? 0.16 : 0.3, used = unexplained_memory() - before;
  CHECK(used > 0);
  CHECK_LE(used, 4e6 + part * double(s.context().st.b_factor));
}
#endif
// P processes with t threads against 1 process with 1 thread: many levels, and boxes that split into tasks.
TEST(same_bits_as_one_process) {
  struct Run {
    Mat x, y;  // solution, H2 product
    std::int64_t factors;  // bytes on this process
  };
  const int threads = omp_get_max_threads();
  for (const auto& [n, nleaf, split] : {std::tuple(1500, 32, false), {1200, 100, true}}) {
    const PointKernel a(ellipsoid(n, {1, 0.6, 0.35}), 5);
    Options o;
    o.nleaf = nleaf;
    const Mat b = rhs(n, 1);
    const auto run = [&](MPI_Comm c) {
      Solver s(a, o, c);
      s.build();
      const Mat bl = s.scatter(b);
      Run r{{}, s.gather(s.apply(bl)), 0};
      s.factor();
      r.x = s.gather(s.solve(bl));
      r.factors = s.context().st.b_factor;
      const auto& active = s.rss().active();
      CHECK((*std::max_element(active.begin(), active.end()) > 64) == split);
      return r;
    };
    Run all = run(MPI_COMM_WORLD);
    omp_set_num_threads(1);
    const Run one = run(MPI_COMM_SELF);
    omp_set_num_threads(threads);
    CHECK(rel_diff(all.x, one.x) == 0 && rel_diff(all.y, one.y) == 0);
    MPI_Allreduce(MPI_IN_PLACE, &all.factors, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
    CHECK(all.factors == one.factors);  // each factor is on 1 process
  }
}
