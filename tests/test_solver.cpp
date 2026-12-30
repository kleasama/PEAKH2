// Contract of the solver: accuracy against dense LU, and equal bits for any process and thread count.
#include <fstream>

#include "check.hpp"
#include "solver.hpp"

using namespace ph2;

namespace {
Mat rhs(int n, int nr) {
  Mat b(n, nr);
  for (int j = 0; j < nr; j++)
    for (int i = 0; i < n; i++) b(i, j) = std::polar(1.0 + 0.1 * j, 0.7 * i * (j + 1));
  return b;
}
Mat dense_solve(const Kernel& a, const Mat& b) {
  std::vector<int> all(a.size()), ip;
  for (int i = 0; i < a.size(); i++) all[i] = i;
  Mat f(a.size(), a.size()), x = b;
  a.block(all, all, f);
  lu(f, ip);
  lu_solve(f, ip, x);
  return x;
}
double diff(const Mat& a, const Mat& b) {
  Mat d = a;
  for (std::int64_t i = 0; i < d.size(); i++) d.data()[i] -= b.data()[i];
  return d.norm() / b.norm();
}
double error(const Kernel& a, const Options& o, MPI_Comm c = MPI_COMM_WORLD) {
  Solver s(a, o, c);
  s.build();
  s.factor();
  const Mat b = rhs(a.size(), 2);
  return diff(s.gather(s.solve(s.scatter(b))), dense_solve(a, b));
}
}  // namespace

TEST(error_follows_the_tolerance) {
  const PointKernel a(ellipsoid(1500, {1, 0.6, 0.35}), 5);
  for (double eps : {1e-3, 1e-5, 1e-7}) {
    Options o;
    o.eps = eps, o.nleaf = 32;
    CHECK_LE(error(a, o), eps);  // 0.4 eps; a fill threshold of 10 eps gives 1.3 to 2.4 eps
  }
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
TEST(same_bits_as_one_process) {
  const PointKernel a(ellipsoid(1500, {1, 0.6, 0.35}), 5);
  Options o;
  o.nleaf = 32;
  const Mat b = rhs(a.size(), 1);
  Mat x[2];
  int i = 0;
  for (MPI_Comm c : {MPI_COMM_WORLD, MPI_COMM_SELF}) {
    Solver s(a, o, c);
    s.build();
    s.factor();
    x[i++] = s.gather(s.solve(s.scatter(b)));
  }
  CHECK(diff(x[0], x[1]) == 0);
}
