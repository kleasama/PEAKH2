// A fault on process 1 only (kernel error, or no memory): the job must end.  ctest needs the message of the solver.
// In the constructor: an exception on all processes.
#include <malloc.h>
#include <sys/resource.h>
#include <unistd.h>

#include <cstdio>
#include <string>

#include "kernel_point.hpp"
#include "solver.hpp"

using namespace ph2;

namespace {
// The soft limit of the memory of this process, or (0) no new memory.
void limit_memory(rlim_t bytes) {
  mallopt(M_MMAP_THRESHOLD, 4096);
  malloc_trim(0);
  rlimit r;
  getrlimit(RLIMIT_AS, &r);
  r.rlim_cur = bytes;
  setrlimit(RLIMIT_AS, &r);
}
// Error at the first entry, or (residual) after the LU, or an error that is not a std::exception, or (full) no memory
// after points().
struct Bad : PointKernel {
  bool on = false, plain = false, full = false;
  explicit Bad(int n) : PointKernel(ellipsoid(n, {1, 0.6, 0.35}), 5) {}
  std::vector<double> points() const override {
    auto x = PointKernel::points();
    if (full) limit_memory(0);
    return x;
  }
  void block(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out) const override {
    if (on && plain) throw 5;
    if (on) throw std::runtime_error("bad entry");
    PointKernel::block(rows, cols, out);
  }
};
}  // namespace

int main(int argc, char** argv) {
  alarm(20);  // ends the processes that stay after the time limit of ctest
  int level, rank;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &level);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const std::string what = argc > 1 ? argv[1] : "build";
  Bad a(what == "factor" ? 2000 : 500);
  a.plain = what == "plain";
  a.on = rank == 1 && (what == "build" || a.plain);
  a.full = rank == 1 && what == "constructor";
  const auto stop_memory = [&] {
    if (rank == 1) limit_memory(0);
  };
  try {
    Solver s(a, Options{});
    s.build();
    const auto [lo, hi] = s.context().local_range();
    const Local many{Mat(hi - lo, what == "apply" || what == "solve" ? 20000 : 0)};
    if (what == "factor" || what == "apply") stop_memory();
    if (what == "apply") s.apply(many);
    s.factor();
    if (what == "solve") {
      stop_memory();
      s.solve(many);
    }
    const Local b{Mat(hi - lo, 1)}, x = s.solve(b);
    a.on = rank == 1;
    s.sampled_residual(x, b, 100);
  } catch (const std::exception& e) {  // on 3 processes: only from the constructor
    limit_memory(RLIM_INFINITY);
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) std::printf("all processes: %s\n", e.what());
  }
  MPI_Barrier(MPI_COMM_WORLD);
  MPI_Finalize();
}
