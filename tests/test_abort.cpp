// A fault on process 1 only (kernel error, or no memory): the job must end.  ctest needs the message of the solver.
#include <malloc.h>
#include <sys/resource.h>
#include <unistd.h>

#include <cstdio>
#include <string>

#include "kernel_point.hpp"
#include "solver.hpp"

using namespace ph2;

namespace {
// Error at the first entry, or (residual) after the LU, or an error that is not a std::exception.
struct Bad : PointKernel {
  bool on = false, plain = false;
  explicit Bad(int n) : PointKernel(ellipsoid(n, {1, 0.6, 0.35}), 5) {}
  void block(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out) const override {
    if (on && plain) throw 5;
    if (on) throw std::runtime_error("bad entry");
    PointKernel::block(rows, cols, out);
  }
};
// Process 1 gets no new memory.
void stop_memory(int rank) {
  if (rank != 1) return;
  mallopt(M_MMAP_THRESHOLD, 4096);
  malloc_trim(0);
  rlimit r;
  getrlimit(RLIMIT_AS, &r);
  r.rlim_cur = 0;
  setrlimit(RLIMIT_AS, &r);
}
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
  try {
    Solver s(a, Options{});
    s.build();
    const auto [lo, hi] = s.context().local_range();
    const Local many{Mat(hi - lo, what == "apply" || what == "solve" ? 20000 : 0)};
    if (what == "factor" || what == "apply") stop_memory(rank);
    if (what == "apply") s.apply(many);
    s.factor();
    if (what == "solve") {
      stop_memory(rank);
      s.solve(many);
    }
    const Local b{Mat(hi - lo, 1)}, x = s.solve(b);
    a.on = rank == 1;
    s.sampled_residual(x, b, 100);
  } catch (const std::exception& e) {
    std::printf("caught: %s\n", e.what());  // not on 3 processes
  }
  MPI_Barrier(MPI_COMM_WORLD);
  MPI_Finalize();
}
