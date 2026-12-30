// A fault on process 1 only (kernel error, or no memory): the job must end.  ctest needs the message of the solver (solver.cmake).
#include <sys/resource.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>

#include "solver.hpp"

using namespace ph2;

namespace {
// Error at the first entry, or (residual) after the LU, or an error that is not a std::exception.
struct Bad : PointKernel {
  bool on = false, plain = false;
  Bad() : PointKernel(ellipsoid(500, {1, 0.6, 0.35}), 5) {}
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
  const char* what = argc > 1 ? argv[1] : "build";
  const bool late = !std::strcmp(what, "residual");
  Bad a;
  a.plain = !std::strcmp(what, "plain");
  a.on = rank == 1 && !late && std::strcmp(what, "memory");
  try {
    Solver s(a, Options{});
    s.build();
    s.factor();
    const auto [lo, hi] = s.context().local_range();
    if (!std::strcmp(what, "memory")) {  // process 1 gets no new memory
      const Mat many(hi - lo, 20000);
      rlimit r;
      getrlimit(RLIMIT_AS, &r);
      r.rlim_cur = 0;
      if (rank == 1) setrlimit(RLIMIT_AS, &r);
      s.solve(many);
    }
    const Mat b(hi - lo, 1);
    const Mat x = s.solve(b);
    a.on = rank == 1;
    s.sampled_residual(x, b, 100);
  } catch (const std::exception& e) {
    std::printf("caught: %s\n", e.what());  // not on 3 processes
  }
  MPI_Barrier(MPI_COMM_WORLD);
  MPI_Finalize();
}
