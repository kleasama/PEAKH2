// The kernel throws on process 1 only: the job must end.  ctest needs the message of the solver (solver.cmake).
#include <unistd.h>

#include <cstdio>

#include "solver.hpp"

using namespace ph2;

namespace {
struct Bad : PointKernel {
  int rank;
  explicit Bad(int r) : PointKernel(ellipsoid(500, {1, 0.6, 0.35}), 5), rank(r) {}
  void block(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out) const override {
    if (rank == 1 && rows.size() > 1) throw std::runtime_error("bad entry");
    PointKernel::block(rows, cols, out);
  }
};
}  // namespace

int main(int argc, char** argv) {
  alarm(20);  // ends the processes of a job that hangs
  int level, rank;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &level);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const Bad a(rank);
  try {
    Solver s(a, Options{});
    s.build();
  } catch (const std::exception& e) {
    std::printf("caught: %s\n", e.what());  // not on 3 processes
  }
  MPI_Barrier(MPI_COMM_WORLD);
  MPI_Finalize();
}
