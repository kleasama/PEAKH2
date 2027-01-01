// Parallel loops over block tasks, and the number of BLAS threads.
#pragma once
#include <cstdint>
#include <functional>
#include <vector>

namespace ph2 {

// Parallel loop over tasks with dynamic schedule; the first exception is thrown after the loop.
// Inside another pfor the tasks go to the threads that have no work: threads in 1 box.  Call BLAS in a loop, if need
// be of 1 task: outside of it the OpenMP build of OpenBLAS uses all threads, and the bits depend on their number.
void pfor(std::int64_t n, const std::function<void(std::int64_t)>& f);
// The same with 1 task f(v[i]) for each element of a vector.
template <class V, class F>
void pfor_each(V&& v, const F& f) {
  pfor(std::int64_t(v.size()), [&](std::int64_t i) { f(v[std::size_t(i)]); });
}
// Tasks that need results of earlier ones: pgraph for large tasks with loops inside (LU), pfor_in_order for tasks of
// microseconds (solve).  After an exception no other task starts.
// f(i) starts after the end of f(j) for each j < i in before[i].  The threads without a task take parts of the loops.
void pgraph(const std::vector<std::vector<int>>& before, const std::function<void(int)>& f);
// f(i, wait) starts in ascending order of i.  In it, wait(j) returns after the end of f(j), j < i; for j < 0 at once.
// A thread that waits does no other work.
using Wait = std::function<void(int)>;
void pfor_in_order(int n, const std::function<void(int, const Wait&)>& f);
// Independent statements on a box: in parallel if it has more than 64 rows, else in order.
void pdo(int rows, const std::vector<std::function<void()>>& f);

// OpenBLAS only.  The solver uses 1: the tasks of pfor hold all threads.
void set_blas_threads(int n);

}  // namespace ph2
