#include "threads.hpp"

#include <omp.h>

#include <algorithm>
#include <exception>

extern "C" void openblas_set_num_threads(int) __attribute__((weak));

namespace ph2 {

void pfor(std::int64_t n, const std::function<void(std::int64_t)>& f) {
  if (n <= 0) return;
  if (n == 1) return f(0);  // a loop inside f can use all threads
  std::exception_ptr err;
  const auto run = [&](std::int64_t i) {
    try {
      f(i);
    } catch (...) {
#pragma omp critical(ph2_pfor)
      if (!err) err = std::current_exception();
    }
  };
  if (omp_in_parallel()) {
    // libgomp runs all tasks on 1 thread if more than 64 per thread are open.
    const std::int64_t tasks = std::min<std::int64_t>(n, 8 * omp_get_num_threads());
#pragma omp taskloop num_tasks(tasks) shared(run)
    for (std::int64_t i = 0; i < n; i++) run(i);
  } else {
#pragma omp parallel for schedule(dynamic, 1)
    for (std::int64_t i = 0; i < n; i++) run(i);
  }
  if (err) std::rethrow_exception(err);
}

void pdo(int rows, const std::vector<std::function<void()>>& f) {
  if (rows > 64) return pfor_each(f, [](const std::function<void()>& g) { g(); });
  for (const auto& g : f) g();
}

void set_blas_threads(int n) {
  if (openblas_set_num_threads) openblas_set_num_threads(n);
}

}  // namespace ph2
