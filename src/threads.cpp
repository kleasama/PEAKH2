#include "threads.hpp"

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <exception>
#include <thread>

extern "C" void openblas_set_num_threads(int) __attribute__((weak));

namespace ph2 {

namespace {
// Keeps the first exception of a loop.
class FirstError {
 public:
  template <class F>
  void guard(const F& f) {
    try {
      f();
    } catch (...) {
      if (!found_.exchange(true)) first_ = std::current_exception();
    }
  }
  bool found() const { return found_; }
  void rethrow() const {
    if (first_) std::rethrow_exception(first_);
  }

 private:
  std::atomic<bool> found_{false};
  std::exception_ptr first_;
};
}  // namespace

void pfor(std::int64_t n, const std::function<void(std::int64_t)>& f) {
  if (n <= 0) return;
  if (n == 1 && (omp_in_parallel() || omp_get_max_threads() == 1)) return f(0);
  FirstError err;
  const auto run = [&](std::int64_t i) { err.guard([&] { f(i); }); };
  if (omp_in_parallel()) {
    // libgomp runs all tasks on 1 thread if more than 64 per thread are open.
    const std::int64_t tasks = std::min<std::int64_t>(n, 8 * omp_get_num_threads());
#pragma omp taskloop num_tasks(tasks) shared(run)
    for (std::uint64_t i = 0; i < std::uint64_t(n); i++) run(i);  // unsigned: clang compares its own counter with n
  } else {
#pragma omp parallel for schedule(dynamic, 1)
    for (std::int64_t i = 0; i < n; i++) run(i);
  }
  err.rethrow();
}

void pgraph(const std::vector<std::vector<int>>& before, const std::function<void(int)>& f) {
  const int n = int(before.size());
  std::vector<char> name(n);  // name[i] has no value: its address is the name of task i for OpenMP
  FirstError err;
#pragma omp parallel
#pragma omp single
  for (int i = 0; i < n; i++) {
    const std::vector<int>& first = before[i];
#pragma omp task depend(iterator(std::size_t k = 0 : first.size()), in : (name[first[k]])) depend(out : (name[i]))
    if (!err.found()) err.guard([&] { f(i); });
  }
  err.rethrow();
}

void pfor_in_order(int n, const std::function<void(int, const Wait&)>& f) {
  constexpr int kPolls = 100000;  // about 0.1 ms; then other programs can have the core
  struct Stop {};
  std::vector<std::atomic<bool>> done(n);
  std::atomic<int> next = 0;
  FirstError err;
  const Wait wait = [&](int j) {
    for (int i = 0; j >= 0 && !done[j].load(std::memory_order_acquire); i++) {
      if (err.found()) throw Stop();
      if (i > kPolls) std::this_thread::yield();
    }
  };
#pragma omp parallel
  for (int i; (i = next++) < n && !err.found();)
    err.guard([&] {
      f(i, wait);
      done[i].store(true, std::memory_order_release);
    });
  err.rethrow();
}

void pdo(int rows, const std::vector<std::function<void()>>& f) {
  if (rows > 64) return pfor_each(f, [](const std::function<void()>& g) { g(); });
  for (const auto& g : f) g();
}

void set_blas_threads(int n) {
  if (openblas_set_num_threads) openblas_set_num_threads(n);
}

}  // namespace ph2
