// Contract of the solver: error against dense LU, equal bits for any P and t, order of calls, wrong input.
#include <omp.h>

#include <algorithm>
#include <functional>
#include <tuple>
#include <type_traits>

#include "sample.hpp"
#include "solver_ref.hpp"

extern "C" int openblas_get_num_threads() __attribute__((weak));
using namespace ref;

namespace {
int communicators = 0;  // copies that are not free
}  // namespace
extern "C" int MPI_Comm_dup(MPI_Comm c, MPI_Comm* copy) {
  communicators++;
  return PMPI_Comm_dup(c, copy);
}
extern "C" int MPI_Comm_free(MPI_Comm* c) {
  communicators--;
  return PMPI_Comm_free(c);
}

#if defined(__linux__) && defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
// These 2 cases are the first ones: each gives the process a new largest memory.
TEST(build_gives_the_free_memory_back) {
  Options o;
  o.eps = 1e-4;
  const PointKernel a(ellipsoid(8000, {1, 0.6, 0.35}), 5);
  Solver s(a, o);
  const double before = memory_of_the_process("VmRSS:") - double(mem::current());
  s.build();
  // P = 1: 128 MB; 143 MB if the near blocks are made without mem::make_room.  P = 5: 27 to 31 MB; 30 to 34 MB.
  CHECK_LE(memory_of_the_process("VmHWM:") - before, 4e6 + 1.1 * double(mem::peak()));
}
// Large ranks on each level: the LU leaves many holes.  malloc_trim keeps the free end of a thread arena, so 1 to 8 MB
// of another case would hide the value after the LU.
TEST(factor_gives_the_free_memory_back) {
  Options o;
  o.eps = 1e-10, o.nleaf = 32;
  const auto a = needle(4000);
  Solver s(*a, o);
  mem::release();
  const double before = memory_of_the_process("VmRSS:") - double(mem::current());
  s.build();
  s.factor();
  CHECK(s.h2().near.empty() && s.h2().coup.empty());
  // P = 1, t = 1, 2: 8 to 19 MB; 47 to 66 MB without mem::release after the LU.  t = 3, 4: 17 to 39; 64 to 101 MB.
  const double part = check::procs() > 1 ? 0.2 : omp_get_max_threads() > 2 ? 0.25 : 0.16;
  const double used = memory_of_the_process("VmRSS:") - double(mem::current()) - before;
  CHECK(used > 0);
  CHECK_LE(used, 4e6 + part * double(s.context().st.b_factor));
  // Largest memory of the process / matrices: 1.22 to 1.26; 1.41 to 1.45 if the parent blocks are made without
  // mem::make_room, 1.36 to 1.44 with aligned_alloc in Mat.  More threads: 1.23 to 1.44.  More processes: it can be in
  // the build.
  if (check::procs() == 1 && omp_get_max_threads() == 1)
    CHECK_LE(memory_of_the_process("VmHWM:") - before, 1.32 * double(mem::peak()));
}
#endif

TEST_BOTH(error_follows_the_tolerance) {
  const PointKernel a(ellipsoid(1500, {1, 0.6, 0.35}), 5);
  const Mat b = rhs(a.size(), 2), ref = dense_solve(dense(a), b);
  for (double eps : std::same_as<T, double> ? std::array{1e-3, 1e-5, 1e-7} : std::array{1e-3, 1e-4, 3e-5})
    CHECK_LE(rel_diff(run<T>(a, options(eps), b).x, ref), 0.5 * eps);  // 0.23; with eps in the LU: 0.65 at 1e-3
}

// A Gram in single gives larger ranks and factors.  (sec:single)
TEST(single_has_the_ranks_of_double_and_half_of_its_bytes) {
  const auto a = body(1500);
  const Mat b = rhs(1500, 1);
  const Result d = run(*a, options(3e-5), b), s = run<float>(*a, options(3e-5), b);
  for (Side side : {kRow, kCol}) {
    const auto total = [&](const Result& r) { return std::accumulate(r.rank[side].begin(), r.rank[side].end(), 0.0); };
    CHECK_LE(total(s), 1.01 * total(d));
  }
  CHECK_LE(sum(double(s.st.b_factor)), 0.51 * sum(double(d.st.b_factor)));
  CHECK_LE(sum(double(s.st.b_h2)), 0.505 * sum(double(d.st.b_h2)));
}
// Pairs of almost equal points give pivots of the size d.  d 1e-4: 15 eps with the guard of double (eq:singleguard);
// d 1.5e-2: 2.4 eps without the SVD in each box (eq:singlenoise).
TEST(single_has_a_larger_guard) {
  const Mat b = rhs(2000, 1);
  for (const auto& [d, eps, factor] : {std::tuple(1e-4, 1e-4, 0.5), {1.5e-2, 3e-5, 1.0}}) {
    const auto a = coincident(1000, 2, d);
    within("d " + sci(d), rel_diff(run<float>(*a, options(eps), b).x, dense_solve(dense(*a), b)), factor * eps);
  }
}
// The range of single is 1e-38 to 1e38.  A power of 2 in a column of the vector, or in the matrix, gives the same power
// in the result, bit for bit.
Mat times(Mat m, int power) {  // column j times 2^(power (j - 1))
  for (int j = 0; j < m.cols(); j++)
    for (int i = 0; i < m.rows(); i++) m(i, j) *= std::exp2(power * (j - 1));
  return m;
}
TEST(single_takes_vectors_of_each_size) {
  const auto a = body(600);
  Options o = options(1e-3);
  o.keep_h2 = true;
  Solver<float> s(*a, o);
  s.build(), s.factor();
  const Mat b = rhs(600, 3);
  const Local one = s.scatter(b), all = s.scatter(times(b, 150));
  CHECK(abs_diff(times(s.gather(s.solve(all)), -150), s.gather(s.solve(one))) == 0);
  CHECK(abs_diff(times(s.gather(s.apply(all)), -150), s.gather(s.apply(one))) == 0);
}
TEST(single_takes_a_matrix_of_each_size) {
  const auto g = body(600);
  Options o = options(1e-3);
  o.equilibrate = false;
  const auto x = [&](double f) {  // (f A)^-1 f b
    const Formula a(g->points(), [&](int i, int j, double) {
      Mat e(1, 1);
      g->block({i}, {j}, e);
      return f * e(0, 0);
    });
    Mat b = rhs(600, 1);
    for (int i = 0; i < 600; i++) b(i, 0) *= f;
    return run<float>(a, o, b).x;
  };
  const Mat ref = x(1);
  for (double f : {0x1p-200, 0x1p-120, 0x1p200}) CHECK(abs_diff(x(f), ref) == 0);
}
TEST(single_has_a_least_eps_and_a_least_guard) {
  const auto a = body(60);
  CHECK_THROWS(Solver<float>(*a, options(2.9e-5)), std::invalid_argument);
  Options o = options(3e-5);
  CHECK(Solver<float>(*a, o).context().opt.guard == 0x1p-24 / 3e-5);
  o.guard = 0.3;
  CHECK(Solver<float>(*a, o).context().opt.guard == 0.3);
}

// ctest sets OPENBLAS_NUM_THREADS=1; a user does not.  With more BLAS threads the LU needs 2.8 times the time.
TEST(solver_uses_1_blas_thread) {
  if (!openblas_get_num_threads) return;
  set_blas_threads(3);
  const PointKernel a(ellipsoid(20, {1, 0.6, 0.35}), 5);
  const Solver s(a, Options{});
  CHECK(openblas_get_num_threads() == 1);
}
// P processes with t threads against 1 process with 1 thread: many levels, and boxes that split into tasks.
TEST_BOTH(solution_has_the_same_bits_as_on_one_process) {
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
      Solver<T> s(a, o, c);
      s.build();
      const Local bl = s.scatter(b);
      Run r{{}, s.gather(s.apply(bl)), 0};
      s.factor();
      r.x = s.gather(s.solve(bl));
      r.factors = s.context().st.b_factor;
      const auto& active = s.rss().factors().active;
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

TEST(keep_h2_allows_products_and_a_second_lu) {
  const auto a = body(n2);
  Options o = levels2(1e-4);
  const Mat b = rhs(n2, 1);
  Local x[2];
  for (bool keep : {false, true}) {
    o.keep_h2 = keep;
    Solver s(*a, o);
    s.build();
    const Local bl = s.scatter(b), y = s.apply(bl);
    s.factor();
    x[keep] = s.solve(bl);
    if (keep) {
      CHECK(rel_diff(s.gather(s.apply(bl)), s.gather(y)) == 0);
      s.factor();
      CHECK(rel_diff(s.gather(s.solve(bl)), s.gather(x[1])) == 0);
    } else {
      CHECK_THROWS(s.apply(bl), std::logic_error);
      CHECK_THROWS(s.factor(), std::logic_error);
    }
  }
  CHECK(abs_diff(x[0].m, x[1].m) == 0);
}

// A function that only uses a solver can take it as const.
TEST(const_solver_gives_products_and_solutions) {
  const auto a = body(n2);
  Options o = levels2(1e-4);
  o.keep_h2 = true;
  Solver s(*a, o);
  s.build();
  s.factor();
  const Mat b = rhs(n2, 1);
  const auto product_of_the_solution = [&](const Solver<>& c) { return c.gather(c.apply(c.solve(c.scatter(b)))); };
  CHECK_LE(rel_diff(product_of_the_solution(s), b), 1e-3);
}

TEST(second_build_gives_the_same_bits) {
  const auto a = body(n2);
  const Mat b = rhs(n2, 1);
  Solver s(*a, levels2(1e-4));
  Mat x[2];
  std::int64_t count[2];
  int i = 0;
  for (Mat& y : x) {
    s.build();
    CHECK_THROWS(s.solve(s.scatter(b)), std::logic_error);  // no old LU after build()
    s.factor();
    const Stats& q = s.context().st;
    count[i++] = q.entries + q.updates + q.c_build.bytes + q.c_factor.bytes;  // totals since build()
    y = s.gather(s.solve(s.scatter(b)));
  }
  CHECK(rel_diff(x[0], x[1]) == 0);
  CHECK(count[0] > 0 && count[0] == count[1]);
}

// The solver sends in its own communicator: an open message with its tag stays with the user.
TEST(open_message_of_the_user) {
  const int me = check::rank(), p = check::procs();
  const auto a = body(n2);
  const Mat b = rhs(n2, 1);
  MPI_Comm c;
  MPI_Comm_dup(MPI_COMM_WORLD, &c);
  const Mat ref = run(*a, levels2(1e-4), b).x;
  cplx out[3] = {1.0, 2.0, double(me)}, in[3];
  std::vector<MPI_Request> req(p);
  for (int q = 0; q < p; q++) MPI_Isend(out, 3, MPI_C_DOUBLE_COMPLEX, q, 71, c, &req[q]);
  Solver s(*a, levels2(1e-4), c);
  s.build();
  s.factor();
  CHECK(rel_diff(s.gather(s.solve(s.scatter(b))), ref) == 0);
  for (int q = 0; q < p; q++) {
    MPI_Recv(in, 3, MPI_C_DOUBLE_COMPLEX, q, 71, c, MPI_STATUS_IGNORE);
    CHECK(in[0] == 1.0 && in[1] == 2.0 && in[2] == double(q));
  }
  MPI_Waitall(p, req.data(), MPI_STATUSES_IGNORE);
  MPI_Comm_free(&c);
}

// The solver does not read the return codes of MPI.
TEST(mpi_error_of_the_solver_ends_the_job) {
  const auto a = body(n2);
  MPI_Comm c;
  MPI_Comm_dup(MPI_COMM_WORLD, &c);
  MPI_Comm_set_errhandler(c, MPI_ERRORS_RETURN);
  MPI_Errhandler h;
  MPI_Comm_get_errhandler(Solver(*a, Options{}, c).context().comm, &h);
  CHECK(h == MPI_ERRORS_ARE_FATAL);
  MPI_Errhandler_free(&h);
  MPI_Comm_free(&c);
}

TEST(user_frees_its_communicator) {
  const auto a = body(n2);
  const Mat b = rhs(n2, 1);
  MPI_Comm c;
  MPI_Comm_dup(MPI_COMM_WORLD, &c);
  const int before = communicators;
  {
    Solver s(*a, levels2(1e-4), c);
    MPI_Comm_free(&c);
    s.build();
    s.factor();
    CHECK(rel_diff(s.gather(s.solve(s.scatter(b))), run(*a, levels2(1e-4), b).x) == 0);
  }
  CHECK(communicators == before - 1);  // each Solver frees its own copy
}

// A copy or a move breaks the references to the context.  A temporary kernel dies before the solver.
TEST(solver_has_1_place) {
  CHECK(!std::is_copy_constructible_v<Solver<>> && !std::is_move_constructible_v<Solver<>>);
  CHECK(!std::is_copy_constructible_v<Context> && !std::is_move_constructible_v<Context>);
  CHECK(!(std::is_constructible_v<Solver<>, PointKernel, Options>));
  CHECK((std::is_constructible_v<Solver<>, const PointKernel&, Options>));
  CHECK((std::is_same_v<decltype(std::declval<Solver<>&>().context()), const Context&>));  // options: checked 1 time
}

// A full vector has another order: it is no local part, also on 1 process and in braces.
template <class T>
concept TakesMatInBraces = requires(void f(const T&), const Mat& full) { f({full}); };
static_assert(TakesMatInBraces<Mat> && !TakesMatInBraces<Local>);
TEST(local_part_of_a_vector) {
  CHECK(!(std::is_invocable_v<decltype(&Solver<>::solve), Solver<>, Mat>));
  CHECK(!(std::is_invocable_v<decltype(&Solver<>::apply), Solver<>, Mat>));
  CHECK((std::is_invocable_v<decltype(&Solver<>::solve), Solver<>, Local>));
  const auto a = body(n2);
  const Solver s(*a, levels2(1e-4));
  const Mat full = random(n2, 2, 1);
  const auto dofs = s.dofs();
  Local x{Mat(int(dofs.size()), 2)};
  for (int j = 0; j < 2; j++)
    for (int i = 0; i < x.m.rows(); i++) x.m(i, j) = full(dofs[i], j);
  CHECK(abs_diff(s.scatter(full).m, x.m) == 0 && abs_diff(s.gather(x), full) == 0);
}

TEST(right_hand_sides_are_independent) {
  const auto a = body(n2);
  Solver s(*a, levels2(1e-4));
  s.build();
  s.factor();
  const Mat b = rhs(n2, 5), x = s.gather(s.solve(s.scatter(b)));
  CHECK(x.cols() == 5);
  for (int j = 0; j < 5; j++)
    CHECK_LE(rel_diff(s.gather(s.solve(s.scatter(b.block(0, j, n2, 1)))), x.block(0, j, n2, 1)), 1e-12);
  CHECK(s.gather(s.solve(s.scatter(Mat(n2, 2)))).norm() == 0);
}

TEST(sampled_residual_is_the_residual) {
  const auto a = body(n2);
  Solver s(*a, levels2(1e-3));
  s.build();
  s.factor();
  const Mat m = dense(*a), b = rhs(n2, 2);
  const Local bl = s.scatter(b), xl = s.solve(bl);
  const Mat y = mul(m, s.gather(xl));
  const auto part = [](const Mat& v, int j) { return v.block(0, j, v.rows(), 1); };
  const double r = std::max(rel_diff(part(y, 0), part(b, 0)), rel_diff(part(y, 1), part(b, 1)));
  CHECK_LE(std::abs(s.sampled_residual(xl, bl, n2) / r - 1), 1e-9);
  CHECK_LE(std::abs(s.sampled_residual(xl, bl, 5000) / r - 1), 1e-9);  // more than N: all rows
  CHECK_LE(std::abs(std::log2(s.sampled_residual(xl, bl, n2 / 4) / r)), 1);
  const Local zero{Mat(xl.m.rows(), 2)};
  CHECK_LE(std::abs(s.sampled_residual(zero, bl, 100) - 1), 1e-14);
  CHECK(s.sampled_residual(zero, zero, 100) == 0);
  CHECK(s.sampled_residual(xl, zero, 100) == HUGE_VAL);
  const auto times = [](Local v, double f) {
    for (std::int64_t i = 0; i < v.m.size(); i++) v.m.data()[i] *= f;
    return v;
  };
  CHECK(!(s.sampled_residual(zero, times(bl, 1e-170), 100) < 1));  // the squares are 0
  CHECK_LE(std::abs(s.sampled_residual(zero, times(bl, 1e152), 100) - 1), 1e-14);  // 100 |b|^2 is infinite
  CHECK(std::isnan(s.sampled_residual(times(xl, 1e154), times(bl, 1e154), 100)));  // |b|^2 is, the residual is not
  // Column 1 of b is small and its x is 0.
  Local small = bl, wrong = xl;
  for (int i = 0; i < small.m.rows(); i++) small.m(i, 1) *= 1e-6, wrong.m(i, 1) = 0;
  CHECK_LE(std::abs(s.sampled_residual(wrong, small, 100) - 1), 1e-14);
  Local half = s.scatter(mul(m, b));  // residual of bl: only in the second half of the rows
  const int lo = s.context().local_range().first;
  for (int j = 0; j < 2; j++)
    for (int i = std::max(n2 / 2 - lo, 0); i < half.m.rows(); i++) half.m(i, j) = 0;
  CHECK(s.sampled_residual(bl, half, n2 / 8) > 0.5);
}

// b is 0 in the sample, as for a feed on a few edges.
TEST(sampled_residual_of_a_unit_vector) {
  const auto a = body(n2);
  Solver s(*a, levels2(1e-3));
  s.build();
  s.factor();
  constexpr int count = 200;
  const auto rows = bit_reversed(n2, count);
  int i = 0;
  while (std::find(rows.begin(), rows.end(), i) != rows.end()) i++;
  Mat unit(n2, 1);
  unit(s.context().tree.perm[i], 0) = 1;
  const Local b = s.scatter(unit), x = s.solve(b);
  CHECK_LE(std::abs(std::log2(s.sampled_residual(x, b, count) / s.sampled_residual(x, b, n2))), 1);
}

// The products of 1 column overflow; the other column has the residual 0.
TEST(sampled_residual_keeps_a_nan) {
  struct Scaled : Derived {
    using Derived::Derived;
    double factor = 1;
    void block(const std::vector<int>& r, const std::vector<int>& c, Mat& m) const override {
      g_->block(r, c, m);
      for (std::int64_t i = 0; i < m.size(); i++) m.data()[i] *= factor;
    }
  } a(body(n2));
  const Solver s(a, levels2(1e-3));
  a.factor = 1e200;
  for (int bad : {0, 1}) {
    Mat x(n2, 2);
    for (int i = 0; i < n2; i++) x(i, bad) = std::polar(1e200, 0.7 * i);
    CHECK(std::isnan(s.sampled_residual(s.scatter(x), s.scatter(Mat(n2, 2)), 100)));
  }
}

TEST(condition_estimate_against_singular_values) {
  std::vector<double> d(300), inverse(300);
  for (int i = 0; i < 300; i++) d[i] = std::pow(10, 2 * std::sin(i)), inverse[i] = 1 / d[i];
  const std::pair<KernelPtr, double> cases[] = {
      {body(300), 0.7}, {body(300, 5, true), 0.7}, {graded(2).a, 0.7},  // 2 solves give 0.67
      {std::make_shared<Masked>(body(300), d, inverse), 0.05}};  // the first solve gives the largest value
  for (const auto& [a, least] : cases)
    for (bool scaled : {false, true}) {
      Options o = levels2(1e-6);
      o.equilibrate = scaled;
      Solver s(*a, o), alone(*a, o, MPI_COMM_SELF);
      s.build(), alone.build();
      s.factor(), alone.factor();
      const Context& c = s.context();
      const auto all = range(0, a->size());
      Mat x, y;
      std::vector<double> sigma;
      svd(c.entries({all, all}, {})[0], x, sigma, y);
      const double estimate = s.condition_estimate(), ratio = estimate * sigma[0] / c.scale;
      double most = estimate;
      MPI_Allreduce(MPI_IN_PLACE, &most, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      CHECK(estimate == most);  // equal on all processes
      CHECK_LE(std::abs(estimate / alone.condition_estimate() - 1), 1e-9);  // for each P
      CHECK_LE(ratio, 1.001);
      CHECK_LE(least, ratio);
    }
}

// A - f (A u)(u^T A) / (u^T A u), u = 1: singular for f = 1, but no pivot is 0, because the LU changes the matrix.
TEST(condition_estimate_shows_a_singular_matrix) {
  struct Deflated : Derived {
    Deflated(KernelPtr g, double f) : Derived(std::move(g)), row(size()), column(size()) {
      const Mat a = dense(*g_);
      cplx sum = 0;
      for (int j = 0; j < size(); j++)
        for (int i = 0; i < size(); i++) column[i] += a(i, j), row[j] += a(i, j), sum += a(i, j);
      for (cplx& v : row) v *= f / sum;
    }
    void block(const std::vector<int>& r, const std::vector<int>& c, Mat& m) const override {
      g_->block(r, c, m);
      for (int j = 0; j < m.cols(); j++)
        for (int i = 0; i < m.rows(); i++) m(i, j) -= column[r[i]] * row[c[j]];
    }
    std::vector<cplx> row, column;
  };
  for (bool first : {false, true})
    for (double eps : {1e-3, 1e-6})
      for (double f : {0.99, 1.0}) {
        const Deflated a(body(n2, 5, first), f);
        Solver s(a, options(eps));
        s.build();
        s.factor();
        const double loss = eps * s.condition_estimate();
        if (f == 1) CHECK_LE(10, loss);
        else CHECK_LE(loss, 0.1);
      }
}

TEST(calls_in_a_wrong_order_and_a_singular_matrix) {
  const auto a = body(100);
  Solver s(*a, options(1e-4, 100), MPI_COMM_SELF);
  CHECK_THROWS(s.factor(), std::logic_error);  // before build
  CHECK_THROWS(s.h2(), std::logic_error);
  s.build();
  CHECK_THROWS(s.solve(Local{rhs(100, 1)}), std::logic_error);  // before factor
  CHECK_THROWS(s.condition_estimate(), std::logic_error);
  CHECK_THROWS(s.rss(), std::logic_error);
  // The LU reports a singular matrix on each process.
  const Short zero(a, -1);
  Solver z(zero, options(1e-4, 100));
  z.build();
  CHECK_THROWS(z.factor(), CollectiveError);
}

// The points of this process can change; the entries stay.
struct Moved : Derived {
  using Derived::Derived;
  void block(const std::vector<int>& r, const std::vector<int>& c, Mat& m) const override { g_->block(r, c, m); }
};

// Wrong input on 1 process is an exception on all.
TEST(wrong_input_on_1_process) {
  const auto a = body(n2);
  Options o = levels2(1e-4);
  o.keep_h2 = true;
  Solver s(*a, o);
  s.build();
  s.factor();
  const auto [lo, hi] = s.context().local_range();
  const bool bad = check::rank() == check::procs() - 1;
  const Local b{Mat(hi - lo, 2)}, more{Mat(hi - lo + bad, 2)}, less{Mat(hi - lo - bad, 2)};
  const Local none{Mat(bad ? 0 : hi - lo, 2)}, cols{Mat(hi - lo, 2 + bad)};
  const Mat full(n2 - bad, 1);
  const auto all = [&](const char* name, const std::function<void()>& f) {
    bool local = false, other = false;
    try {
      f();
    } catch (const std::invalid_argument&) {
      local = true;
    } catch (const CollectiveError&) {
      other = true;
    }
    if (!local && !other) check::fail(name, 0, "no error");
    if (bad && !local) check::fail(name, 0, "the process with the fault does not see it");
  };
  for (const Local* w : {&more, &less, &none, &cols}) {
    if (w == &cols && check::procs() == 1) continue;  // 3 columns are correct on 1 process
    all("solve", [&] { s.solve(*w); });
    all("apply", [&] { s.apply(*w); });
    all("gather", [&] { s.gather(*w); });
    all("residual x", [&] { s.sampled_residual(*w, b, 10); });
    all("residual b", [&] { s.sampled_residual(b, *w, 10); });
  }
  all("scatter", [&] { s.scatter(full); });
  all("residual columns", [&] { s.sampled_residual(b, Local{Mat(hi - lo, 1)}, 10); });
  for (int count : {-5, 0, 11, 20})
    if (count < 1 || check::procs() > 1) all("residual count", [&] { s.sampled_residual(b, b, bad ? count : 10); });
  Options wrong = o;
  if (bad) wrong.eps = -1;
  all("options", [&] { Solver z(*a, wrong); });
  Moved k(a);
  if (bad) k.x_[7] = std::nan("");
  all("point", [&] { Solver z(k, o); });
  k.x_ = a->points();
  if (bad) k.x_.resize(3 * n2 + 3);
  all("number of points", [&] { Solver z(k, o); });
  CHECK_LE(rel_diff(s.gather(s.apply(s.scatter(rhs(n2, 1)))), mul(dense(*a), rhs(n2, 1))), 1e-3);  // still usable
}

// 1 value on 1 process, in the last column.
TEST(vector_that_is_not_finite) {
  const auto a = body(n2);
  Options o = levels2(1e-4);
  o.keep_h2 = true;
  Solver s(*a, o);
  s.build();
  s.factor();
  const Local good{Mat(int(s.dofs().size()), 2)};
  for (const cplx v : {cplx(std::nan("")), cplx(0, HUGE_VAL)}) {
    Local w = good;
    Mat full(n2, 2);
    if (check::rank() == check::procs() - 1) w.m(w.m.rows() - 1, 1) = full(n2 - 1, 1) = v;
    CHECK_THROWS(s.solve(w), std::invalid_argument);
    CHECK_THROWS(s.apply(w), std::invalid_argument);
    CHECK_THROWS(s.gather(w), std::invalid_argument);
    CHECK_THROWS(s.scatter(full), std::invalid_argument);
    CHECK_THROWS(s.sampled_residual(w, good, 10), std::invalid_argument);
    CHECK_THROWS(s.sampled_residual(good, w, 10), std::invalid_argument);
  }
}

// All processes use the points of process 0; options and points that differ are an error on all.
TEST(options_and_points_that_differ_between_processes) {
  const bool several = check::procs() > 1, other = several && check::rank() == check::procs() - 1;
  const auto rejected = [](const PointCloud& c, const Options& o) {
    const PointKernel a(c, 5);
    try {
      Solver s(a, o);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  const PointCloud c = ellipsoid(500, {1, 0.6, 0.35});
  Options o;
  CHECK(!rejected(c, o));
  // Each option alone: a new option does not compile without a name here.
  auto& [eps, eta, nleaf, id_factor, lu_factor, sample, near, gap, equilibrate, guard, screen, root_tile, keep_h2,
         trace] = o;
  const auto found = [&](auto& option, auto value) {
    const auto old = option;
    if (other) option = value;
    const bool r = rejected(c, o);
    option = old;
    return r == several;
  };
  CHECK(found(eps, 1e-3));
  CHECK(found(eta, std::nextafter(eta, 3)));
  CHECK(found(nleaf, nleaf - 1));
  CHECK(found(id_factor, 10));
  CHECK(found(lu_factor, 5));
  CHECK(found(sample, 0.5));
  CHECK(found(near, 8));
  CHECK(found(gap, 100));
  CHECK(found(equilibrate, false));
  CHECK(found(guard, 1e-3));
  CHECK(found(screen, 0));
  CHECK(found(root_tile, 64));
  CHECK(found(keep_h2, true));
  CHECK(found(trace, true));
  PointCloud exchanged = c;
  if (other) std::swap_ranges(&exchanged.x[0], &exchanged.x[3], &exchanged.x[3]);
  CHECK(rejected(exchanged, o) == several);
  CHECK(rejected(ellipsoid(500 - other, {1, 0.6, 0.35}), o) == several);
  // 1 coordinate that differs by a part of the size of the body, which is about 2, at any distance from the origin.
  for (double shift : {0.0, 1e3})
    for (const auto& [difference, limit] : {std::pair(1e-8, true), {1e-10, false}})
      for (int i : {0, 749, 1499}) {
        PointCloud moved = c;
        for (double& v : moved.x) v += shift;
        if (other) moved.x[i] += difference;
        CHECK(rejected(moved, o) == (several && limit));
      }
}

// On a regular mesh the order of the DoFs, the near lists and the columns of the ID test depend on the last bits.
// A small first sample: the test fails for many boxes, so its columns change the bits of the solution.
TEST(points_that_differ_by_rounding) {
  Options o = options(1e-3, 20);
  o.sample = 0.3;
  for (int n : {512, 1058}) {  // 16 x 16, 23 x 23 points on each plate
    PointCloud c = two_plates(n, 0.3);
    const auto a = std::make_shared<PointKernel>(c, 5);
    const Mat b = rhs(n, 1), x = run(*a, o, b).x;
    for (double& v : c.x) v *= 1 + 1e-15 * check::rank();
    Moved k(a);
    k.x_ = c.x;
    CHECK(rel_diff(run(k, o, b).x, x) == 0);
    within("rounded entries", rel_diff(run(PointKernel(c, 5), o, b).x, dense_solve(dense(*a), b)), o.eps);
  }
}

// The blocks of the first build() are gone when the second one fails.
TEST(build_that_fails_after_a_good_one) {
  struct Late : Derived {
    using Derived::Derived;
    bool bad = false;
    void block(const std::vector<int>& r, const std::vector<int>& c, Mat& m) const override {
      if (bad) throw 5;  // not a std::exception
      g_->block(r, c, m);
    }
  } a(body(n2));
  Solver s(a, levels2(1e-4), MPI_COMM_SELF);
  s.build();
  a.bad = true;
  CHECK_THROWS(s.build(), int);
  CHECK_THROWS(s.factor(), std::logic_error);
  CHECK_THROWS(s.apply(Local{rhs(n2, 1)}), std::logic_error);
  CHECK_THROWS(s.h2(), std::logic_error);
  a.bad = false;
  s.build();
  s.factor();
  const Local b{rhs(n2, 1)};
  CHECK_LE(s.sampled_residual(s.solve(b), b, n2), 2e-4);
}

// An entry that is not finite is an error, not a wrong solution.
TEST(entries_that_are_not_finite) {
  const auto g = body(n2);
  const Options o = levels2(1e-4);
  const Tree t = build_tree(g->points(), o.nleaf, o.gap);
  const Lists l = build_lists(t, o.eta);
  const int x = t.first(t.depth), y = l.near[x][0] == x ? l.near[x][1] : l.near[x][0];
  const int i = t.perm[t.beg[x]], j = t.perm[t.beg[y]];
  const auto fails = [&](const std::string& name, const Kernel& a) {
    bool thrown = false;
    try {
      Solver s(a, o, MPI_COMM_SELF);
      s.build();
      s.factor();
    } catch (const std::runtime_error&) {
      thrown = true;
    }
    if (!thrown) check::fail(name.c_str(), 0, "no error");
  };
  fails("NaN on the diagonal", Spoiled(g, i, i, std::nan("")));
  fails("infinite diagonal", Spoiled(g, i, i, HUGE_VAL));
  fails("NaN in a near block", Spoiled(g, i, j, std::nan("")));
  PointCloud c = ellipsoid(n2, {1, 0.6, 0.35});
  std::copy_n(&c.x[0], 3, &c.x[3]);
  fails("2 equal points", PointKernel(c, 5));  // 1 / 0
}
