// RS-S LU and the solver facade: error against dense LU and against the Mie series.
#include <omp.h>

#include <algorithm>
#include <array>
#include <numbers>
#include <set>
#include <type_traits>

#include "solver_ref.hpp"

using namespace ref;

namespace {
struct Result {
  Mat x;  // DoF order
  Stats st;
  std::vector<int> ru, rv, kept;
  Tree tree;
  Lists lists;
};
Result run(const Kernel& a, const Options& o, const Mat& b) {
  Solver s(a, o);
  s.build();
  Result r{{}, {}, s.h2().ru, s.h2().rv, {}, s.context().tree, s.context().lists};
  s.factor();
  r.x = s.gather(s.solve(s.scatter(b)));
  r.st = s.context().st;
  r.kept = s.rss().kept();
  return r;
}
Mat reference(const Kernel& a) { return dense_solve(dense(a), rhs(a.size(), 2)); }
// Solution error against dense LU <= factor * eps.  ref: reference(a), for more than 1 run with the same matrix.
Result check_solve(const std::string& name, const Kernel& a, const Options& o, double factor, const Mat& ref = {}) {
  Result r = run(a, o, rhs(a.size(), 2));
  within(name, rel_diff(r.x, ref.empty() ? reference(a) : ref), factor * o.eps);
  return r;
}
// Small case with 2 levels (16 leaves) for the tests of the structure.
constexpr int n2 = 600;
Options levels2(double eps) { return options(eps, 40); }
// The H2 matrix as a dense matrix in DoF order.
Mat h2_dense(Solver& s) { return s.gather(s.apply(s.scatter(Mat::identity(int(s.context().tree.n))))); }
}  // namespace

TEST(error_against_dense_lu) {
  struct Case {
    const char* name;
    KernelPtr a;
    double eps, eta, factor;
  };
  // The first-kind matrix has the larger condition number.
  const auto s2 = body(1000), s1 = body(1000, 5, true);
  const Mat x2 = reference(*s2), x1 = reference(*s1), none;
  for (const Case& c : {Case{"second kind, eta 1", s2, 1e-4, 1, 2}, Case{"second kind, eta 3", s2, 1e-6, 3, 2},
                        Case{"first kind, eta 1", s1, 1e-4, 1, 8}, Case{"first kind, eta 3", s1, 1e-6, 3, 8},
                        Case{"plates, second kind", plates(1152), 1e-5, 2, 2},
                        Case{"plates, first kind", plates(1152, true), 1e-5, 2, 8}}) {
    const Mat& ref = c.a == s2 ? x2 : c.a == s1 ? x1 : none;
    const Result r = check_solve(c.name, *c.a, options(c.eps, 32, c.eta), c.factor, ref);
    if (r.lists.top >= r.tree.depth) check::fail(c.name, 0, "the case has only 1 level");
    CHECK(r.st.guarded == 0 && r.st.fill_added > 0);
    CHECK(r.st.root_size < r.tree.n / 2);
  }
}

// 3 points per wavelength and the default sample.
TEST(two_plates_at_a_high_wave_number) {
  check_solve("k 40", PointKernel(two_plates(1152, 0.3), 40), options(1e-6, 50), 2);
}

// The error of the smallest cells is relative to their own solution.
TEST(small_elements_of_a_graded_mesh) {
  const auto [a, b] = graded(6);
  const int n = a->size(), m = 256;
  const Mat ref = dense_solve(dense(*a), b);
  double e[2];
  for (bool scaled : {false, true}) {
    Options o = options(1e-4, 20);
    o.equilibrate = scaled;
    const Mat x = run(*a, o, b).x;
    e[scaled] = rel_diff(x.block(n - m, 0, m, 1), ref.block(n - m, 0, m, 1)) / o.eps;
    if (scaled) CHECK_LE(rel_diff(x, ref) / o.eps, 30);
  }
  CHECK_LE(e[1], 30);
  CHECK(e[0] > 300);  // the case needs the scale
}

// 1 diagonal entry of rounding size in a matrix of small condition.
TEST(tiny_diagonal_entry) {
  const auto g = body(n2);
  for (double v : {1e-14, 1e-6, 0.0}) check_solve("diagonal " + sci(v), Spoiled(g, 7, 7, v), options(1e-4), 3);
}

// Leaves of the second field only have a diagonal block of size q; the large entries are in other near blocks.
// With a small guard the pivot ratio must see the full block of a box: 12 to 95 eps with the matrix scale alone.
TEST(tiny_diagonal_blocks) {
  struct Case {
    bool scaled;
    double guard, factor;
  };
  for (double q : {0.0, 1e-14, 1e-8}) {
    const auto a = two_fields(700, q);
    const Mat ref = reference(*a);
    for (const auto& [scaled, guard, factor] : {Case{false, 2e-5, 1}, {true, 2e-5, 10}, {false, 1e-8, 10}}) {
      if (guard < 2e-5 && q != 1e-14) continue;
      Options o = options(1e-4, 10, 0.5);
      o.equilibrate = scaled, o.guard = guard;
      const std::string name = "q " + sci(q) + ", guard " + sci(guard) + (scaled ? ", scaled" : "");
      CHECK_LE(check_solve(name, *a, o, factor, ref).st.root_size, 1000);
    }
  }
}

// N = 800: the smallest eigenvalues of the fill Grams are noise of both signs.  With lambda in place of |lambda|:
// 51 eps at 1e-12 (threshold), 2 to 4.5 eps at 3e-11 (order).  Correct: 0.85 eps at 1e-9, below 0.42 eps at the others.
TEST(small_tolerances_are_reached) {
  const auto a = body(800, 5, true);
  const Mat ref = reference(*a);
  for (const auto& [eps, factor] : {std::pair(1e-9, 2), {1e-10, 1}, {3e-11, 1}, {1e-12, 1}})
    check_solve("first kind, eps " + sci(eps), *a, options(eps), factor, ref);
}

// The condition number is 1.4, but A_RR of some boxes is weak or only rounding noise (its pivots have equal size).
TEST(weak_pivots_go_to_the_skeleton) {
  struct Case {
    int m, q;
    double d;
    int root;  // only the weak directions go to the skeleton, not the full box
  };
  for (const auto& [m, q, d, root] : {Case{70, 10, 0, 200}, {200, 2, 0, 320}, {200, 5, 1e-6, 220}}) {
    const Options o = options(1e-6);
    const Result r = check_solve("q " + std::to_string(q) + ", d " + sci(d), *coincident(m, q, d), o, 0.1);
    CHECK(r.st.guarded > 0);
    CHECK(r.st.min_pivot >= o.guard);
    CHECK(r.st.root_size <= root);
  }
}

// Fill threshold far below the H2 error: the LU must solve the H2 system itself.
// Measured on 3 CPU types: at most 3e-12.  Without |lambda| in the extension: at least 8e-11.
TEST(lu_without_truncation_solves_the_h2_system) {
  for (bool first : {false, true}) {
    const auto a = body(1000, 5, first);
    Solver s(*a, options(1e-2));
    s.build();
    const Mat h = h2_dense(s), b = rhs(1000, 1);
    s.context().opt.eps = 1e-12;
    s.factor();
    within("solve", rel_diff(s.gather(s.solve(s.scatter(b))), dense_solve(h, b)), 3e-11);
  }
}

TEST(skeletons_hold_the_h2_bases_and_the_fill) {
  const auto a = body(n2);
  const Result r = run(*a, levels2(1e-4), rhs(n2, 1));
  CHECK(r.tree.depth == 4 && r.lists.top == 3);
  int more = 0;
  for (int x = r.tree.first(r.lists.top); x < r.tree.nodes(); x++) {
    CHECK(r.kept[x] >= std::max(r.ru[x], r.rv[x]));
    more += r.kept[x] > std::max(r.ru[x], r.rv[x]);
  }
  CHECK(more > 0);
  int root = 0;
  for (int x = r.tree.first(r.lists.top); x < 2 * r.tree.first(r.lists.top); x++) root += r.kept[x];
  CHECK(r.st.root_size == root);
}

TEST(small_systems) {
  for (int n : {1, 2, 20, 60}) {  // 60: 2 leaves, no far field; the others: 1 leaf
    const Result r = check_solve("n = " + std::to_string(n), *body(n), options(1e-4), 1e-9);
    CHECK(r.st.root_size == n);
  }
}

TEST(leaves_of_few_dofs) {
  Options o = options(1e-4, 1);
  for (int n : {3, 5, 33, 100}) check_solve("1 DoF, n = " + std::to_string(n), *body(n), o, 1);
  o.nleaf = 4, o.gap = 0.02;
  check_solve("gap split", *body(400), o, 2);
}

TEST(more_processes_than_boxes) {
  const Result r = check_solve("4 leaves", *needle(128), options(1e-6), 5);
  CHECK(r.tree.depth == 2 && r.lists.top == 2);
  // Processes without a box report the missing H2 matrix too.
  const auto a = needle(128);
  Solver s(*a, options(1e-6));
  CHECK_THROWS(s.factor(), std::logic_error);
  s.build();
  s.factor();
  CHECK_THROWS(s.factor(), std::logic_error);
}

TEST(far_blocks_of_rank_0) {
  const auto g = body(1000);
  const Options o = options(1e-4);
  const std::vector<double> half = lower_half(*g, o), one(1000, 1.0);
  check_solve("no rows", Masked(g, half, one), o, 5);
  check_solve("no columns", Masked(g, one, half), o, 5);
  const Result r = check_solve("no far block", Short(g, 0.15), o, 2);
  CHECK(*std::max_element(r.ru.begin(), r.ru.end()) == 0);
}

TEST(guard_keeps_the_pivots_and_the_error) {
  const auto a = body(n2);
  Options o = levels2(1e-4);
  o.guard = 0.3;  // some boxes need the common space, some keep all DoFs
  const Result r = check_solve("guard 0.3", *a, o, 2);
  CHECK(r.st.guarded > 0);
  CHECK(r.st.min_pivot >= 0.3);
  CHECK(r.st.root_size < n2);
  o.guard = 1;  // no pivot passes: the root is the whole matrix
  const Result all = check_solve("guard 1", *a, o, 2);
  CHECK(all.st.root_size == n2 && all.st.updates == 0);
}

// The rows of 2 sibling leaves change places: both diagonal blocks are almost 0, the matrix is regular.
// The far field has a small number of entries: take the full sample.
TEST(singular_leaf_blocks) {
  const auto g = body(1000);
  Options o = options(1e-4);
  o.sample = 100;
  const Tree t = build_tree(g->points(), {o.nleaf, 0});
  std::vector<int> p = range(0, 1000);
  const int x = t.first(t.depth) + 4;
  CHECK(t.size(x) <= t.size(x + 1));
  for (int i = 0; i < t.size(x); i++) std::swap(p[t.perm[t.beg[x] + i]], p[t.perm[t.beg[x + 1] + i]]);
  const Result r = check_solve("swap", Permuted(std::make_shared<Short>(g, 0.15), p), o, 2);
  CHECK(r.st.guarded >= 2);
}

// 2 equal rows and columns: no pivot is exactly 0, only the root shows the fault.
TEST(root_pivot_shows_a_singular_matrix) {
  struct Twin : Derived {
    int copy;  // DoF that is equal to DoF 0
    Twin(KernelPtr g, int c) : Derived(std::move(g)), copy(c) {}
    void block(const std::vector<int>& r, const std::vector<int>& c, Mat& m) const override {
      auto p = r, q = c;
      std::replace(p.begin(), p.end(), copy, 0), std::replace(q.begin(), q.end(), copy, 0);
      g_->block(p, q, m);
    }
  };
  const auto g = body(1000);
  const Tree t = build_tree(g->points(), {50, 0});
  const auto at = std::find(t.perm.begin(), t.perm.end(), 0);
  const int next = at + 1 < t.perm.end() ? at[1] : at[-1];
  for (int copy : {0, next}) {
    const Twin a(g, copy);
    Solver s(a, options(1e-4));
    s.build();
    s.factor();
    const double v = s.context().st.root_pivot;
    if (copy) CHECK_LE(v, 1e-9);
    if (!copy) CHECK_LE(1e-3, v);
  }
}

TEST(screen_drops_updates_and_keeps_the_error) {
  const auto a = body(1000);
  const Mat ref = reference(*a);
  Options o = options(1e-5);
  const Result on = check_solve("screen 200", *a, o, 2, ref);
  o.screen = 0;
  const Result off = check_solve("screen off", *a, o, 2, ref);
  CHECK(sum(double(off.st.skipped)) == 0);
  CHECK(sum(double(on.st.skipped)) > 0.1 * sum(double(off.st.updates)));
  CHECK(sum(double(on.st.updates + on.st.skipped)) == sum(double(off.st.updates)));
  CHECK_LE(rel_diff(on.x, off.x) / o.eps, 0.01);  // a screen at tau (not tau / 200) gives 0.3
}

// Each tile of the root is 1 message; narrow tiles also have more receivers.
TEST(root_tile_has_its_effect) {
  if (check::procs() == 1) return;
  const auto a = body(n2);
  double sent[2], tiles[2];
  int i = 0;
  for (int w : {16, 96}) {
    Options o = levels2(1e-4);
    o.root_tile = w;
    const Stats st = run(*a, o, rhs(n2, 1)).st;
    tiles[i] = (st.root_size - 1) / w + 1;
    sent[i++] = sum(double(st.c_factor.messages));
  }
  CHECK(tiles[0] > tiles[1]);
  CHECK_LE(tiles[0] - tiles[1], sent[0] - sent[1]);
}

TEST(trace_lists_each_update_once) {
  const auto a = body(n2);
  Options o = levels2(1e-4);
  o.trace = true, o.screen = 0;
  Solver s(*a, o);
  s.build();
  s.factor();
  const Tree& t = s.context().tree;
  const Lists& ls = s.context().lists;
  double all = 0;
  for (int l = ls.top; l <= t.depth; l++)
    for (int x = t.first(l); x < 2 * t.first(l); x++) all += std::pow(double(ls.near[x].size()) - 1, 2);
  const auto& tr = s.rss().trace();
  CHECK(sum(double(tr.size())) == all);
  CHECK(std::int64_t(tr.size()) == s.context().st.updates);
  // Order: level (leaf first), colour, box.  In 1 colour round each target has 1 writer.
  std::vector<int> colour(t.nodes());
  for (int l = ls.top; l <= t.depth; l++) {
    const auto cls = colour_level(t, ls, l);
    for (std::size_t c = 0; c < cls.size(); c++)
      for (int x : cls[c]) colour[x] = int(c);
  }
  const auto round = [&](int b) { return std::array<int, 2>{-level_of(b), colour[b]}; };
  std::set<std::pair<int, int>> target;
  for (std::size_t i = 0; i < tr.size(); i++) {
    const auto [b, x, y] = tr[i];
    CHECK(x != b && y != b && ls.is_near(b, x) && ls.is_near(b, y));
    CHECK(s.context().owner.own(x, y) == check::rank());
    if (i > 0) CHECK(round(tr[i - 1][0]) <= round(b));
    if (i > 0 && round(tr[i - 1][0]) != round(b)) target.clear();
    CHECK(target.emplace(x, y).second);
  }
}

TEST(keep_h2_allows_products_and_a_second_lu) {
  const auto a = body(n2);
  Options o = levels2(1e-4);
  const Mat b = rhs(n2, 1);
  Mat x[2];
  for (bool keep : {false, true}) {
    o.keep_h2 = keep;
    Solver s(*a, o);
    s.build();
    const Mat bl = s.scatter(b), y = s.apply(bl);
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
  CHECK(x[0].rows() == x[1].rows() && (x[0].empty() || rel_diff(x[0], x[1]) == 0));
}

// Plates: large couplings.  The blocks and bases of the H2 matrix move into the factors.
TEST(memory_of_the_factorisation) {
  const auto a = plates(1152);
  for (bool keep : {false, true}) {
    Options o = options(1e-4);
    o.keep_h2 = keep;
    const auto base = mem::current();
    Solver s(*a, o);
    s.build();
    const auto h2 = keep ? s.context().st.b_h2 : 0;
    for (int twice = 0; twice <= keep; twice++) {  // a second factor() frees the first LU
      mem::reset_peak();
      s.factor();
      const auto lu = s.context().st.b_factor;
      CHECK(mem::current() - base == h2 + lu);
      CHECK(s.context().st.b_peak == mem::peak());
      if (check::procs() == 1) CHECK_LE(double(mem::peak() - base - h2) / double(lu), 1.26);
    }
  }
}

// Only packed Grams, records and panels travel.  With full Grams: 10.20 MB (P = 3), 21.26 MB (P = 6).
TEST(volume_of_the_lu_messages) {
  const int p = check::procs();
  if (p != 3 && p != 6) return;
  const Stats st = run(*body(1000), options(1e-4), rhs(1000, 1)).st;
  CHECK_LE(sum(double(st.c_factor.bytes)), 1.03 * (p == 3 ? 8.891e6 : 19.666e6));
}

// P processes against 1 process; then the counters of the 1 process.
TEST(statistics_do_not_depend_on_the_process_number) {
  constexpr int large = 3000;
  { const Mat m(large, large); }  // memory before build() is not in the peak
  const auto a = body(1000);
  Options o = options(1e-4);
  o.guard = 0.3;
  Stats st[2];
  int i = 0;
  for (MPI_Comm c : {MPI_COMM_WORLD, MPI_COMM_SELF}) {
    Solver s(*a, o, c);
    s.build();
    s.factor();
    st[i++] = s.context().st;
  }
  const auto& [p, q] = st;
  CHECK(q.guarded > 0 && q.fill_added > 0 && q.resampled > 0 && q.min_pivot < 1);
  CHECK(p.guarded == q.guarded && p.fill_added == q.fill_added);
  CHECK(p.resampled == q.resampled && p.root_size == q.root_size);
  CHECK(p.scale == q.scale && p.min_pivot == q.min_pivot && p.root_pivot == q.root_pivot);
  CHECK(sum(double(p.entries)) == double(q.entries) && sum(double(p.updates)) == double(q.updates));
  CHECK(q.b_peak >= std::max(q.b_h2, q.b_factor) && q.b_peak < 16 * large * large);
  for (double t : {q.t_near, q.t_sample, q.t_id, q.t_coup, q.t_recomp, q.t_gram, q.t_pivot, q.t_panel, q.t_update,
                   q.t_level, q.t_root, q.t_factor})
    CHECK(t > 0);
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

TEST(same_bits_for_any_thread_count) {
  if (check::procs() > 1) return;
  const int before = omp_get_max_threads();
  for (const auto& [n, nleaf, large] : {std::array{400, 16, 0}, std::array{2000, 130, 1}}) {
    const auto a = body(n);
    const Mat b = rhs(n, 2);
    Mat x[2], y[2];
    for (int t : {0, 1}) {
      omp_set_num_threads(t ? 5 : 1);
      Solver s(*a, options(1e-4, nleaf));
      s.build();
      y[t] = s.gather(s.apply(s.scatter(b)));
      s.factor();
      x[t] = s.gather(s.solve(s.scatter(b)));
      const auto& act = s.rss().active();
      if (large) CHECK(*std::max_element(act.begin(), act.end()) > 100);  // these boxes split into tasks
    }
    CHECK(rel_diff(x[1], x[0]) == 0 && rel_diff(y[1], y[0]) == 0);
  }
  omp_set_num_threads(before);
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

TEST(user_frees_its_communicator) {
  const auto a = body(n2);
  const Mat b = rhs(n2, 1);
  MPI_Comm c;
  MPI_Comm_dup(MPI_COMM_WORLD, &c);
  Solver s(*a, levels2(1e-4), c);
  MPI_Comm_free(&c);
  s.build();
  s.factor();
  CHECK(rel_diff(s.gather(s.solve(s.scatter(b))), run(*a, levels2(1e-4), b).x) == 0);
}

// A copy or a move breaks the references to the context.  A temporary kernel dies before the solver.
TEST(solver_has_1_place) {
  CHECK(!std::is_copy_constructible_v<Solver> && !std::is_move_constructible_v<Solver>);
  CHECK(!std::is_copy_constructible_v<Context> && !std::is_move_constructible_v<Context>);
  CHECK(!(std::is_constructible_v<Solver, PointKernel, Options>));
  CHECK((std::is_constructible_v<Solver, const PointKernel&, Options>));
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
  const Mat b = rhs(n2, 2), bl = s.scatter(b), xl = s.solve(bl);
  const double r = rel_diff(mul(dense(*a), s.gather(xl)), b);
  CHECK_LE(std::abs(s.sampled_residual(xl, bl, n2) / r - 1), 1e-9);
  CHECK_LE(std::abs(s.sampled_residual(xl, bl, 5000) / r - 1), 1e-9);  // more than N: all rows
  CHECK_LE(std::abs(std::log2(s.sampled_residual(xl, bl, n2 / 4) / r)), 1);
  CHECK_LE(std::abs(s.sampled_residual(Mat(xl.rows(), 2), bl, 100) - 1), 1e-14);
}

TEST(errors) {
  const auto a = body(100);
  Solver s(*a, options(1e-4, 100), MPI_COMM_SELF);
  CHECK_THROWS(s.factor(), std::logic_error);  // before build
  s.build();
  CHECK_THROWS(s.solve(rhs(100, 1)), std::logic_error);  // before factor
  // The LU reports a lost near block and a singular matrix on each process.
  Context c(*a, options(1e-4, 100), MPI_COMM_SELF);
  H2 h = build_h2(c);
  build_near(c, h);
  h.near.clear();
  CHECK_THROWS(Rss(c, h), std::logic_error);
  const Short zero(a, -1);
  Solver z(zero, options(1e-4, 100));
  z.build();
  CHECK_THROWS(z.factor(), CollectiveError);
}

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
  const Mat b(hi - lo, 2), more(hi - lo + bad, 2), less(hi - lo - bad, 2), none(bad ? 0 : hi - lo, 2);
  const Mat cols(hi - lo, 2 + bad), full(n2 - bad, 1);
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
  for (const Mat* w : {&more, &less, &none, &cols}) {
    if (w == &cols && check::procs() == 1) continue;  // 3 columns are correct on 1 process
    all("solve", [&] { s.solve(*w); });
    all("apply", [&] { s.apply(*w); });
    all("gather", [&] { s.gather(*w); });
    all("residual x", [&] { s.sampled_residual(*w, b, 10); });
    all("residual b", [&] { s.sampled_residual(b, *w, 10); });
  }
  all("scatter", [&] { s.scatter(full); });
  all("residual columns", [&] { s.sampled_residual(b, Mat(hi - lo, 1), 10); });
  all("residual count", [&] { s.sampled_residual(b, b, 0); });
  Options wrong = o;
  if (bad) wrong.eps = -1;
  all("options", [&] { Solver z(*a, wrong); });
  struct Points : Derived {
    std::vector<double> p;
    Points(KernelPtr g) : Derived(std::move(g)), p(x_) {}
    std::vector<double> points() const override { return p; }
    void block(const std::vector<int>& r, const std::vector<int>& c, Mat& m) const override { g_->block(r, c, m); }
  } k(a);
  if (bad) k.p[7] = std::nan("");
  all("point", [&] { Solver z(k, o); });
  k.p = k.x_;
  if (bad) k.p.resize(3 * n2 + 3);
  all("number of points", [&] { Solver z(k, o); });
  CHECK_LE(rel_diff(s.gather(s.apply(s.scatter(rhs(n2, 1)))), mul(dense(*a), rhs(n2, 1))), 1e-3);  // still usable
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
  CHECK_THROWS(s.apply(rhs(n2, 1)), std::logic_error);
  a.bad = false;
  s.build();
  s.factor();
  CHECK_LE(s.sampled_residual(s.solve(rhs(n2, 1)), rhs(n2, 1), n2), 2e-4);
}

// An entry that is not finite is an error, not a wrong solution.
TEST(entries_that_are_not_finite) {
  const auto g = body(n2);
  const Options o = levels2(1e-4);
  const Tree t = build_tree(g->points(), {o.nleaf, 0});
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

// Not with the address sanitizer, which needs minutes for these meshes: there the Mie case has the RWG kernel.
#if defined(PEAKH2_WITH_PEAKMOM) && !defined(__SANITIZE_ADDRESS__)
TEST(rwg_systems_against_dense_lu) {
  const Result r = check_solve("cfie", *cfie_sphere(5, 2), options(1e-3, 30), 1);
  CHECK(r.lists.top < r.tree.depth);
  double rank = 0, size = 0;
  for (int x = r.tree.first(r.lists.top); x < r.tree.nodes(); x++)
    if (r.ru[x] > 0) rank += r.ru[x], size += r.tree.size(x);  // boxes with a far field
  CHECK_LE(rank / size, 0.8);  // 0.7; at 1 the case is only a dense LU
  if (check::procs() > 1) return;  // the bits do not depend on the processes
  check_solve("efie", RwgKernel(icosphere(5, {1, 1, 1}), 2, 1), options(1e-4, 30), 3);
  check_solve("efie, open plate", RwgKernel(plate(12, 12, 1, 1), 6, 1), options(1e-3, 30), 6);
}
#endif

#ifdef PEAKH2_WITH_PEAKMOM
namespace {
// Far-field amplitudes {S1, S2}(cos t) of a PEC sphere with size parameter z, time factor exp(-i w t).
// a_n = psi_n'/xi_n', b_n = psi_n/xi_n;  psi_n = z j_n, xi_n = z h_n^(1) (Bohren, Huffman: m -> infinity).
std::array<cplx, 2> mie(double z, double c) {
  const auto psi = [&](int n) { return z * std::sph_bessel(n, z); };
  const auto xi = [&](int n) { return cplx(psi(n), z * std::sph_neumann(n, z)); };
  cplx s1 = 0, s2 = 0;
  double p0 = 0, p1 = 1;  // pi_(n-1), pi_n
  for (int n = 1; n < z + 15; n++) {
    const cplx a = (psi(n - 1) - n / z * psi(n)) / (xi(n - 1) - n / z * xi(n)), b = psi(n) / xi(n);
    const double t = n * c * p1 - (n + 1) * p0, w = (2 * n + 1.0) / (n * (n + 1.0));
    s1 += w * (a * p1 + b * t);
    s2 += w * (a * t + b * p1);
    p0 = std::exchange(p1, ((2 * n + 1) * c * p1 - (n + 1) * p0) / n);
  }
  return {s1, s2};
}
// Relative error of the complex far field on the 2 principal cuts: E = x exp(i k z), unit sphere, 13 angles.
double mie_error(int q, double k) {
  const RwgKernel a(icosphere(q, {1, 1, 1}), k, 0.5);
  const Mat x = run(a, options(1e-5, 16), a.plane_wave({1, 0, 0}, {0, 0, 1})).x;
  const cplx f(0, k * 376.730313668 / (4 * std::numbers::pi));  // i k eta / (4 pi)
  double e = 0, s = 0;
  for (int i = 0; i <= 12; i++) {
    const double t = std::numbers::pi * i / 12, ct = std::cos(t), st = std::sin(t);
    const auto [s1, s2] = mie(k, ct);
    const cplx et = cplx(0, 1 / k) * s2, ep = cplx(0, -1 / k) * s1;  // E_theta at phi = 0, E_phi at phi = 90 deg
    e += std::norm(f * a.far_moment(x, {ct, 0, -st}, {st, 0, ct}) - et);
    e += std::norm(f * a.far_moment(x, {-1, 0, 0}, {0, st, ct}) - ep);
    s += std::norm(et) + std::norm(ep);
  }
  return std::sqrt(e / s);
}
}  // namespace

// The error of the inscribed flat mesh is O(h^2), h ~ 1 / divisions.
TEST(cfie_sphere_against_the_mie_series) {
  const double e2 = mie_error(2, 2), e4 = mie_error(4, 2);
  CHECK_LE(e2, 0.17);
  CHECK_LE(e4, 0.043);
  CHECK_LE(std::abs(std::log2(e2 / e4) - 2), 0.15);
}
#endif
