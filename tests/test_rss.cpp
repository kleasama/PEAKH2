// RS-S LU and the solver facade: error against dense LU and against the Mie series.
#include <algorithm>
#include <array>
#include <numbers>
#include <set>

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
// Solution error against dense LU <= factor * eps.
Result check_solve(const std::string& name, const Kernel& a, const Options& o, double factor) {
  const Mat b = rhs(a.size(), 2);
  Result r = run(a, o, b);
  within(name, diff(r.x, dense_solve(dense(a), b)), factor * o.eps);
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
  for (const Case& c : {Case{"second kind, eta 1", s2, 1e-4, 1, 2}, Case{"second kind, eta 3", s2, 1e-6, 3, 2},
                        Case{"first kind, eta 1", s1, 1e-4, 1, 8}, Case{"first kind, eta 3", s1, 1e-6, 3, 8},
                        Case{"plates, second kind", plates(1152), 1e-5, 2, 2},
                        Case{"plates, first kind", plates(1152, true), 1e-5, 2, 8}}) {
    const Result r = check_solve(c.name, *c.a, options(c.eps, 32, c.eta), c.factor);
    if (r.lists.top >= r.tree.depth) check::fail(c.name, 0, "the case has only 1 level");
    CHECK(r.st.guarded == 0 && r.st.fill_added > 0);
    CHECK(r.st.root_size < r.tree.n / 2);
  }
}

// Fill threshold far below the H2 error: the LU must solve the H2 system itself.
// The floor is sqrt(1e-16) because the fill energy comes from Gram matrices.
TEST(lu_without_truncation_solves_the_h2_system) {
  for (bool first : {false, true}) {
    const auto a = body(1000, 5, first);
    Solver s(*a, options(1e-2));
    s.build();
    const Mat h = h2_dense(s), b = rhs(1000, 1);
    s.context().opt.eps = 1e-12;
    s.factor();
    within("solve", diff(s.gather(s.solve(s.scatter(b))), dense_solve(h, b)), 1e-7);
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

TEST(more_processes_than_boxes) {
  const Result r = check_solve("4 leaves", *needle(128), options(1e-6), 5);
  CHECK(r.tree.depth == 2 && r.lists.top == 2);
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

TEST(screen_drops_updates_and_keeps_the_error) {
  const auto a = body(1000);
  Options o = options(1e-5);
  const Result on = check_solve("screen 200", *a, o, 2);
  o.screen = 0;
  const Result off = check_solve("screen off", *a, o, 2);
  CHECK(sum(double(off.st.skipped)) == 0);
  CHECK(sum(double(on.st.skipped)) > 0.1 * sum(double(off.st.updates)));
  CHECK(sum(double(on.st.updates + on.st.skipped)) == sum(double(off.st.updates)));
  CHECK_LE(diff(on.x, off.x) / o.eps, 0.01);  // a screen at tau (not tau / 200) gives 0.3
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
      CHECK(diff(s.gather(s.apply(bl)), s.gather(y)) == 0);
      s.factor();
      CHECK(diff(s.gather(s.solve(bl)), s.gather(x[1])) == 0);
    } else {
      CHECK_THROWS(s.apply(bl), std::logic_error);
      CHECK_THROWS(s.factor(), std::logic_error);
    }
  }
  CHECK(x[0].rows() == x[1].rows() && (x[0].empty() || diff(x[0], x[1]) == 0));
}

TEST(right_hand_sides_are_independent) {
  const auto a = body(n2);
  Solver s(*a, levels2(1e-4));
  s.build();
  s.factor();
  const Mat b = rhs(n2, 5), x = s.gather(s.solve(s.scatter(b)));
  CHECK(x.cols() == 5);
  for (int j = 0; j < 5; j++)
    CHECK_LE(diff(s.gather(s.solve(s.scatter(b.block(0, j, n2, 1)))), x.block(0, j, n2, 1)), 1e-12);
  CHECK(s.gather(s.solve(s.scatter(Mat(n2, 2)))).norm() == 0);
}

TEST(sampled_residual_is_the_residual) {
  const auto a = body(n2);
  Solver s(*a, levels2(1e-3));
  s.build();
  s.factor();
  const Mat b = rhs(n2, 2), bl = s.scatter(b), xl = s.solve(bl);
  const double r = minus(mul(dense(*a), s.gather(xl)), b).norm() / b.norm();
  CHECK_LE(std::abs(s.sampled_residual(xl, bl, n2) / r - 1), 1e-9);
  CHECK_LE(std::abs(s.sampled_residual(xl, bl, 5000) / r - 1), 1e-9);  // more than N: all rows
  CHECK_LE(std::abs(std::log2(s.sampled_residual(xl, bl, n2 / 4) / r)), 1);
  CHECK_LE(std::abs(s.sampled_residual(Mat(xl.rows(), 2), bl, 100) - 1), 1e-14);
}

TEST(errors) {
  const auto a = body(100);
  CHECK_THROWS(Solver(*a, options(-1)), std::invalid_argument);
  CHECK_THROWS(Solver(*a, options(1e-4, 0)), std::invalid_argument);
  CHECK_THROWS(Solver(*a, options(1e-4, 32, 0)), std::invalid_argument);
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
  CHECK_THROWS(z.factor(), std::runtime_error);
}

#ifdef PEAKH2_WITH_PEAKMOM
TEST(rwg_cfie_against_dense_lu) {
  const Result r = check_solve("cfie", *cfie_sphere(3, 2), options(1e-4, 16), 2);
  CHECK(r.lists.top < r.tree.depth);
}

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
