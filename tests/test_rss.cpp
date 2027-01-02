// RS-S LU: error against dense LU and against the Mie series.
#include <omp.h>

#include <algorithm>
#include <array>
#include <set>

#include "../bench/mie.hpp"
#include "solver_ref.hpp"

using namespace ref;

namespace {
Mat reference(const Kernel& a) { return dense_solve(dense(a), rhs(a.size(), 2)); }
// Solution error against dense LU <= factor * eps.  ref: reference(a), for more than 1 run with the same matrix.
template <Precision T = double>
Result check_solve(const std::string& name, const Kernel& a, const Options& o, double factor, const Mat& ref = {}) {
  Result r = run<T>(a, o, rhs(a.size(), 2));
  within(name, rel_diff(r.x, ref.empty() ? reference(a) : ref), factor * o.eps);
  return r;
}
// The LU of an H2 matrix with a fault must throw an Error with this text.
template <class Error>
void check_fault(const Kernel& a, const Options& o, const std::function<void(H2<double>&)>& plant,
                 const std::string& want) {
  Context c(a, o, MPI_COMM_SELF);
  H2 h = with_full_bases(build_h2<double>(c));
  build_near(c, h);
  plant(h);
  std::string text = "no error";
  try {
    Rss<double>(c, h);
  } catch (const Error& e) {
    text = e.what();
  }
  if (text != want) check::fail(want.c_str(), 0, text);
}
// Fault: block (x, y) is lost.
void check_lost(Kind kind, const std::string& name, int x, int y, const Kernel& a, const Options& o) {
  const auto lose = [&](H2<double>& h) { CHECK((kind == Kind::Near ? h.near : h.coup).erase(key(kind, x, y)) == 1); };
  check_fault<std::logic_error>(
      a, o, lose, "block " + name + " (" + std::to_string(x) + ", " + std::to_string(y) + ") is missing");
}
// Error of the LU alone: tolerance eps for the H2 matrix, lu for the LU; reference: dense LU of the H2 matrix.
double lu_error(const Kernel& a, double eps, double lu) {
  Solver s(a, options(eps));
  s.build();
  const Mat h = s.gather(s.apply(s.scatter(Mat::identity(a.size())))), b = rhs(a.size(), 1);
  Options& o = const_cast<Context&>(s.context()).opt;
  o.eps = lu, o.lu_factor = 1;
  s.factor();
  return rel_diff(s.gather(s.solve(s.scatter(b))), dense_solve(h, b));
}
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
  for (const Case& c : {Case{"second kind, eta 1", s2, 1e-4, 1, 0.15}, Case{"second kind, eta 3", s2, 1e-6, 3, 0.5},
                        Case{"first kind, eta 1", s1, 1e-4, 1, 0.9}, Case{"first kind, eta 3", s1, 1e-6, 3, 5},
                        Case{"plates, second kind", plates(1152), 1e-5, 2, 0.3},
                        Case{"plates, first kind", plates(1152, true), 1e-5, 2, 4}}) {
    const Mat& ref = c.a == s2 ? x2 : c.a == s1 ? x1 : none;
    const Result r = check_solve(c.name, *c.a, options(c.eps, 32, c.eta), c.factor, ref);
    if (r.lists.top >= r.tree.depth) check::fail(c.name, 0, "the case has only 1 level");
    CHECK(r.st.weak_pivots == 0 && r.st.fill_added > 0);
    CHECK(r.st.root_size < r.tree.n / 2);
  }
}

// 3 points per wavelength and the default sample.
TEST(two_plates_at_a_high_wave_number) {
  check_solve("k 40", PointKernel(two_plates(1152, 0.3), 40), options(1e-6, 50), 1);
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
  for (double v : {1e-14, 1e-6, 0.0}) check_solve("diagonal " + sci(v), Spoiled(g, 7, 7, v), options(1e-4), 0.4);
}

// Leaves of the second field only have a diagonal block of size q; the large entries are in other near blocks.
// The pivot ratio must see the matrix scale: with the size of the block alone 190 eps and more for q = 1e-14, and the
// root has 390 DoFs or more.
TEST(tiny_diagonal_blocks) {
  for (double q : {1e-14, 1e-8}) {
    const auto a = two_fields(700, q);
    const Mat ref = reference(*a);
    for (const auto& [scaled, guard] : {std::pair{false, 2e-5}, {true, 2e-5}, {false, 1e-8}}) {
      if (guard < 2e-5 && q != 1e-14) continue;
      Options o = options(1e-4, 10, 0.3);
      o.equilibrate = scaled, o.guard = guard;
      const std::string name = "q " + sci(q) + ", guard " + sci(guard) + (scaled ? ", scaled" : "");
      const Result r = check_solve(name, *a, o, 0.05, ref);
      CHECK_LE(r.st.root_size, 150);
      std::vector<int> leaf(r.tree.n);
      for (int x = r.tree.first(r.tree.depth); x < r.tree.nodes(); x++)
        for (int k = r.tree.beg[x]; k < r.tree.end[x]; k++) leaf[r.tree.perm[k]] = x;
      for (int i = 0; i < 700; i++) CHECK(r.lists.is_near(leaf[i], leaf[i + 700]));  // the scale sees near blocks only
    }
  }
}

// All leaf diagonal blocks are q (I + G), the block of each leaf with its sibling is I + G: condition number 1.5.
// With s from the diagonal blocks only, s is 1e-15 and the guard accepts pivots of rounding size: 1.2e5 eps.
TEST(all_diagonal_blocks_are_tiny) {
  const auto pts = body(512)->points();
  const Options o = options(1e-4);
  const Tree t = build_tree(pts, o.nleaf, o.gap);
  std::vector<int> leaf(t.n), twin(t.n);
  for (int x = t.first(t.depth); x < t.nodes(); x++) {
    CHECK(t.size(x) == o.nleaf);
    for (int k = 0; k < o.nleaf; k++) {
      const int i = t.perm[t.beg[x] + k];
      leaf[i] = x, twin[i] = t.perm[t.beg[x ^ 1] + k];
    }
  }
  const double w = 2 * std::numbers::pi / t.n;
  const Formula a(pts, [&](int i, int j, double r) {
    const cplx g = std::polar(w / (4 * std::numbers::pi * std::sqrt(r * r + w)), 5 * r);
    return (leaf[i] == leaf[j] ? 1e-14 : 1) * (double(j == twin[i]) + g);
  });
  CHECK_LE(check_solve("siblings", a, o, 0.04).st.root_size, 150);
  CHECK_LE(check_solve<float>("siblings, single", a, o, 0.04).st.root_size, 150);
}

// Without D the scale s is that of the matrix.  With s = 1 all pivots are weak, and the root is the whole matrix.
TEST(small_matrix_without_scaling) {
  const auto g = body(1000);
  const double w = 2 * std::numbers::pi / g->size();
  const Formula a(g->points(), [=](int i, int j, double r) {
    return 1e-6 * (double(i == j) + std::polar(w / (4 * std::numbers::pi * std::sqrt(r * r + w)), 5 * r));
  });
  Options o = options(1e-4);
  o.equilibrate = false;
  CHECK_LE(check_solve("1e-6 (I + G)", a, o, 0.04).st.root_size, 100);
}

// N = 800: the smallest eigenvalues of the fill Grams are noise of both signs.  With lambda in place of |lambda|:
// 67 eps at 1e-12 (threshold), 0.3 eps at 2e-10 (order).  Correct: at most 0.07 eps.
TEST(small_tolerances_are_reached) {
  const auto a = body(800, 5, true);
  const Mat ref = reference(*a);
  for (double eps : {1e-9, 2e-10, 3e-11, 1e-12})
    check_solve("first kind, eps " + sci(eps), *a, options(eps), 0.15, ref);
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
    CHECK(r.st.weak_pivots > 0);
    CHECK(r.st.min_pivot >= o.guard);
    CHECK(r.st.root_size <= root);
  }
}

// The LU has the tolerance eps / lu_factor at each place, and lu_factor is 10.  (eq:lutol)
TEST(lu_tolerance_is_a_tenth_of_eps) {
  const auto a = body(n2);
  const auto solve = [&](double eps, double factor) {
    Solver s(*a, options(1e-3));
    s.build();
    Options& o = const_cast<Context&>(s.context()).opt;
    o.eps = eps, o.lu_factor = factor;
    s.factor();
    return s.gather(s.solve(s.scatter(rhs(n2, 1))));
  };
  const Mat x = solve(1e-3, Options().lu_factor);
  CHECK(rel_diff(x, solve(1e-4, 1)) == 0);
  CHECK(rel_diff(x, solve(1e-3, 1)) > 1e-4);
}

// Fill threshold far below the H2 error: the LU must solve the H2 system itself.
// Measured on 3 CPU types: at most 3e-12.  Without |lambda| in the extension: at least 8e-11.
TEST(lu_without_truncation_solves_the_h2_system) {
  for (bool first : {false, true}) within("solve", lu_error(*body(1000, 5, first), 1e-2, 1e-12), 3e-11);
}

// Fill threshold tau far above the H2 error: the fill that the LU drops gives 0.6 tau.  If the Grams omit blocks up
// to 20 tau in place of tau / 20: 2.3 and 1.8 tau.  (eq:fillgram, eq:dropped)
TEST(dropped_fill_is_below_the_tolerance) {
  within("ellipsoid", lu_error(*body(1000, 5, true), 1e-6, 1e-3), 1e-3);
  within("plates", lu_error(*plates(1152, true), 1e-8, 1e-5), 1e-5);
}

// A Gram of the fill in single adds 509 directions, not 476: its noise is above tau^2.  Solver<float> does not permit
// this eps, but the LU shows the fault best here.  (sec:extension)
TEST(fill_grams_are_in_double) {
  const auto a = body(1000, 5, true);
  const auto added = [&]<Precision T>(H2<T> h) {
    Context c(*a, options(1e-5), MPI_COMM_SELF);
    h = build_h2<T>(c);
    recompress(c, h);
    build_near(c, h);
    factorise(c, h);
    return c.st.fill_added;
  };
  CHECK_LE(added(H2<float>()), added(H2<double>()) + 3);
}

TEST(skeletons_hold_the_h2_bases_and_the_fill) {
  const auto a = body(n2);
  const Result r = run(*a, levels2(1e-4), rhs(n2, 1));
  CHECK(r.tree.depth == 4 && r.lists.top == 3);
  int more = 0;
  for (int x = r.tree.first(r.lists.top); x < r.tree.nodes(); x++) {
    CHECK(r.kept[x] >= std::max(r.rank[kRow][x], r.rank[kCol][x]));
    more += r.kept[x] > std::max(r.rank[kRow][x], r.rank[kCol][x]);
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
  check_solve("gap split", *body(400), o, 0.5);
}

// Only block of a matrix without levels, leaf, near block, coupling block of each level.
TEST(a_lost_block_is_an_error_with_its_name) {
  const auto a = body(100), a2 = body(n2);
  check_lost(Kind::Near, "Near", 1, 1, *a, options(1e-4, 100));
  const Options o = levels2(1e-4);
  const Context c(*a2, o, MPI_COMM_SELF);
  const Lists& l = c.lists;
  const int x = c.tree.first(c.tree.depth), y = l.near[x].back();
  CHECK(x != y && l.top < c.tree.depth);
  check_lost(Kind::Near, "Near", x, x, *a2, o);
  check_lost(Kind::Near, "Near", x, y, *a2, o);
  for (int i = x; i >= c.tree.first(l.top); i >>= 1) check_lost(Kind::Coup, "Coup", i, l.far[i].at(0), *a2, o);
}

// A fault that build() cannot see: the error of the LU names the box.
TEST(a_block_that_is_not_finite_is_an_error_with_its_box) {
  const auto a = body(n2);
  const Options o = levels2(1e-4);
  const Context c(*a, o, MPI_COMM_SELF);
  const int x = c.tree.first(c.tree.depth);
  check_fault<std::runtime_error>(*a, o, [&](H2<double>& h) { at(h.near, key(Kind::Near, x, x))(0, 0) = std::nan(""); },
                                  "RS-S: entries of box " + std::to_string(x) + " are not finite");
}

TEST(lu_with_more_processes_than_boxes) {
  const Result r = check_solve("4 leaves", *needle(128), options(1e-6), 2);
  CHECK(r.tree.depth == 2 && r.lists.top == 2);
  // Processes without a box report the missing H2 matrix too.
  const auto a = needle(128);
  Solver s(*a, options(1e-6));
  CHECK_THROWS(s.factor(), std::logic_error);
  s.build();
  s.factor();
  CHECK_THROWS(s.factor(), std::logic_error);
}

TEST(lu_with_far_blocks_of_rank_0) {
  const auto g = body(1000);
  const Options o = options(1e-4);
  const std::vector<double> half = lower_half(*g, o), one(1000, 1.0);
  check_solve("no rows", Masked(g, half, one), o, 0.25);
  check_solve("no columns", Masked(g, one, half), o, 0.25);
  const Result r = check_solve("no far block", Short(g, 0.15), o, 0.05);
  CHECK(*std::max_element(r.rank[kRow].begin(), r.rank[kRow].end()) == 0);
}

TEST(guard_keeps_the_pivots_and_the_error) {
  const auto a = body(n2);
  Options o = levels2(1e-4);
  o.guard = 0.3;  // some boxes need the common space, some keep all DoFs
  const Result r = check_solve("guard 0.3", *a, o, 0.3);
  CHECK(r.st.weak_pivots > 0);
  CHECK(r.st.min_pivot >= 0.3);
  CHECK(r.st.root_size < n2);
  o.guard = 1;  // no pivot passes: the root is the whole matrix
  const Result all = check_solve("guard 1", *a, o, 0.3);
  CHECK(all.st.root_size == n2 && all.st.updates == 0);
}

// The rows of 2 sibling leaves change places: both diagonal blocks are almost 0, the matrix is regular.
// The far field has a small number of entries: take the full sample.
TEST(singular_leaf_blocks) {
  const auto g = body(1000);
  Options o = options(1e-4);
  o.sample = 100;
  const Tree t = build_tree(g->points(), o.nleaf, o.gap);
  std::vector<int> p = range(0, 1000);
  const int x = t.first(t.depth) + 4;
  CHECK(t.size(x) <= t.size(x + 1));
  for (int i = 0; i < t.size(x); i++) std::swap(p[t.perm[t.beg[x] + i]], p[t.perm[t.beg[x + 1] + i]]);
  const Result r = check_solve("swap", Permuted(std::make_shared<Short>(g, 0.15), p), o, 0.05);
  CHECK(r.st.weak_pivots >= 2);
  for (int y : {x, x + 1}) CHECK(r.kept[y] < t.size(y));  // the remedy keeps the elimination of the other directions
}

TEST(screen_drops_updates_and_keeps_the_error) {
  const auto a = body(1000);
  const Mat ref = reference(*a);
  Options o = options(1e-5);
  const Result on = check_solve("screen 20", *a, o, 0.4, ref);
  o.screen = 0;
  const Result off = check_solve("screen off", *a, o, 0.4, ref);
  CHECK(sum(double(off.st.skipped)) == 0);
  CHECK(sum(double(on.st.skipped)) > 0.1 * sum(double(off.st.updates)));
  CHECK(sum(double(on.st.updates + on.st.skipped)) == sum(double(off.st.updates)));
  CHECK_LE(rel_diff(on.x, off.x) / o.eps, 0.004);  // 0.0014; a screen at tau (not tau / 20) gives 0.04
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
  const auto& tr = s.rss().factors().trace;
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

// A fill block has its full size until its first box is eliminated, so its products wait for this box.  Peak of a
// process / mean bytes of the factors, P = 1, 3, 6: 1.09 to 1.12, 1.41, 1.52; else 1.25, 1.51, 1.64.
TEST(memory_of_the_fill) {
  const int p = check::procs();
  const PointKernel a(ellipsoid(4000, {1, 0.6, 0.35}), 5);
  Solver s(a, options(1e-4, 64));
  s.build();
  const auto base = mem::current() - s.context().st.b_h2;
  mem::reset_peak();
  s.factor();
  CHECK_LE(double(mem::peak() - base) * p / sum(double(s.context().st.b_factor)), p == 1 ? 1.18 : p == 3 ? 1.46 : 1.58);
}

// Plates: large couplings.  The blocks and bases of the H2 matrix move into the factors.
// P = 1 (t 1 to 4), 3, 6: 1.15, 1.28, 1.45.  If a process keeps the panels of all rounds: 1.70, 2.18 for P = 3, 6.
// 1 process with t threads has at most t open boxes.  An open box needs at most 0.1 beside the LU (t = 1: 0.09).
TEST(memory_of_the_factorisation) {
  const int p = check::procs();
  const double open = 0.1 * omp_get_max_threads();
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
      CHECK_LE(double(mem::peak() - base - h2) / double(lu), p == 1 ? 1.1 + open : p == 3 ? 1.32 : 1.5);
    }
  }
  if (p > 1) return;
  // Large fill: the terms of the Grams are free before the pivots.  If not, t = 1 gives 1.104 in place of 1.085.  Only
  // t = 1 finds this fault: with more threads the order of the boxes changes the peak more.
  const auto n = needle(2000);
  Solver s(*n, options(1e-8, 16));
  s.build();
  const auto base = mem::current() - s.context().st.b_h2;
  mem::reset_peak();
  s.factor();
  CHECK_LE(double(mem::peak() - base) / double(s.context().st.b_factor), 1 + open);
}

// A process handles only the boxes with a near or ring partner here.
TEST(rounds_have_only_the_boxes_that_touch_the_process) {
  const auto a = needle(1000);
  Context c(*a, options(1e-4), MPI_COMM_WORLD);
  H2 h = with_full_bases(build_h2<double>(c));
  build_near(c, h);
  const Factors<double> f = factorise(c, h);
  std::size_t boxes = 0;
  for (const auto& colour : f.levels.front().colours) boxes += colour.size();
  CHECK_LE(double(boxes) / c.tree.count(c.tree.depth), check::procs() > 1 ? 0.6 : 1);  // 0.31 to 0.59
}

// Only packed Grams, records and panels travel.  With full Grams: 12.11 MB (P = 3), 24.32 MB (P = 6).
// A Gram below tau / 20 travels as an empty block.  With the limit tau: 9.28, 20.94 MB.  (eq:fillgram)
TEST(volume_of_the_lu_messages) {
  const int p = check::procs();
  if (p != 3 && p != 6) return;
  const Stats st = run(*body(1000), options(1e-4), rhs(1000, 1)).st;
  const double bytes = sum(double(st.c_factor.bytes)), want = p == 3 ? 10.14e6 : 21.94e6;
  CHECK_LE(bytes, 1.03 * want);
  CHECK_LE(0.97 * want, bytes);
}

// P processes against 1 process; then the counters of the 1 process.
TEST(statistics_do_not_depend_on_the_process_number) {
  constexpr int large = 3000;
  { const Mat m(large, large); }  // memory before build() is not in the peak
  const auto a = body(1000);
  Options o = options(1e-4);
  o.guard = 0.3, o.sample = 0.5;  // some boxes have weak pivots, and some samples are too small
  Stats st[2];
  double scale[2];
  int i = 0;
  for (MPI_Comm c : {MPI_COMM_WORLD, MPI_COMM_SELF}) {
    Solver s(*a, o, c);
    s.build();
    s.factor();
    scale[i] = s.context().scale;
    st[i++] = s.context().st;
  }
  const auto& [p, q] = st;
  CHECK(q.weak_pivots > 0 && q.fill_added > 0 && q.resampled > 0 && q.min_pivot < 1);
  CHECK(p.weak_pivots == q.weak_pivots && p.fill_added == q.fill_added);
  CHECK(p.resampled == q.resampled && p.root_size == q.root_size);
  CHECK(scale[0] == scale[1] && p.min_pivot == q.min_pivot);
  CHECK(sum(double(p.entries)) == double(q.entries) && sum(double(p.updates)) == double(q.updates));
  CHECK(q.b_peak >= std::max(q.b_h2, q.b_factor) && q.b_peak < 16 * large * large);
  for (double t : {q.t_near, q.t_sample, q.t_id, q.t_coup, q.t_recomp, q.t_gram, q.t_pivot, q.t_panel, q.t_update,
                   q.t_level, q.t_root, q.t_factor})
    CHECK(t > 0);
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
      const auto& act = s.rss().factors().active;
      if (large) CHECK(*std::max_element(act.begin(), act.end()) > 100);  // these boxes split into tasks
    }
    CHECK(rel_diff(x[1], x[0]) == 0 && rel_diff(y[1], y[0]) == 0);
  }
  omp_set_num_threads(before);
}

// Not with the address sanitizer, which needs minutes for these meshes: there the Mie case has the RWG kernel.
#if defined(PEAKH2_WITH_PEAKMOM) && !defined(__SANITIZE_ADDRESS__)
TEST(rwg_systems_against_dense_lu) {
  const Result r = check_solve("cfie", *cfie_sphere(5, 2), options(1e-3, 30), 0.15);
  CHECK(r.lists.top < r.tree.depth);
  double rank = 0, size = 0;
  for (int x = r.tree.first(r.lists.top); x < r.tree.nodes(); x++)
    if (r.rank[kRow][x] > 0) rank += r.rank[kRow][x], size += r.tree.size(x);  // boxes with a far field
  CHECK_LE(rank / size, 0.8);  // 0.7; at 1 the case is only a dense LU
  if (check::procs() > 1) return;  // the bits do not depend on the processes
  check_solve("efie", RwgKernel(icosphere(5, {1, 1, 1}), 2, 1), options(1e-4, 30), 0.8);
  check_solve<float>("efie, single", RwgKernel(icosphere(5, {1, 1, 1}), 2, 1), options(1e-4, 30), 0.8);
  check_solve("efie, open plate", RwgKernel(plate(12, 12, 1, 1), 6, 1), options(1e-3, 30), 1.5);
}
#endif

#ifdef PEAKH2_WITH_PEAKMOM
namespace {
// Relative error of the far field of the sphere with 20 q^2 triangles.
double mie_error(int q, double k) {
  const RwgKernel a(icosphere(q, {1, 1, 1}), k, 0.5);
  return bench::mie_error(a, run(a, options(1e-5, 16), a.plane_wave({1, 0, 0}, {0, 0, 1})).x, k);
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
