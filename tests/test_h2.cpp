// H2 build, recompression and product, block by block against the dense matrix.
#include <omp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <set>
#include <tuple>
#include <unordered_set>

#include "sample.hpp"
#include "solver_ref.hpp"

using namespace ref;

namespace {
H2<double> build_blocks(Context& c) {
  c.memory = c.a.with_memory();
  H2 h = build_h2<double>(c);
  build_near(c, h);
  c.memory.reset();
  return h;
}
// The H2 matrix as a dense matrix in tree order (product with the identity).
Mat as_dense(Context& c, const H2<double>& h) {
  const auto [a, b] = c.local_range();
  const int n = int(c.tree.n);
  Mat e(b - a, n), f(n, n);
  for (int i = a; i < b; i++) e(i - a, i) = 1.0;
  f.set(a, 0, h2_apply(c, h, e));
  sum(f);
  return f;
}
// D A D in tree order: the matrix that the solver works on.
Mat tree_order(const Context& c, const Mat& a) {
  const auto& p = c.tree.perm;
  Mat t(a.rows(), a.cols());
  for (int j = 0; j < a.cols(); j++)
    for (int i = 0; i < a.rows(); i++) t(i, j) = c.d[i] * a(p[i], p[j]) * c.d[j];
  return t;
}
std::vector<int> leaf_of(const Tree& t) {
  std::vector<int> v(std::size_t(t.n));
  for (int x = t.first(t.depth); x < t.nodes(); x++) std::fill(v.begin() + t.beg[x], v.begin() + t.end[x], x);
  return v;
}
// Relative errors of the near part and of the far part (a: dense matrix in tree order).
struct Error {
  double near, far;
};
Error error(Context& c, const H2<double>& h, const Mat& a) {
  const Mat b = as_dense(c, h);
  const auto leaf = leaf_of(c.tree);
  double d[2] = {0, 0}, s[2] = {0, 0};
  for (int j = 0; j < a.cols(); j++)
    for (int i = 0; i < a.rows(); i++) {
      const int near = c.lists.is_near(leaf[i], leaf[j]);
      d[near] += std::norm(a(i, j) - b(i, j));
      s[near] += std::norm(a(i, j));
    }
  return {std::sqrt(d[1] / s[1]), s[0] > 0 ? std::sqrt(d[0] / s[0]) : std::sqrt(d[0])};
}
// |A - H| / |A| of the whole matrix A = D A D, 2-norms.
double whole_error(const Kernel& a, const Options& o) {
  Context c(a, o, MPI_COMM_WORLD);
  H2 h = build_blocks(c);
  recompress(c, h);
  const Mat d = tree_order(c, dense(a));
  Mat e = as_dense(c, h);
  for (std::int64_t i = 0; i < e.size(); i++) e.data()[i] -= d.data()[i];
  return norm2(e) / norm2(d);
}
int total(const std::vector<int>& v) { return std::accumulate(v.begin(), v.end(), 0); }
double bytes(const H2<double>& h) { return sum(double(h.bytes())); }

// Largest deviation of the stored bases and transfers from orthonormal columns; the shapes follow the ranks.
double nested_defect(const Context& c, const H2<double>& h) {
  const Tree& t = c.tree;
  double e = 0;
  for (int l = c.lists.top; l <= t.depth; l++)
    for (int x : c.homes(l))
      for (int s : {0, 1}) {
        const Mat& u = h.basis[s][x];
        const auto& r = h.rank[s];
        CHECK(u.cols() == r[x]);
        CHECK(u.rows() == (l == t.depth ? t.size(x) : r[2 * x] + r[2 * x + 1]));
        e = std::max(e, abs_diff(mul(u, u, 'C'), Mat::identity(u.cols())));
      }
  return e;
}
Stats check_product(const std::string& name, const Kernel& a, const Options& o, double factor) {
  Context c(a, o, MPI_COMM_WORLD);
  H2 h = build_blocks(c);
  recompress(c, h);
  if (c.lists.top >= c.tree.depth) check::fail(name.c_str(), 0, "the case has only 1 far level");
  const Error e = error(c, h, tree_order(c, dense(a)));
  within(name + ", near", e.near, 1e-15);
  within(name + ", far", e.far, factor * o.eps);
  within(name + ", bases", nested_defect(c, h), 1e-12);
  return c.st;
}
}  // namespace

TEST(product_follows_the_tolerance) {
  for (double eps : {1e-3, 1e-5, 1e-7, 1e-9, 1e-10}) check_product("second kind", *body(1000), options(eps), 3);
  check_product("first kind", *body(1000, 5, true), options(1e-4), 3);
  check_product("eta 1", *body(1000), options(1e-4, 32, 1), 3);
  check_product("eta 3", *body(1000), options(1e-4, 32, 3), 3);
}

TEST(product_of_two_plates) {
  Options o = options(1e-4);
  for (double gap : {0.0, 0.05}) {
    o.gap = gap;
    check_product("gap " + sci(gap), *plates(1152), o, 4);
  }
}

// Not with the address sanitizer, which needs minutes for these meshes: there test_rss has the RWG kernel.
#if defined(PEAKH2_WITH_PEAKMOM) && !defined(__SANITIZE_ADDRESS__)
// The leaves compress too: sum of ranks / sum of sizes 0.83.  More processes: LU of the same matrix in test_rss.
TEST(product_of_the_rwg_cfie) {
  if (check::procs() > 1) return;
  check_product("cfie", *cfie_sphere(5, 2), options(1e-3, 30), 2);
}
// Large and small boxes at 1 level.  With the smaller diameter in the admissibility: 78 eps.
// Only with 1 process and 1 thread: 5 s, and the bits do not depend on them.
TEST(product_of_2_spheres_of_different_size) {
  if (check::procs() > 1 || omp_get_max_threads() > 1) return;
  check_product("cfie", *cfie_2_spheres(4, 3), options(1e-4, 32), 3);
}
namespace {
// EFIE on a plate with nx x ny squares, x -> f(x), y -> g(y): long thin triangles.
template <class F, class G>
RwgKernel thin_triangles(int nx, int ny, const F& f, const G& g) {
  Mesh m = plate(nx, ny, 1, 1);
  for (std::size_t i = 0; i < m.v.size(); i += 3) m.v[i] = f(m.v[i]), m.v[i + 1] = g(m.v[i + 1]);
  return RwgKernel(m, 3, 1);
}
double cube(double x) { return x * x * x; }
}  // namespace
// If the sample has the columns nearest to a box, the test does not see the fault: 790 eps.
// Only with 3 processes: 20 s on 1 core, and the bits do not depend on P.
TEST(product_on_a_plate_with_thin_triangles) {
  if (check::procs() != 3) return;
  const auto a = thin_triangles(16, 19, cube, [](double y) { return 0.8 * std::pow(y, 2.5); });
  within("efie", whole_error(a, options(1e-5, 50, 3)), 1e-5);
}
// The boxes nearest to a leaf can be in the far list of an ancestor.  Near columns from the own list only: 36 eps.
// Only with 3 processes, as above.
TEST(test_columns_from_the_lists_of_the_ancestors) {
  if (check::procs() != 3) return;
  within("efie", whole_error(thin_triangles(15, 15, cube, cube), options(1e-3, 20)), 1e-3);
}
// A far box with a near column needs a second test column: without it 2.1 and 1.2 eps.  Only with 3
// processes, as above.
TEST(test_column_also_in_a_box_with_a_near_column) {
  if (check::procs() != 3) return;
  const auto one_side = thin_triangles(15, 15, [](double x) { return x * x * x * x; }, [](double y) { return y; });
  within("efie, one side", whole_error(one_side, options(1e-3, 20)), 1e-3);
  const auto both_ends = [](double y) { return 0.4 * (y < 0.5 ? cube(2 * y) : 2 - cube(2 - 2 * y)); };
  within("efie", whole_error(thin_triangles(16, 17, cube, both_ends), options(1e-3, 20, 3)), 1e-3);
}
#endif

namespace {
// Second kind on a unit sphere with n points and on a sphere with the radius r, the centre c and m points.
Formula two_spheres(int n, int m, double r, const std::array<double, 3>& c, double k) {
  using std::numbers::pi;
  auto x = ellipsoid(n, {1, 1, 1}).x;
  const auto small = ellipsoid(m, {r, r, r});
  std::vector<double> w(n, 4 * pi / n);
  w.resize(n + m, r * r * small.w);
  for (int i = 0; i < 3 * m; i++) x.push_back(small.x[i] + c[i % 3]);
  return Formula(x, [=](int i, int j, double d) {
    return (i == j ? 0.5 : 0) + w[j] * std::polar(1 / (4 * pi * (i == j ? 0.3 * std::sqrt(w[i]) : d)), k * d);
  });
}
}  // namespace
// 2 separate spheres of different density.
TEST(product_of_2_spheres_with_different_points) {
  within("second kind", whole_error(two_spheres(500, 2000, 0.03, {0, 0, 1.53}, 5), options(1e-6, 50, 3)), 1e-6);
}
// A far box with a part of both spheres: some wide-spaced and many close points.  The sample must have all the
// wide-spaced ones.  With 16 points of each list and then bit-reversed positions: 900 and 2600 eps.
TEST(product_with_boxes_of_2_densities) {
  const auto a = two_spheres(300, 1250, 0.13, {-1.33 / 3, 2.66 / 3, 2.66 / 3}, 10);
  within("300", whole_error(a, options(1e-6, 48, 2.8)), 1e-6);
  const auto b = two_spheres(250, 1250, 0.13, {2.66 / 3, 2.66 / 3, 1.33 / 3}, 10);
  within("250", whole_error(b, options(4e-7, 32, 2.8)), 4e-7);
}

// Double layer on a plate 1 x 1 and a sphere of radius 0.02, 0.8 above it: 0 between 2 points of the plate.  Only a
// test column in the sphere shows the fault of a box, and for most boxes the sphere is in the list of an ancestor.
// With 1 column for each box of the own list only: 22000 eps.
TEST(product_of_a_plate_and_a_small_sphere) {
  const auto small = ellipsoid(100, {0.02, 0.02, 0.02});
  std::vector<double> x, normal, w(1600, 1 / 1600.0);
  w.resize(1700, small.w);
  for (int i = 0; i < 1600; i++) {
    x.insert(x.end(), {(i % 40 + 0.5) / 40, (i / 40 + 0.5) / 40, 0});
    normal.insert(normal.end(), {0, 0, 1});
  }
  for (int i = 0; i < 300; i++) x.push_back(small.x[i] + std::array{0.3, 0.4, 0.82}[i % 3]);
  normal.insert(normal.end(), small.n.begin(), small.n.end());
  const Formula a(x, [&](int i, int j, double r) {
    double t = 0;
    for (int d = 0; d < 3; d++) t += (x[3 * i + d] - x[3 * j + d]) * normal[3 * j + d];
    return i == j ? 0.5 : w[j] * t * cplx(1, -3 * r) * std::polar(1 / (4 * std::numbers::pi * r * r * r), 3 * r);
  });
  within("double layer", whole_error(a, options(1e-6, 20)), 1e-6);
}

// 3 points per wavelength and half of the usual sample: the first sample of some boxes is too small.
TEST(boxes_that_fail_the_test_get_a_larger_sample) {
  const PointKernel a(two_plates(1152, 0.5), 50);
  Options o = options(1e-5, 50);
  o.sample = 0.5;
  CHECK(check_product("k 50", a, o, 3).resampled > 0);
  o.test_columns = 0;
  Context c(a, o, MPI_COMM_WORLD);
  const H2 h = with_full_bases(build_blocks(c));
  CHECK(c.st.resampled == 0 && error(c, h, tree_order(c, dense(a))).far > 10 * o.eps);  // the case needs the test
}

// The columns of each ID in their order.  Each round: the sample without the nearest columns, the second nearest ones,
// then the test: the nearest, the third nearest, 1 in each far box, random.  (alg:sample, tab:testcolumns)
TEST(columns_of_each_round) {
  const auto a = body(1000);
  Options o = options(1e-4, 20);
  o.trace = true, o.sample = 0.5;
  Context c(*a, o, MPI_COMM_SELF);
  const H2 h = build_h2<double>(c);
  const Tree& t = c.tree;
  const auto p = a->points();
  std::vector<double> x;
  for (int i : t.perm) x.insert(x.end(), &p[3 * i], &p[3 * i] + 3);
  const Spread spread = spread_points(t, x);
  int wider = 0, most = 0;  // boxes with more columns than rows, rounds
  for (int b = t.first(c.lists.top); b < t.nodes(); b++) {
    const auto candidates = [&](Side s) {
      return level_of(b) == t.depth ? t.size(b) : int(h.skeleton[s][2 * b].size() + h.skeleton[s][2 * b + 1].size());
    };
    const auto& row = h.columns[kRow][b], &col = h.columns[kCol][b];
    const int n = std::max(candidates(kRow), candidates(kCol));
    wider += candidates(kCol) > candidates(kRow);
    std::vector<int> v;
    const auto nearest = [&](const std::vector<int>& skip) { return far_nearest(t, c.lists, x, b, 16, skip); };
    const std::size_t size = std::max(row.size(), col.size());
    int round = 0;
    for (int m = std::max(2 * n, n + 64) / 2; v.size() < size && round < 50; m += m / 2 + 1, round++) {
      const auto near = nearest(v);
      for (int j : far_sample(t, c.lists, spread, x, b, std::min(m, int(t.n))))
        if (std::find(near.begin(), near.end(), j) == near.end()) add_new(v, {j});
      auto skip = v;
      add_new(skip, near);
      add_new(v, nearest(skip));
      add_new(v, near);
      add_new(v, nearest(v));
      add_new(v, far_each(t, c.lists, b, v, round));
      add_new(v, far_random(t, c.lists, b, 16, round));
    }
    for (const auto* side : {&row, &col})  // a side that has passed gets no more columns
      CHECK(side->size() <= v.size() && std::equal(side->begin(), side->end(), v.begin()));
    CHECK(v.size() == size);
    most = std::max(most, round);
  }
  CHECK(wider > 0 && most > 1);
}

// exp(15 i r^2) / (4 pi r): the phase turns faster far from the box, so 1 test column in each far box does not see all
// of the fault.
TEST(random_columns_find_a_fault_in_the_distant_field) {
  const int n = 2000;
  const Formula a(ellipsoid(n, {1, 0.6, 0.35}).x, [](int i, int j, double r) {
    return i == j ? cplx(0.5) : std::polar(1 / (4 * std::numbers::pi * r * n), 15 * r * r);
  });
  const Mat b = rhs(n, 2), y = mul(dense(a), b);
  Options o = options(1e-4);
  o.sample = 0.1;
  const auto product_error = [&] {
    Solver s(a, o);
    s.build();
    return rel_diff(s.gather(s.apply(s.scatter(b))), y) / o.eps;
  };
  CHECK_LE(product_error(), 0.028);  // 0.025; 0.041 if a random column has the weight 1; 0.125 without them
  o.test_columns = 0;
  CHECK_LE(3, product_error());  // the case needs the test
}

// The test must see a sample of any size.  A small first sample costs few entries: the columns are kept.
TEST(first_sample_of_any_size) {
  const auto a = body(1000);
  double entries[4];
  int i = 0;
  for (double s : {1e-3, 0.1, 1.0, 1e12}) {
    Options o = options(1e-4);
    o.sample = s;
    const Stats st = check_product("sample " + sci(s), *a, o, 3);
    entries[i++] = sum(double(st.entries));
    CHECK((s >= 1) == (st.resampled == 0));
  }
  CHECK_LE(entries[0] / entries[2], 0.95);
  CHECK_LE(entries[2] / entries[3], 0.6);
}

// A NaN is an error in each entry that the build reads.
TEST(far_entry_that_is_not_finite) {
  const auto g = body(600);
  const Options o = options(1e-4);
  int read = 0, thrown = 0;
  for (int q = 0; q < 40; q++) {
    struct Seen : Spoiled {
      using Spoiled::Spoiled;
      int i = 0, j = 0;
      mutable std::atomic<bool> hit{false};
      void block(const std::vector<int>& r, const std::vector<int>& c, Mat& m) const override {
        Spoiled::block(r, c, m);
        if (std::count(r.begin(), r.end(), i) && std::count(c.begin(), c.end(), j)) hit = true;
      }
    } a(g, 13 * q, (13 * q + 300) % 600, q % 2 ? cplx(0, std::nan("")) : cplx(std::nan("")));
    a.i = 13 * q, a.j = (13 * q + 300) % 600;
    Context c(a, o, MPI_COMM_SELF);
    try {
      H2 h = build_blocks(c);
    } catch (const std::runtime_error&) {
      thrown++;
    }
    read += a.hit;
  }
  CHECK(read > 3 && read == thrown);
}

// The largest entry of each row and column of a leaf block of D A D is about 1, with a zero or tiny diagonal entry too,
// and with small rows.  If all leaf blocks are small: the largest entry of all near blocks.
TEST(scale_makes_each_row_and_column_about_1) {
  const auto check_size = [](const Context& c, bool all) {
    const Tree& t = c.tree;
    double lo = 1e300, hi = 0;
    for (int x = t.first(t.depth); x < t.nodes(); x++) {
      std::vector<double> top(std::size_t(t.size(x)), 0.0);
      for (int y : c.lists.near[x]) {
        if (y != x && !all) continue;
        const auto r = range(t.beg[x], t.end[x]), q = range(t.beg[y], t.end[y]);
        const auto [row, col] = c.entries({r, q}, {q, r});
        for (int j = 0; j < row.cols(); j++)
          for (int i = 0; i < row.rows(); i++) top[i] = std::max({top[i], std::abs(row(i, j)), std::abs(col(j, i))});
      }
      for (double v : top) lo = std::min(lo, v), hi = std::max(hi, v);
    }
    CHECK_LE(hi, 1.1);
    CHECK_LE(0.9, lo);
  };
  const KernelPtr g = graded(3).a;
  for (double v : {0.0, 1e-20}) {
    const Spoiled a(g, 5, 5, v);
    Context c(a, options(1e-4), MPI_COMM_WORLD);
    build_h2<double>(c);
    check_size(c, false);
    const auto& d = c.d;
    CHECK_LE(*std::max_element(d.begin(), d.end()) / *std::min_element(d.begin(), d.end()), 40);  // cells 1 : 4
  }
  struct Uneven : Derived {
    using Derived::Derived;
    double inside = 1;  // factor of the leaf blocks
    std::vector<int> leaf;
    void block(const std::vector<int>& r, const std::vector<int>& c, Mat& m) const override {
      g_->block(r, c, m);
      for (int j = 0; j < m.cols(); j++)
        for (int i = 0; i < m.rows(); i++) m(i, j) *= (leaf[r[i]] == leaf[c[j]] ? inside : 1) * (r[i] % 2 ? 1 : 1e-2);
    }
  } u(g);
  for (double inside : {2.0, 1e-6}) {
    Context c(u, options(1e-4), MPI_COMM_WORLD);
    const auto leaf = leaf_of(c.tree);
    u.leaf.resize(leaf.size());
    for (std::size_t i = 0; i < leaf.size(); i++) u.leaf[c.tree.perm[i]] = leaf[i];
    u.inside = inside;
    build_h2<double>(c);
    check_size(c, inside < 1);
  }
  // A DoF without entries gets the least factor of the others.
  std::vector<double> z(g->size(), 1.0);
  z[7] = 0;
  const Masked e(std::make_shared<Spoiled>(g, 7, 7, 0), z, z);
  Context c(e, options(1e-4), MPI_COMM_WORLD);
  build_h2<double>(c);
  const int at = int(std::find(c.tree.perm.begin(), c.tree.perm.end(), 7) - c.tree.perm.begin());
  auto others = c.d;
  others.erase(others.begin() + at);
  CHECK(c.d[at] == *std::min_element(others.begin(), others.end()));
}

// Diagonal blocks of 0: for some rows 1 row of each near block does not show the largest entry, so the leaf must read
// the blocks in full.  Without this read some entries of D A D are 490.
TEST(scale_sees_all_entries_of_the_near_blocks) {
  const auto a = two_fields(700, 0);
  Context c(*a, options(1e-4, 10, 0.3), MPI_COMM_WORLD);
  build_h2<double>(c);
  const Tree& t = c.tree;
  double lo = 1e300, hi = 0;
  for (int x = t.first(t.depth); x < t.nodes(); x++) {
    std::vector<int> near;
    for (int y : c.lists.near[x])
      for (int j = t.beg[y]; j < t.end[y]; j++) near.push_back(j);
    const auto own = range(t.beg[x], t.end[x]);
    const auto [row, col] = c.entries({own, near}, {near, own});
    for (int i = 0; i < row.rows(); i++) {
      double e = 0;
      for (int j = 0; j < row.cols(); j++) e = std::max({e, std::abs(row(i, j)), std::abs(col(j, i))});
      lo = std::min(lo, e), hi = std::max(hi, e);
    }
  }
  CHECK_LE(hi, 1.1);
  CHECK_LE(0.9, lo);
}

// The product error of the smallest cells is relative to their own entries.
TEST(product_on_a_graded_mesh) {
  const KernelPtr a = graded(6).a;
  const int n = a->size(), m = 256;
  const Mat d = dense(*a);
  double e[2];
  for (bool scaled : {false, true}) {
    Options o = options(1e-4, 20);
    o.equilibrate = scaled;
    Solver s(*a, o);
    s.build();
    const Mat h = s.gather(s.apply(s.scatter(Mat::identity(n))));
    e[scaled] = rel_diff(h.block(n - m, n - m, m, m), d.block(n - m, n - m, m, m)) / o.eps;
  }
  CHECK_LE(e[1], 1);
  CHECK(e[0] > 10);  // the case needs the scale
}

// The sample must find the few large cells of a far box: 19 and 14 eps without the spread points.
TEST(product_of_a_box_with_small_and_large_cells) {
  for (const auto& [levels, eps, eta] : {std::tuple(9, 1e-6, 2.0), {6, 1e-4, 3.0}})
    within("levels " + std::to_string(levels), whole_error(*graded(levels).a, options(eps, 50, eta)), 3 * eps);
}

TEST(recompression_lowers_ranks_and_keeps_the_error) {
  const auto a = body(1000);
  Context c(*a, options(1e-4), MPI_COMM_WORLD);
  H2 h = build_blocks(c);
  const Mat d = tree_order(c, dense(*a));
  const int rows = total(h.rank[kRow]), cols = total(h.rank[kCol]);
  const double b = bytes(h);
  CHECK_LE(error(c, with_full_bases(h), d).far / c.opt.eps, 0.5);  // the ID uses eps / 20
  recompress(c, h);
  CHECK_LE(total(h.rank[kRow]), 0.7 * rows);
  CHECK_LE(total(h.rank[kCol]), 0.7 * cols);
  CHECK_LE(bytes(h), 0.95 * b);
  CHECK_LE(error(c, h, d).far / c.opt.eps, 3);
}

// x = 1: the errors of all far entries add: 0.36 eps.  With the floor 0.02 eps s / id_factor alone: 0.56 eps, with
// growth like N; with the factor 1.5 in the floor of find_basis: 0.44 eps.
// Only with threads: 7 s on 1 core.
TEST(error_for_a_smooth_vector_grows_slowly) {
  if (check::procs() > 1 || omp_get_max_threads() == 1) return;
  const int n = 64000, rows = 256;
  const auto a = body(n);
  Context c(*a, options(1e-4, 50), MPI_COMM_WORLD);
  const H2 h = with_full_bases(build_blocks(c));
  CHECK_LE(total(h.rank[kRow]), 101400);  // 100765; with the factor 0.5 in the floor: 102500
  Mat x(n, 1);
  for (int i = 0; i < n; i++) x(i, 0) = 1.0;
  const Mat y = h2_apply(c, h, x);
  std::vector<double> e(rows);
  pfor(rows, [&](std::int64_t i) {
    const int row = int(7919 * i % n);  // each place in a leaf
    const Mat r = c.entries({{row}, range(0, n)}, {})[0];
    e[i] = std::norm(std::accumulate(r.data(), r.data() + n, -y(row, 0)));
  });
  CHECK_LE(std::sqrt(std::accumulate(e.begin(), e.end(), 0.0) / rows) / c.opt.eps, 0.4);
}

// A far field below the absolute floor has rank 0, although its relative rank is 20.
TEST(weak_far_field_has_rank_0) {
  const auto a = lossy(1000, 40);
  Context c(*a, options(1e-4), MPI_COMM_WORLD);
  const H2 h = with_full_bases(build_blocks(c));
  CHECK(c.lists.top < c.tree.depth && total(h.rank[kRow]) == 0 && total(h.rank[kCol]) == 0);
  const Mat d = tree_order(c, dense(*a));
  CHECK(error(c, h, d).far > 0);  // the far field is not 0
  CHECK_LE(rel_diff(as_dense(c, h), d), c.opt.eps);
}

namespace {
// Z = Gram matrix of the far field of a leaf, all levels: the kept rank is the number of singular
// values above max(eps * largest, 0.02 eps s), for the rows and for the columns.
// Returns the number of boxes that keep a smaller rank because of the absolute floor.
int check_ranks(const KernelPtr& a) {
  int floor = 0;
  Context c(*a, options(1e-4), MPI_COMM_WORLD);
  H2 h = build_blocks(c);
  const Mat d = as_dense(c, with_full_bases(h));
  recompress(c, h);
  const Tree& t = c.tree;
  CHECK(c.lists.top < t.depth);  // else no parent weight
  const auto leaf = leaf_of(t);
  for (int x : c.homes(t.depth))
    for (int s : {0, 1}) {
      Mat f(t.size(x), int(t.n));
      for (int j = 0; j < f.cols(); j++)
        for (int i = 0; i < f.rows(); i++)
          if (!c.lists.is_near(x, leaf[j])) f(i, j) = s ? std::conj(d(j, t.beg[x] + i)) : d(t.beg[x] + i, j);
      std::vector<double> lam;
      Mat w;
      herm_eig(gram(f, 'N'), lam, w);
      const double cut = std::max(1e-8 * lam.back(), std::pow(0.02 * c.opt.eps * c.scale, 2));
      const auto above = [&](double v) {
        return int(std::count_if(lam.begin(), lam.end(), [&](double q) { return q > v; }));
      };
      const int r = h.rank[s][x];
      CHECK(above(1.0001 * cut) <= r && r <= above(0.9999 * cut));
      floor += r < above(1.0001 * 1e-8 * lam.back());
    }
  return int(sum(floor));
}
}  // namespace

TEST(weights_give_the_singular_values_of_the_far_field) {
  CHECK(check_ranks(body(1000)) == 0);
  CHECK(check_ranks(lossy(1000, 10)) > 0);
}

// Contributions and Grams travel as triangles.  Full squares of the contributions alone: 1.0.
TEST(recompression_sends_triangles) {
  const auto a = body(1000);
  Context c(*a, options(1e-4, 16), MPI_COMM_WORLD);
  H2 h = build_h2<double>(c);
  double full = 0;
  for (int l = c.lists.top; l <= c.tree.depth; l++)
    for (int x = c.tree.first(l); x < 2 * c.tree.first(l); x++)
      for (int y : c.lists.far[x]) {
        const int o = c.owner.own(x, y);
        if (o != c.owner.home(x)) full += 16.0 * h.rank[kRow][x] * h.rank[kRow][x];
        if (o != c.owner.home(y)) full += 16.0 * h.rank[kCol][y] * h.rank[kCol][y];
      }
  const auto before = c.st.c_build.bytes;
  recompress(c, h);
  const double sent = sum(double(c.st.c_build.bytes - before));
  CHECK((sent > 0) == (check::procs() > 1));
  CHECK_LE(sent, 1.2 * full);
}

// Peak of the recompression at a small tolerance / bytes of its result: 1.56, 1.22; 1.89, 1.37 if the bases of the ID
// have their identity rows and the Grams are not packed.
TEST(memory_of_the_recompression) {
  if (check::procs() > 1) return;
  const auto a = body(1500);
  // 1e-9: the ranks stay large, so each weight must be free after its box (else 1.43).
  for (const auto& [eps, limit] : {std::pair(1e-6, 1.6), {1e-9, 1.25}}) {
    if (eps < 1e-8 && omp_get_max_threads() > 1) return;  // each thread has its own work arrays
    Context c(*a, options(eps, 32), MPI_COMM_WORLD);
    const auto base = mem::current();
    H2 h = build_h2<double>(c);
    mem::reset_peak();
    recompress(c, h);
    CHECK_LE(double(mem::peak() - base) / double(h.bytes()), limit);
  }
}

// The near blocks are the largest part: they are built after the work arrays are free.  In the ID, the tiles of a level
// are free before the next level.
TEST(memory_of_the_build) {
  if (check::procs() > 1) return;
  const auto a = body(1000);
  const auto base = mem::current();
  Solver s(*a, options(1e-4));
  for (int twice = 0; twice < 2; twice++) {  // a second build() frees the first H2 matrix
    mem::reset_peak();
    s.build();
    const double b = double(s.context().st.b_h2);
    CHECK(mem::current() - base == s.context().st.b_h2);
    CHECK_LE(double(mem::peak() - base) / b, 1.1);
  }
}
// Peak of a process / mean bytes of the result.  P = 1, 3, 6: 2.20, 3.06, 4.13.  If the tiles of a side stay: 2.90,
// 3.60, 4.72; the entries of the children: 2.51, 3.23, 4.79; their copies that have left (P = 3, 6): 3.24, 4.47.
TEST(tiles_live_for_1_level) {
  const int p = check::procs();
  if (omp_get_max_threads() > 1) return;  // each thread has its own work arrays
  const auto n = needle(4000);            // large ranks on each level
  Context c(*n, options(1e-10, 32), MPI_COMM_WORLD);
  const auto before = mem::current();
  mem::reset_peak();
  const H2 h = build_h2<double>(c);
  CHECK_LE(double(mem::peak() - before) * p / sum(double(h.bytes())), p == 1 ? 2.35 : p == 3 ? 3.15 : 4.3);
}

// Work arrays of a product and of a solve, in units of the vector: a sweep down frees the segments that it has read.
TEST(memory_of_the_sweeps) {
  if (check::procs() > 1) return;
  const auto a = needle(1500);
  Solver s(*a, options(1e-4, 100));  // large leaves: few far blocks
  s.build();
  const Local x = s.scatter(rhs(1500, 20));
  const auto peak = [&](const auto& f) {
    const auto base = mem::current();
    mem::reset_peak();
    f();
    return double(mem::peak() - base) / (16.0 * double(x.m.size()));
  };
  CHECK_LE(peak([&] { s.apply(x); }), 4.6);  // 4.2
  s.factor();
  CHECK_LE(peak([&] { s.solve(x); }), 3.5);  // 3.4
}

// build() asks the kernel with memory for all entries, then frees it: also if an entry is not finite.
TEST(build_uses_the_kernel_with_memory) {
  struct Remembers : PointKernel {
    using PointKernel::PointKernel;
    struct Memory : Kernel {
      explicit Memory(const Remembers& k) : a(k) { a.made++, a.alive++; }
      ~Memory() override { a.alive--; }
      int size() const override { return a.size(); }
      std::vector<double> points() const override { return a.points(); }
      void block(const std::vector<int>& r, const std::vector<int>& c, Mat& out) const override {
        a.entries += out.size();
        a.PointKernel::block(r, c, out);
        if (a.bad) out(0, 0) = std::nan("");
      }
      const Remembers& a;
    };
    std::unique_ptr<Kernel> with_memory() const override { return std::make_unique<Memory>(*this); }
    void block(const std::vector<int>& r, const std::vector<int>& c, Mat& out) const override {
      direct++;
      PointKernel::block(r, c, out);
    }
    mutable int made = 0, alive = 0;
    mutable std::atomic<std::int64_t> entries{0}, direct{0};
    bool bad = false;
  };
  Remembers a(ellipsoid(1000, {1, 0.6, 0.35}), 5);
  Solver s(a, options(1e-4));
  for (int n : {1, 2}) {
    a.entries = 0;
    s.build();
    CHECK(a.made == n && a.alive == 0 && a.direct == 0);
    CHECK(a.entries == s.context().st.entries);
  }
  a.bad = true;
  if (check::procs() == 1) CHECK_THROWS(s.build(), std::runtime_error);  // P > 1: the job ends
  CHECK(a.alive == 0);
}

namespace {
// Counts the calls of both(), and the most columns of a call.
struct Counts : Derived {
  using Derived::Derived;
  void block(const std::vector<int>& r, const std::vector<int>& c, Mat& m) const override { g_->block(r, c, m); }
  void both(const Request& there, const Request& back) const override {
    calls++;
    for (int n = int(there.cols.size()), m = most; n > m && !most.compare_exchange_weak(m, n);) continue;
    Kernel::both(there, back);
  }
  mutable std::atomic<int> calls{0}, most{0};
};
}  // namespace
// A box takes the entries of its sample from its children, a coupling block those of the 2 samples.  1 call for each
// leaf, for each tile and for both directions of a pair.
TEST(entries_of_a_sample_are_computed_once) {
  const Counts a(body(2000));
  Options o = options(1e-4, 20);
  o.trace = true, o.equilibrate = false;
  Context c(a, o, MPI_COMM_SELF);
  const H2 h = build_h2<double>(c);
  const Tree& t = c.tree;
  const auto rank = [&](Side s, int x) { return std::int64_t(h.skeleton[s][x].size()); };
  const auto missing = [](const std::vector<int>& j, const std::vector<int>& have) {
    const std::unordered_set<int> set(have.begin(), have.end());
    return std::count_if(j.begin(), j.end(), [&](int i) { return !set.count(i); });
  };
  const auto others = [&](int x, int y) {  // entries of the coupling block that are in no sample
    return missing(h.skeleton[kRow][x], h.columns[kCol][y]) * missing(h.skeleton[kCol][y], h.columns[kRow][x]);
  };
  std::int64_t far = 0, all = 0, near = 0, calls = 0;
  for (int x = t.first(c.lists.top); x < t.nodes(); x++) {
    const bool leaf = level_of(x) == t.depth;
    for (Side s : {kRow, kCol}) {
      const auto& j = h.columns[s][x];
      if (leaf) far += std::int64_t(t.size(x)) * std::int64_t(j.size());
      else for (int ch : {2 * x, 2 * x + 1}) far += rank(s, ch) * missing(j, h.columns[s][ch]);
      all += (leaf ? t.size(x) : rank(s, 2 * x) + rank(s, 2 * x + 1)) * std::int64_t(j.size());
    }
    for (int y : c.lists.far[x]) {
      far += others(x, y);
      all += rank(kRow, x) * rank(kCol, y);
      calls += x < y && others(x, y) + others(y, x) > 0;
    }
    calls += std::int64_t(std::max(h.tiles[kRow][x].size(), h.tiles[kCol][x].size())) + leaf;
    if (leaf) near += std::int64_t(t.size(x)) * t.size(x);
  }
  CHECK(c.st.entries == near + far);
  CHECK(a.calls == calls && a.most == 64);  // columns of a tile
  CHECK_LE(double(far) / double(all), 0.8);
}

// Each near entry is computed 1 time; the blocks (x, y) and (y, x), x < y, of up to 6 boxes y are 1 kernel call.
TEST(near_blocks_are_computed_once_in_groups) {
  const Counts a(body(1000));
  Context c(a, options(1e-4), MPI_COMM_WORLD);
  H2 h = build_h2<double>(c);
  const auto before = c.st.entries;
  a.calls = 0;
  build_near(c, h);
  std::int64_t entries = 0;
  int calls = 0;
  for (int x = c.tree.first(c.tree.depth); x < 2 * c.tree.first(c.tree.depth); x++) {
    int pairs = 0;  // with a block on this process
    for (int y : c.lists.near[x]) {
      if (y == x) continue;  // the diagonal blocks are in build_h2
      if (c.mine(x)) entries += std::int64_t(c.tree.size(x)) * c.tree.size(y);
      pairs += x < y && (c.mine(x) || c.mine(y));
    }
    calls += (pairs + 5) / 6;
  }
  CHECK(c.st.entries - before == entries);
  CHECK(a.calls == calls);
}

TEST(small_systems_have_no_far_field) {
  for (int n : {1, 2, 20, 60}) {
    const auto a = body(n);
    Solver s(*a, options(1e-4));  // 60: 2 leaves; the others: 1 leaf
    s.build();
    CHECK(s.context().lists.top > s.context().tree.depth);
    const Mat b = rhs(n, 2);
    CHECK_LE(rel_diff(s.gather(s.apply(s.scatter(b))), mul(dense(*a), b)), 1e-14);
  }
}

TEST(product_with_more_processes_than_boxes) {
  const auto a = needle(128);
  Context c(*a, options(1e-6), MPI_COMM_WORLD);
  CHECK(c.tree.depth == 2 && c.lists.top == 2);
  H2 h = build_blocks(c);
  recompress(c, h);
  CHECK_LE(error(c, h, tree_order(c, dense(*a))).far, 3e-6);
}

TEST(product_with_far_blocks_of_rank_0) {
  const auto g = body(1000);
  const Options o = options(1e-4);
  const std::vector<double> half = lower_half(*g, o), one(1000, 1.0);
  for (int s : {0, 1, 2}) {
    // s = 0: the upper half has no rows in the far field, 1: no columns, 2: all far blocks are 0.
    KernelPtr a = std::make_shared<Short>(g, 0.15);
    if (s < 2) a = std::make_shared<Masked>(g, s ? one : half, s ? half : one);
    Context c(*a, o, MPI_COMM_WORLD);
    H2 h = build_blocks(c);
    recompress(c, h);
    const Tree& t = c.tree;
    int zero = 0;
    for (int x = t.first(t.depth); x < t.nodes(); x++) zero += h.rank[s == 1][x] == 0;
    CHECK(zero == (s == 2 ? t.count(t.depth) : t.count(t.depth) / 2));
    const Error e = error(c, h, tree_order(c, dense(*a)));
    CHECK_LE(e.near, 1e-15);
    CHECK_LE(e.far / o.eps, s == 2 ? 0 : 3);
  }
}

// Half of the rows are 0 and the edge of the mask is inside a box: few far rows are not 0.
TEST(larger_sample_finds_a_sparse_far_field) {
  const auto g = body(1000);
  const auto x = g->points();
  std::vector<double> m(1000);
  for (int i = 0; i < 1000; i++) m[i] = x[3 * i] > 0;
  Options o = options(1e-4);
  o.sample = 4;
  check_product("mask", Masked(g, m, std::vector<double>(1000, 1.0)), o, 3);
}

// Each segment and each product travels 1 time, each wave has 1 message for each pair of processes.  (sec:apply)
TEST(product_sends_only_the_segments) {
  const auto a = body(1000);
  Solver s(*a, options(1e-4));
  s.build();
  const Context& c = s.context();
  const Lists& l = c.lists;
  const Owner& o = c.owner;
  constexpr int nr = 3;
  std::set<std::array<int, 3>> messages;  // wave, from, to
  std::set<std::array<int, 5>> items;     // the same, box and partner
  double bytes = 0;
  const auto add = [&](int wave, int from, int to, int x, int y, int rows) {
    if (from == to || !items.insert({wave, from, to, x, y}).second) return;
    messages.insert({wave, from, to});
    bytes += sizeof(cplx) * (1 + double(rows) * nr);  // 1 word for the header
  };
  enum { up, segments = 100, products, down };  // up and down: 1 wave for each level
  for (int x = c.tree.first(l.top); x < c.tree.nodes(); x++) {
    const int level = level_of(x), home = o.home(x);
    if (level > l.top) {
      add(up + level, home, o.home(x / 2), x, 0, s.h2().rank[kCol][x]);
      add(down + level, o.home(x / 2), home, x, 0, s.h2().rank[kRow][x]);
    }
    for (int y : l.far[x]) {
      add(segments, o.home(y), o.own(x, y), y, 0, s.h2().rank[kCol][y]);
      add(products, o.own(x, y), home, x, y, s.h2().rank[kRow][x]);
    }
    if (level == c.tree.depth)
      for (int y : l.near[x]) add(segments, o.home(y), home, y, 1, c.tree.size(y));
  }
  s.apply(s.scatter(rhs(1000, nr)));
  CHECK(sum(double(c.st.c_solve.messages)) == double(messages.size()));
  CHECK(sum(double(c.st.c_solve.bytes)) == bytes);
}

TEST(options_are_checked) {
  const auto a = body(100);
  const double nan = std::nan("");
  const auto bad = [&](const char* rule, auto Options::*field, auto... values) {
    for (const double v : {double(values)...}) {
      Options o;
      o.*field = std::remove_reference_t<decltype(o.*field)>(v);
      std::string what;
      try {
        Context c(*a, o, MPI_COMM_WORLD);
      } catch (const std::invalid_argument& e) {
        what = e.what();
      }
      if (what != std::string("Options: ") + rule) check::fail(rule, 0, sci(v) + " gives: " + what);
    }
  };
  bad("eps must be > 0 and < 1", &Options::eps, 0, -1, 1, nan);
  bad("eta must be > 0", &Options::eta, 0, -1, nan);
  bad("nleaf must be >= 1", &Options::nleaf, 0, -1);
  bad("id_factor must be >= 1", &Options::id_factor, 0, 0.9, nan);
  bad("lu_factor must be >= 1", &Options::lu_factor, 0, 0.9, nan);
  bad("sample must be > 0", &Options::sample, 0, -1, nan);
  bad("test_columns must be >= 0", &Options::test_columns, -1);
  bad("gap must be >= 0", &Options::gap, -0.1, nan);
  bad("guard must be >= 1e-8 and <= 1", &Options::guard, 0, -0.1, 1e-9, 1.1, nan);
  bad("screen must be >= 0", &Options::screen, -1, nan);
  bad("root_tile must be >= 1", &Options::root_tile, 0);
  Options least;  // these limits are legal
  least.guard = 1e-8, least.root_tile = 1;
  Context(*a, least, MPI_COMM_WORLD);
}

TEST(eta_and_id_factor_have_their_effect) {
  const auto a = body(1000);
  const auto far_blocks = [&](double eta) {
    const Context c(*a, options(1e-4, 32, eta), MPI_COMM_WORLD);
    std::size_t n = 0;
    for (const auto& v : c.lists.far) n += v.size();
    return double(n);
  };
  CHECK_LE(1.5 * far_blocks(1), far_blocks(2));  // 148, 292
  const auto id_ranks = [&](double factor) {  // before the recompression: it gives equal ranks
    Options o = options(1e-4);
    o.id_factor = factor;
    Context c(*a, o, MPI_COMM_WORLD);
    return double(total(build_h2<double>(c).rank[kRow]));
  };
  CHECK_LE(1.1 * id_ranks(20), id_ranks(200));  // 1287, 1551
}

TEST(empty_input_and_a_lost_near_block) {
  const auto a = body(100);
  CHECK_THROWS(Context(PointKernel(PointCloud{}, 1), options(1e-4), MPI_COMM_WORLD), std::invalid_argument);
  // A lost near block is an error, not a wrong product.
  Context c(*a, options(1e-4, 100), MPI_COMM_SELF);
  H2 h = build_blocks(c);
  h.near.clear();
  CHECK_THROWS(h2_apply(c, h, rhs(100, 1)), std::logic_error);
}
