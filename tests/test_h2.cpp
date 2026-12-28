// H2 build, recompression and product, block by block against the dense matrix.
#include <algorithm>

#include "solver_ref.hpp"

using namespace ref;

namespace {
H2 build_blocks(Context& c) {
  H2 h = build_h2(c);
  build_near(c, h);
  return h;
}
// The H2 matrix as a dense matrix in tree order (product with the identity).
Mat as_dense(Context& c, const H2& h) {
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
    for (int i = 0; i < a.rows(); i++) t(i, j) = c.scale[i] * a(p[i], p[j]) * c.scale[j];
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
Error error(Context& c, const H2& h, const Mat& a) {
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
int total(const std::vector<int>& v) { return std::accumulate(v.begin(), v.end(), 0); }
double bytes(const H2& h) { return sum(double(h.bytes())); }

// Largest deviation of the stored bases and transfers from orthonormal columns; the shapes follow the ranks.
double nested_defect(const Context& c, const H2& h) {
  const Tree& t = c.tree;
  double e = 0;
  for (int l = c.lists.top; l <= t.depth; l++)
    for (int x : c.homes(l))
      for (int s : {0, 1}) {
        const Mat& u = (s ? h.v : h.u)[x];
        const auto& r = s ? h.rv : h.ru;
        CHECK(u.cols() == r[x]);
        CHECK(u.rows() == (l == t.depth ? t.size(x) : r[2 * x] + r[2 * x + 1]));
        e = std::max(e, minus(mul(u, u, 'C'), Mat::identity(u.cols())).norm());
      }
  return e;
}
void check_product(const std::string& name, const Kernel& a, const Options& o, double factor) {
  Context c(a, o, MPI_COMM_WORLD);
  H2 h = build_blocks(c);
  recompress(c, h);
  if (c.lists.top >= c.tree.depth) check::fail(name.c_str(), 0, "the case has only 1 far level");
  const Error e = error(c, h, tree_order(c, dense(a)));
  within(name + ", near", e.near, 1e-15);
  within(name + ", far", e.far, factor * o.eps);
  within(name + ", bases", nested_defect(c, h), 1e-12);
}
}  // namespace

TEST(product_follows_the_tolerance) {
  for (double eps : {1e-3, 1e-5, 1e-7}) check_product("second kind", *body(1000), options(eps), 3);
  check_product("first kind", *body(1000, 5, true), options(1e-4), 3);
  check_product("eta 1", *body(1000), options(1e-4, 32, 1), 3);
  check_product("eta 3", *body(1000), options(1e-4, 32, 3), 3);
}

TEST(product_of_two_plates) {
  Options o = options(1e-4);
  check_product("median split", *plates(1152), o, 4);
  o.gap = 0.05;
  check_product("gap split", *plates(1152), o, 4);
}

#ifdef PEAKH2_WITH_PEAKMOM
TEST(product_of_the_rwg_cfie) { check_product("cfie", *cfie_sphere(3, 2), options(1e-4, 16), 3); }
#endif

TEST(recompression_lowers_ranks_and_keeps_the_error) {
  const auto a = body(1000);
  Context c(*a, options(1e-4), MPI_COMM_WORLD);
  const Mat d = tree_order(c, dense(*a));
  H2 h = build_blocks(c);
  const int ru = total(h.ru), rv = total(h.rv);
  const double b = bytes(h);
  CHECK_LE(error(c, h, d).far / c.opt.eps, 0.5);  // the ID uses eps / 20
  recompress(c, h);
  CHECK_LE(total(h.ru), 0.7 * ru);
  CHECK_LE(total(h.rv), 0.7 * rv);
  CHECK_LE(bytes(h), 0.95 * b);
  CHECK_LE(error(c, h, d).far / c.opt.eps, 3);
}

// Z = Gram matrix of the far field of a leaf, all levels: the kept rank is the number of singular
// values above eps * largest, for the rows and for the columns.
TEST(weights_give_the_singular_values_of_the_far_field) {
  const auto a = body(1000);
  Context c(*a, options(1e-4), MPI_COMM_WORLD);
  H2 h = build_blocks(c);
  const Mat d = as_dense(c, h);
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
      herm_eig(mul(f, f, 'N', 'C'), lam, w);
      const double cut = std::max(1e-8 * lam.back(), std::pow(0.02 * c.opt.eps * c.st.scale, 2));
      const auto above = [&](double v) { return int(std::count_if(lam.begin(), lam.end(), [&](double q) { return q > v; })); };
      const int r = (s ? h.rv : h.ru)[x];
      CHECK(above(1.0001 * cut) <= r && r <= above(0.9999 * cut));
      CHECK(r > 0);
    }
}

TEST(small_systems_have_no_far_field) {
  for (int n : {1, 2, 20, 60}) {
    const auto a = body(n);
    Solver s(*a, options(1e-4));  // 60: 2 leaves; the others: 1 leaf
    s.build();
    CHECK(s.context().lists.top > s.context().tree.depth);
    const Mat b = rhs(n, 2);
    CHECK_LE(diff(s.gather(s.apply(s.scatter(b))), mul(dense(*a), b)), 1e-14);
  }
}

TEST(more_processes_than_boxes) {
  const auto a = needle(128);
  Context c(*a, options(1e-6), MPI_COMM_WORLD);
  CHECK(c.tree.depth == 2 && c.lists.top == 2);
  H2 h = build_blocks(c);
  recompress(c, h);
  CHECK_LE(error(c, h, tree_order(c, dense(*a))).far, 3e-6);
}

TEST(far_blocks_of_rank_0) {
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
    for (int x = t.first(t.depth); x < t.nodes(); x++) zero += (s == 1 ? h.rv : h.ru)[x] == 0;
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

TEST(product_has_the_same_bits_as_on_one_process) {
  const auto a = body(1000);
  const Mat b = rhs(1000, 2);
  Mat y[2];
  int i = 0;
  for (MPI_Comm c : {MPI_COMM_WORLD, MPI_COMM_SELF}) {
    Solver s(*a, options(1e-4), c);
    s.build();
    y[i++] = s.gather(s.apply(s.scatter(b)));
  }
  CHECK(diff(y[0], y[1]) == 0);
}

TEST(errors) {
  const auto a = body(100);
  CHECK_THROWS(Context(*a, options(0), MPI_COMM_WORLD), std::invalid_argument);
  CHECK_THROWS(Context(*a, options(std::nan("")), MPI_COMM_WORLD), std::invalid_argument);
  CHECK_THROWS(Context(*a, options(1e-4, 0), MPI_COMM_WORLD), std::invalid_argument);
  CHECK_THROWS(Context(*a, options(1e-4, 32, -1), MPI_COMM_WORLD), std::invalid_argument);
  CHECK_THROWS(Context(PointKernel(PointCloud{}, 1), options(1e-4), MPI_COMM_WORLD), std::invalid_argument);
  // A lost near block is an error, not a wrong product.
  Context c(*a, options(1e-4, 100), MPI_COMM_SELF);
  H2 h = build_blocks(c);
  h.near.clear();
  CHECK_THROWS(h2_apply(c, h, rhs(100, 1)), std::logic_error);
}
