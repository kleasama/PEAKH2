// Dense references and special matrices for the suites of the solver.
#pragma once
#include <cmath>
#include <functional>
#include <memory>
#include <numbers>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "check.hpp"
#include "data.hpp"
#include "kernel_point.hpp"
#include "kernel_rwg.hpp"
#include "solver.hpp"

namespace ref {
using check::sci;
using KernelPtr = std::shared_ptr<const Kernel>;

// Failure message with the case name.
inline void within(const std::string& name, double v, double limit) {
  if (!(v <= limit)) check::fail(name.c_str(), 0, sci(v) + " > " + sci(limit));
}
inline void sum(Mat& m) {
  MPI_Allreduce(MPI_IN_PLACE, m.data(), int(2 * m.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}
inline double sum(double v) {
  MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return v;
}

// All entries in DoF order; the processes share the columns.
inline Mat dense(const Kernel& a) {
  const std::int64_t n = a.size(), np = check::procs(), me = check::rank();
  const auto cols = range(int(n * me / np), int(n * (me + 1) / np));
  Mat f(a.size(), a.size()), part(a.size(), int(cols.size()));
  if (!cols.empty()) {
    a.block(range(0, a.size()), cols, part);
    f.set(0, cols[0], part);
  }
  sum(f);
  return f;
}
// The ID bases get their identity rows: for a product or an LU without recompress().
inline H2<double> with_full_bases(H2<double> h) {
  for (Side s : {kRow, kCol})
    for (std::size_t x = 0; x < h.basis[s].size(); x++)
      if (const auto& order = h.order[s][x]; !order.empty())
        h.basis[s][x] = id_rows(order, h.basis[s][x], 0, int(order.size()));
  return h;
}
// Dense LU on process 0.
inline Mat dense_solve(Mat a, Mat b) {
  std::vector<int> ip;
  if (check::rank() == 0) {
    lu(a, ip);
    lu_solve(a, ip, b);
  }
  MPI_Bcast(b.data(), int(2 * b.size()), MPI_DOUBLE, 0, MPI_COMM_WORLD);
  return b;
}

// Base class: the points and the size of another kernel.
class Derived : public Kernel {
 public:
  explicit Derived(KernelPtr g) : g_(std::move(g)), x_(g_->points()) {}
  int size() const override { return g_->size(); }
  std::vector<double> points() const override { return x_; }

  KernelPtr g_;
  std::vector<double> x_;
};

// a(i, j) = r(i) g(i, j) c(j) off the diagonal.  Zero factors give far blocks of rank 0.
class Masked : public Derived {
 public:
  Masked(KernelPtr g, std::vector<double> r, std::vector<double> c)
      : Derived(std::move(g)), r_(std::move(r)), c_(std::move(c)) {}
  void block(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out) const override {
    g_->block(rows, cols, out);
    for (std::size_t j = 0; j < cols.size(); j++)
      for (std::size_t i = 0; i < rows.size(); i++)
        if (rows[i] != cols[j]) out(int(i), int(j)) *= r_[rows[i]] * c_[cols[j]];
  }

 private:
  std::vector<double> r_, c_;
};

// Entries at a distance above `reach` are 0.
class Short : public Derived {
 public:
  Short(KernelPtr g, double reach) : Derived(std::move(g)), reach_(reach) {}
  void block(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out) const override {
    g_->block(rows, cols, out);
    for (std::size_t j = 0; j < cols.size(); j++)
      for (std::size_t i = 0; i < rows.size(); i++) {
        const double *p = &x_[3 * std::size_t(rows[i])], *q = &x_[3 * std::size_t(cols[j])];
        if (std::hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) > reach_) out(int(i), int(j)) = 0;
      }
  }

 private:
  double reach_;
};

// a(i, j) = g(p(i), j).
class Permuted : public Derived {
 public:
  Permuted(KernelPtr g, std::vector<int> p) : Derived(std::move(g)), p_(std::move(p)) {}
  void block(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out) const override {
    std::vector<int> r;
    for (int i : rows) r.push_back(p_[i]);
    g_->block(r, cols, out);
  }

 private:
  std::vector<int> p_;
};

// 1 entry is `v`.
class Spoiled : public Derived {
 public:
  Spoiled(KernelPtr g, int i, int j, cplx v) : Derived(std::move(g)), i_(i), j_(j), v_(v) {}
  void block(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out) const override {
    g_->block(rows, cols, out);
    for (std::size_t j = 0; j < cols.size(); j++)
      for (std::size_t i = 0; i < rows.size(); i++)
        if (rows[i] == i_ && cols[j] == j_) out(int(i), int(j)) = v_;
  }

 private:
  int i_, j_;
  cplx v_;
};

// a(i, j) = f(i, j, distance).
class Formula : public Kernel {
 public:
  using F = std::function<cplx(int, int, double)>;
  Formula(std::vector<double> x, F f) : x_(std::move(x)), f_(std::move(f)) {}
  int size() const override { return int(x_.size() / 3); }
  std::vector<double> points() const override { return x_; }
  void block(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out) const override {
    for (std::size_t j = 0; j < cols.size(); j++)
      for (std::size_t i = 0; i < rows.size(); i++) {
        const double *p = &x_[3 * std::size_t(rows[i])], *q = &x_[3 * std::size_t(cols[j])];
        out(int(i), int(j)) = f_(rows[i], cols[j], std::hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]));
      }
  }

 private:
  std::vector<double> x_;
  F f_;
};

inline KernelPtr body(int n, double k = 5, bool first = false) {
  return std::make_shared<PointKernel>(ellipsoid(n, {1, 0.6, 0.35}), k, first);
}
inline KernelPtr plates(int n, bool first = false) {
  return std::make_shared<PointKernel>(two_plates(n, 0.1), 5.0, first);
}
inline KernelPtr needle(int n) { return std::make_shared<PointKernel>(ellipsoid(n, {1, 0.1, 0.1}), 5.0); }
// Medium with loss: the field decreases by exp(-al) per unit length.
inline KernelPtr lossy(int n, double al) {
  const double w = 1.0 / n;
  return std::make_shared<Formula>(ellipsoid(n, {1, 0.6, 0.35}).x, [=](int i, int j, double r) {
    return i == j ? cplx(0.5) : w / r * std::exp(cplx(-al, al) * r);
  });
}
// 2 fields on 2 bodies at a distance of 0.3: [0.5 I + G, I + G; I + G, q (I + G)], G smooth.  The condition number is
// about 3 for each q, but the diagonal blocks of the second field are q.
inline KernelPtr two_fields(int m, double q) {
  auto x = ellipsoid(m, {1, 0.6, 0.05}).x;
  for (int i = 0; i < 3 * m; i++) x.push_back(x[i] + (i % 3 == 2 ? 0.3 : 0));
  const double w = 2 * std::numbers::pi / m;
  return std::make_shared<Formula>(x, [=](int i, int j, double r) {
    const cplx g = std::polar(w / (4 * std::numbers::pi * std::sqrt(r * r + w * 0.05)), 3 * r);
    const double one = i % m == j % m;
    if (i >= m && j >= m) return q * (one + g);
    return (i < m && j < m ? 0.5 : 1) * one + g;
  });
}
// First-kind Galerkin matrix on a unit sheet.  The cells halve `levels` times to 1 corner, 8 x 8 cells per square.
// The last 256 DoFs are the smallest cells.  b: tested plane wave.
struct Graded {
  KernelPtr a;
  Mat b;
};
inline Graded graded(int levels) {
  std::vector<double> x, w;
  const auto square = [&](double u, double v, double h) {
    for (int c = 0; c < 64; c++) {
      x.insert(x.end(), {u + (c % 8 + 0.5) * h, v + (c / 8 + 0.5) * h, 0.0});
      w.push_back(h * h);
    }
  };
  double s = 1;
  for (int l = 0; l < levels; l++) {
    s /= 2;
    square(s, 0, s / 8), square(0, s, s / 8), square(s, s, s / 8);
  }
  square(0, 0, s / 8);
  Mat b(int(w.size()), 1);
  for (int i = 0; i < b.rows(); i++) b(i, 0) = std::polar(w[i], x[3 * std::size_t(i)]);
  return {std::make_shared<Formula>(x, [w](int i, int j, double r) {
            return w[i] * w[j] * std::polar(1 / (4 * std::numbers::pi * (i == j ? 0.3 * std::sqrt(w[i]) : r)), r);
          }), b};
}
// 1/2 I + smooth matrix with column factors 1, -1 - d, 1, ...; m points with q DoFs each.  Condition 1.4, but the
// block between the row and column complements of a box has singular values of size d (d = 0: rounding noise).
inline KernelPtr coincident(int m, int q, double d) {
  std::mt19937 g(1);
  std::vector<double> x;
  for (int i = 0; i < m; i++) {
    double p[3];
    for (double& c : p) c = g() / 4294967296.0;
    for (int j = 0; j < q; j++) x.insert(x.end(), p, p + 3);
  }
  const double w = 1.0 / (m * q);
  return std::make_shared<Formula>(x, [=](int i, int j, double r) {
    return cplx((i == j ? 0.5 : 0) + (j % q % 2 ? -w * (1 + d) : w) / (4 * std::numbers::pi * std::sqrt(r * r + w)));
  });
}
inline KernelPtr cfie_sphere(int q, double k) { return std::make_shared<RwgKernel>(icosphere(q, {1, 1, 1}), k, 0.5); }
// CFIE on a unit sphere and a sphere of radius 0.05 at a distance of 0.05: boxes of very different size.
inline KernelPtr cfie_2_spheres(int q, double k) {
  Mesh m = icosphere(q, {1, 1, 1});
  const Mesh small = icosphere(q, {0.05, 0.05, 0.05});
  const int nv = int(m.v.size() / 3);
  for (std::size_t i = 0; i < small.v.size(); i++) m.v.push_back(small.v[i] + (i % 3 == 2 ? 1.1 : 0));
  for (int v : small.t) m.t.push_back(nv + v);
  return std::make_shared<RwgKernel>(m, k, 0.5);
}

inline Options options(double eps, int nleaf = 32, double eta = 2) {
  Options o;
  o.eps = eps, o.nleaf = nleaf, o.eta = eta;
  return o;
}
// Small case with 2 levels (16 leaves) for the tests of the structure.
inline constexpr int n2 = 600;
inline Options levels2(double eps) { return options(eps, 40); }
// Solution, counters, ranks and skeleton sizes of 1 run.
struct Result {
  Mat x;  // DoF order
  Stats st;
  std::array<std::vector<int>, 2> rank;
  std::vector<int> kept;
  Tree tree;
  Lists lists;
};
template <Precision T = double>
Result run(const Kernel& a, const Options& o, const Mat& b) {
  Solver<T> s(a, o);
  s.build();
  Result r{{}, {}, s.h2().rank, {}, s.context().tree, s.context().lists};
  s.factor();
  r.x = s.gather(s.solve(s.scatter(b)));
  r.st = s.context().st;
  r.kept = s.rss().factors().kept;
  return r;
}
// 1 on the DoFs of the lower half of the tree, 0 on the others.
inline std::vector<double> lower_half(const Kernel& a, const Options& o) {
  const Tree t = build_tree(a.points(), o.nleaf, o.gap);
  std::vector<double> m(std::size_t(t.n), 0.0);
  for (int i = t.beg[2]; i < t.end[2]; i++) m[t.perm[i]] = 1;
  return m;
}
}  // namespace ref
