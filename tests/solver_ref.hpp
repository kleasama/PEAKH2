// Dense references and special matrices for test_h2 and test_rss.
#pragma once
#include <cmath>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "check.hpp"
#include "solver.hpp"

namespace ref {
using namespace ph2;
using KernelPtr = std::shared_ptr<const Kernel>;

// Failure message with the case name and the value in scientific notation.
inline void within(const std::string& name, double v, double limit) {
  char s[80];
  std::snprintf(s, sizeof s, "%.3e > %.3e", v, limit);
  if (!(v <= limit)) check::fail(name.c_str(), 0, s);
}
inline std::vector<int> range(int a, int b) {
  std::vector<int> v(b - a);
  std::iota(v.begin(), v.end(), a);
  return v;
}
inline void sum(Mat& m) { MPI_Allreduce(MPI_IN_PLACE, m.data(), int(2 * m.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD); }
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
inline Mat rhs(int n, int nr) {
  Mat b(n, nr);
  for (int j = 0; j < nr; j++)
    for (int i = 0; i < n; i++) b(i, j) = std::polar(1.0 + 0.1 * j, 0.7 * i * (j + 1));
  return b;
}
inline Mat minus(Mat a, const Mat& b) {
  for (std::int64_t i = 0; i < a.size(); i++) a.data()[i] -= b.data()[i];
  return a;
}
inline double diff(const Mat& a, const Mat& b) { return minus(a, b).norm() / b.norm(); }

// Base class: the points and the size of another kernel.
class Derived : public Kernel {
 public:
  explicit Derived(KernelPtr g) : g_(std::move(g)), x_(g_->points()) {}
  int size() const override { return g_->size(); }
  std::vector<double> points() const override { return x_; }

 protected:
  KernelPtr g_;
  std::vector<double> x_;
};

// a(i, j) = r(i) g(i, j) c(j) off the diagonal.  Zero factors give far blocks of rank 0.
class Masked : public Derived {
 public:
  Masked(KernelPtr g, std::vector<double> r, std::vector<double> c) : Derived(std::move(g)), r_(std::move(r)), c_(std::move(c)) {}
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

inline KernelPtr body(int n, double k = 5, bool first = false) {
  return std::make_shared<PointKernel>(ellipsoid(n, {1, 0.6, 0.35}), k, first);
}
inline KernelPtr plates(int n, bool first = false) { return std::make_shared<PointKernel>(two_plates(n, 0.1), 5.0, first); }
inline KernelPtr needle(int n) { return std::make_shared<PointKernel>(ellipsoid(n, {1, 0.1, 0.1}), 5.0); }
#ifdef PEAKH2_WITH_PEAKMOM
inline KernelPtr cfie_sphere(int q, double k) { return std::make_shared<RwgKernel>(icosphere(q, {1, 1, 1}), k, 0.5); }
#endif

inline Options options(double eps, int nleaf = 32, double eta = 2) {
  Options o;
  o.eps = eps, o.nleaf = nleaf, o.eta = eta;
  return o;
}
// 1 on the DoFs of the lower half of the tree, 0 on the others.
inline std::vector<double> lower_half(const Kernel& a, const Options& o) {
  const Tree t = build_tree(a.points(), {o.nleaf, o.gap});
  std::vector<double> m(std::size_t(t.n), 0.0);
  for (int i = t.beg[2]; i < t.end[2]; i++) m[t.perm[i]] = 1;
  return m;
}
}  // namespace ref
