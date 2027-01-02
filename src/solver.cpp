#include "solver.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#include "sample.hpp"
#include "threads.hpp"

namespace ph2 {

namespace {
// The larger value; a NaN stays.
double larger(double a, double b) { return b > a || std::isnan(b) ? b : a; }
}  // namespace

Solver::Solver(const Kernel& a, const Options& opt, MPI_Comm comm) : c_(a, opt, comm) { set_blas_threads(1); }

void Solver::check(const Mat& x, std::int64_t rows) const {
  together(c_.comm, [&] {
    if (x.rows() != rows)
      throw std::invalid_argument("Solver: " + std::to_string(x.rows()) + " rows, not " + std::to_string(rows));
  });
  if (!equal_on_all(c_.comm, std::uint64_t(x.cols())))
    throw std::invalid_argument("Solver: the column numbers of the processes differ");
  const auto finite = [](cplx v) { return std::isfinite(v.real()) && std::isfinite(v.imag()); };
  std::vector<int> bad{!std::all_of(x.data(), x.data() + x.size(), finite)};
  share_max(c_.comm, bad);
  if (bad[0]) throw std::invalid_argument("Solver: a value of a vector is not finite");
}
void Solver::times_d(Mat& x) const {
  const int a = c_.local_range().first;
  for (int j = 0; j < x.cols(); j++)
    for (int i = 0; i < x.rows(); i++) x(i, j) *= c_.d[a + i];
}
void Solver::divide_by_d(Mat& x) const {
  const int a = c_.local_range().first;
  for (int j = 0; j < x.cols(); j++)
    for (int i = 0; i < x.rows(); i++) x(i, j) *= 1 / c_.d[a + i];
}

void Solver::build() {
  f_.reset();
  blocks_ = false;
  const double t = c_.st.t_symbolic;
  c_.st = Stats();
  c_.st.t_symbolic = t;
  mem::reset_peak();
  struct Free {  // also if the build fails
    Context& c;
    ~Free() { c.memory.reset(); }
  } at_end{c_};
  guarded(c_.comm, [&] {
    h_ = H2<double>();
    c_.memory = c_.a.with_memory();
    h_ = build_h2<double>(c_);
    recompress(c_, h_);
    build_near(c_, h_);
  });
  blocks_ = true;
  c_.st.b_h2 = h_.bytes();
}
void Solver::factor() {
  if (!blocks_) throw std::logic_error("Solver: build() first");
  blocks_ = c_.opt.keep_h2;
  f_.reset();
  guarded(c_.comm, [&] { f_ = std::make_unique<Rss<double>>(c_, h_); });
  if (!blocks_) h_.near = BlockMap<double>(), h_.coup = BlockMap<double>();
  mem::release();  // the pages of the H2<double> and work blocks go back to the system
  c_.st.b_peak = mem::peak();
}
const H2<double>& Solver::h2() const {
  if (!blocks_ && !f_) throw std::logic_error("Solver: build() first");
  return h_;
}
const Rss<double>& Solver::rss() const {
  if (!f_) throw std::logic_error("Solver: factor() first");
  return *f_;
}
Local Solver::solve(const Local& b) const {
  const Rss<double>& lu = rss();
  check(b.m, rows());
  Local x;
  guarded(c_.comm, [&] {
    x = b;
    times_d(x.m);
    lu.solve(x.m);
    times_d(x.m);
  });
  return x;
}
Local Solver::apply(const Local& x) const {
  if (!blocks_) throw std::logic_error("Solver: no H2 blocks (build() first; keep_h2 for products after factor())");
  check(x.m, rows());
  Local y;
  guarded(c_.comm, [&] {
    y = x;
    divide_by_d(y.m);
    y.m = h2_apply(c_, h_, y.m);
    divide_by_d(y.m);
  });
  return y;
}
std::vector<int> Solver::dofs() const {
  const auto [a, b] = c_.local_range();
  return {c_.tree.perm.begin() + a, c_.tree.perm.begin() + b};
}
Local Solver::scatter(const Mat& full) const {
  check(full, c_.tree.n);
  Local x;
  guarded(c_.comm, [&] {
    const auto dof = dofs();
    x.m = Mat(int(dof.size()), full.cols(), false);
    for (int j = 0; j < full.cols(); j++)
      for (int i = 0; i < x.m.rows(); i++) x.m(i, j) = full(dof[i], j);
  });
  return x;
}
Mat Solver::gather(const Local& x) const {
  check(x.m, rows());
  Mat full;
  guarded(c_.comm, [&] {
    const auto dof = dofs();
    full = Mat(int(c_.tree.n), x.m.cols());
    for (int j = 0; j < x.m.cols(); j++)
      for (int i = 0; i < x.m.rows(); i++) full(dof[i], j) = x.m(i, j);
    share_sum(c_.comm, full);
  });
  return full;
}
double Solver::sampled_residual(const Local& x, const Local& b, int count) const {
  check(x.m, rows()), check(b.m, rows());
  if (x.m.cols() != b.m.cols() || !equal_on_all(c_.comm, std::uint64_t(count)) || count < 1)
    throw std::invalid_argument("Solver: sampled_residual() needs equal columns and 1 count > 0 for all processes");
  const auto sample = bit_reversed(int(c_.tree.n), count);
  const int lo = c_.local_range().first, hi = c_.local_range().second;
  const int m = int(sample.size()), nr = x.m.cols();
  constexpr int chunk = 64;
  const int nc = (hi - lo + chunk - 1) / chunk;
  double worst = 0;
  guarded(c_.comm, [&] {
    Mat r(m + 1, nr);  // residual rows, then |b|^2 with all rows: b can be 0 in the sample
    std::vector<Mat> part(nc);
    pfor(nc, [&](std::int64_t q) {
      std::vector<int> cols;
      for (int j = lo + int(q) * chunk; j < std::min(hi, lo + (int(q) + 1) * chunk); j++) cols.push_back(j);
      part[q] = mul(c_.raw_entries({sample, cols}, {})[0], x.m.block(cols[0] - lo, 0, int(cols.size()), nr));
    });
    for (const Mat& p : part) r.add(0, 0, p);
    for (int i = 0; i < m; i++)
      if (sample[i] >= lo && sample[i] < hi)
        for (int j = 0; j < nr; j++) r(i, j) -= b.m(sample[i] - lo, j);
    for (int j = 0; j < nr; j++) r(m, j) = std::pow(b.m.block(0, j, hi - lo, 1).norm(), 2);
    share_sum(c_.comm, r);
    for (int j = 0; j < nr; j++) {
      const Mat rest = r.block(0, j, m, 1);
      const bool zero = std::all_of(rest.data(), rest.data() + m, [](cplx v) { return v == 0.0; });
      const double size = std::sqrt(r(m, j).real() * (m / double(c_.tree.n)));  // NaN, not 0, if |b|^2 is too large
      worst = larger(worst, zero ? 0 : std::isinf(size) ? std::nan("") : rest.norm() / size);
    }
  });
  return worst;
}
double Solver::condition_estimate() const {
  const Rss<double>& lu = rss();
  double growth = 0;
  guarded(c_.comm, [&] {
    Mat v(rows(), 1);
    const double first = c_.local_range().first;
    for (int i = 0; i < v.rows(); i++) v(i, 0) = std::polar(1.0, (first + i) * (first + i + 1));
    const auto norm = [&] {
      double s = std::pow(v.norm(), 2);
      MPI_Allreduce(MPI_IN_PLACE, &s, 1, MPI_DOUBLE, MPI_SUM, c_.comm);
      return std::sqrt(s);
    };
    for (int step = 0; step < 3; step++) {
      const double size = norm();
      for (int i = 0; i < v.rows(); i++) v(i, 0) /= size;
      lu.solve(v);
      growth = larger(growth, norm());
    }
  });
  return growth * c_.scale;
}

}  // namespace ph2
