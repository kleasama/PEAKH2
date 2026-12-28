#include "solver.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace ph2 {

Solver::Solver(const Kernel& a, const Options& opt, MPI_Comm comm) : c_(a, opt, comm) { set_blas_threads(1); }

void Solver::local(const Mat& x) const {
  const auto [a, b] = c_.local_range();
  if (x.rows() != b - a)
    throw std::invalid_argument("Solver: " + std::to_string(x.rows()) + " rows, not " + std::to_string(b - a));
}
void Solver::rescale(Mat& x, bool inverse) const {
  const int a = c_.local_range().first;
  for (int j = 0; j < x.cols(); j++)
    for (int i = 0; i < x.rows(); i++) x(i, j) *= inverse ? 1 / c_.scale[a + i] : c_.scale[a + i];
}

void Solver::build() {
  f_.reset();
  blocks_ = false;
  const double t = c_.st.t_symbolic;
  c_.st = Stats();
  c_.st.t_symbolic = t;
  guarded(c_.comm, [&] {
    h_ = H2();
    h_ = build_h2(c_);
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
  guarded(c_.comm, [&] { f_ = std::make_unique<Rss>(c_, h_); });
  c_.st.b_peak = mem::peak();
}
Mat Solver::solve(const Mat& local) const {
  if (!f_) throw std::logic_error("Solver: factor() first");
  Mat x = local;
  guarded(c_.comm, [&] {
    this->local(x);
    rescale(x, false);
    f_->solve(x);
    rescale(x, false);
  });
  return x;
}
Mat Solver::apply(const Mat& local) {
  if (!blocks_) throw std::logic_error("Solver: no H2 blocks (build() first; keep_h2 for products after factor())");
  Mat x = local;
  guarded(c_.comm, [&] {
    this->local(x);
    rescale(x, true);
    x = h2_apply(c_, h_, x);
    rescale(x, true);
  });
  return x;
}
Mat Solver::scatter(const Mat& full) const {
  if (full.rows() != c_.tree.n) throw std::invalid_argument("Solver: scatter() needs the full vector");
  const auto [a, b] = c_.local_range();
  Mat x(b - a, full.cols(), false);
  for (int j = 0; j < full.cols(); j++)
    for (int i = a; i < b; i++) x(i - a, j) = full(c_.tree.perm[i], j);
  return x;
}
Mat Solver::gather(const Mat& local) const {
  guarded(c_.comm, [&] { this->local(local); });
  const auto [a, b] = c_.local_range();
  Mat x(int(c_.tree.n), local.cols());
  for (int j = 0; j < local.cols(); j++)
    for (int i = a; i < b; i++) x(c_.tree.perm[i], j) = local(i - a, j);
  share_sum(c_.comm, x);
  return x;
}
double Solver::sampled_residual(const Mat& x, const Mat& b, int count) const {
  const auto rows = bit_reversed(int(c_.tree.n), count);
  const int lo = c_.local_range().first, hi = c_.local_range().second;
  const int m = int(rows.size()), nr = x.cols();
  constexpr int chunk = 64;
  const int nc = (hi - lo + chunk - 1) / chunk;
  Mat r(2 * m, nr);  // residual rows, then right-hand side rows
  guarded(c_.comm, [&] {
    local(x), local(b);
    std::vector<Mat> part(nc);
    pfor(nc, [&](std::int64_t q) {
      std::vector<int> cols;
      for (int j = lo + int(q) * chunk; j < std::min(hi, lo + (int(q) + 1) * chunk); j++) cols.push_back(j);
      part[q] = mul(c_.entries(rows, cols, false), x.block(cols[0] - lo, 0, int(cols.size()), nr));
    });
    for (const Mat& p : part) r.add(0, 0, p);
    for (int i = 0; i < m; i++)
      if (rows[i] >= lo && rows[i] < hi)
        for (int j = 0; j < nr; j++) r(i, j) -= b(rows[i] - lo, j), r(m + i, j) = b(rows[i] - lo, j);
  });
  share_sum(c_.comm, r);
  return r.block(0, 0, m, nr).norm() / r.block(m, 0, m, nr).norm();
}

}  // namespace ph2
