#include "solver.hpp"

#include <algorithm>
#include <cmath>

namespace ph2 {

Solver::Solver(const Kernel& a, const Options& opt, MPI_Comm comm) : c_(a, opt, comm) { set_blas_threads(1); }

void Solver::build() {
  h_ = build_h2(c_);
  recompress(c_, h_);
  c_.st.b_h2 = h_.bytes();
}
void Solver::factor() {
  if (h_.near.empty() && !c_.homes(c_.tree.depth).empty()) throw std::logic_error("Solver: no H2 matrix");
  f_ = std::make_unique<Rss>(c_, h_);
  c_.st.b_peak = mem::peak();
}
Mat Solver::solve(const Mat& local) const {
  if (!f_) throw std::logic_error("Solver: factor() first");
  Mat x = local;
  f_->solve(x);
  return x;
}
Mat Solver::apply(const Mat& local) {
  if (f_ && !c_.opt.keep_h2) throw std::logic_error("Solver: the LU used the H2 blocks (set keep_h2)");
  return h2_apply(c_, h_, local);
}
Mat Solver::scatter(const Mat& full) const {
  const auto [a, b] = c_.local_range();
  Mat x(b - a, full.cols(), false);
  for (int j = 0; j < full.cols(); j++)
    for (int i = a; i < b; i++) x(i - a, j) = full(c_.tree.perm[i], j);
  return x;
}
Mat Solver::gather(const Mat& local) const {
  const auto [a, b] = c_.local_range();
  Mat x(int(c_.tree.n), local.cols());
  for (int j = 0; j < local.cols(); j++)
    for (int i = a; i < b; i++) x(c_.tree.perm[i], j) = local(i - a, j);
  MPI_Allreduce(MPI_IN_PLACE, x.data(), int(2 * x.size()), MPI_DOUBLE, MPI_SUM, c_.comm);
  return x;
}
double Solver::sampled_residual(const Mat& x, const Mat& b, int count) const {
  const auto rows = bit_reversed(int(c_.tree.n), count);
  const auto [lo, hi] = c_.local_range();
  const int m = int(rows.size()), nr = x.cols();
  constexpr int chunk = 64;
  const int nc = (hi - lo + chunk - 1) / chunk;
  std::vector<Mat> part(nc);
  pfor(nc, [&](std::int64_t q) {
    std::vector<int> cols;
    for (int j = lo + int(q) * chunk; j < std::min(hi, lo + (int(q) + 1) * chunk); j++) cols.push_back(j);
    part[q] = mul(c_.entries(rows, cols), x.block(cols[0] - lo, 0, int(cols.size()), nr));
  });
  Mat r(2 * m, nr);  // residual rows, then right-hand side rows
  for (const Mat& p : part) r.add(0, 0, p);
  for (int i = 0; i < m; i++)
    if (rows[i] >= lo && rows[i] < hi)
      for (int j = 0; j < nr; j++) r(i, j) -= b(rows[i] - lo, j), r(m + i, j) = b(rows[i] - lo, j);
  MPI_Allreduce(MPI_IN_PLACE, r.data(), int(2 * r.size()), MPI_DOUBLE, MPI_SUM, c_.comm);
  return r.block(0, 0, m, nr).norm() / r.block(m, 0, m, nr).norm();
}

}  // namespace ph2
