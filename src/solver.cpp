#include "solver.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#include "threads.hpp"

namespace ph2 {

Solver::Solver(const Kernel& a, const Options& opt, MPI_Comm comm) : c_(a, opt, comm) { set_blas_threads(1); }

void Solver::check(const Mat& x, std::int64_t rows) const {
  together(c_.comm, [&] {
    if (x.rows() != rows)
      throw std::invalid_argument("Solver: " + std::to_string(x.rows()) + " rows, not " + std::to_string(rows));
  });
  if (!equal_on_all(c_.comm, std::uint64_t(x.cols())))
    throw std::invalid_argument("Solver: the column numbers of the processes differ");
}
void Solver::scale(Mat& x) const {
  const int a = c_.local_range().first;
  for (int j = 0; j < x.cols(); j++)
    for (int i = 0; i < x.rows(); i++) x(i, j) *= c_.d[a + i];
}
void Solver::unscale(Mat& x) const {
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
    h_ = H2();
    c_.memory = c_.a.with_memory();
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
  if (!blocks_) h_.near = BlockMap(), h_.coup = BlockMap();
  mem::release();  // once: a call at each level costs 10 % of the LU time
  c_.st.b_peak = mem::peak();
}
Mat Solver::solve(const Mat& local) const {
  if (!f_) throw std::logic_error("Solver: factor() first");
  check(local, rows());
  Mat x;
  guarded(c_.comm, [&] {
    x = local;
    scale(x);
    f_->solve(x);
    scale(x);
  });
  return x;
}
Mat Solver::apply(const Mat& local) {
  if (!blocks_) throw std::logic_error("Solver: no H2 blocks (build() first; keep_h2 for products after factor())");
  check(local, rows());
  Mat x;
  guarded(c_.comm, [&] {
    x = local;
    unscale(x);
    x = h2_apply(c_, h_, x);
    unscale(x);
  });
  return x;
}
Mat Solver::scatter(const Mat& full) const {
  check(full, c_.tree.n);
  Mat x;
  guarded(c_.comm, [&] {
    const auto [a, b] = c_.local_range();
    x = Mat(b - a, full.cols(), false);
    for (int j = 0; j < full.cols(); j++)
      for (int i = a; i < b; i++) x(i - a, j) = full(c_.tree.perm[i], j);
  });
  return x;
}
Mat Solver::gather(const Mat& local) const {
  check(local, rows());
  Mat x;
  guarded(c_.comm, [&] {
    const auto [a, b] = c_.local_range();
    x = Mat(int(c_.tree.n), local.cols());
    for (int j = 0; j < local.cols(); j++)
      for (int i = a; i < b; i++) x(c_.tree.perm[i], j) = local(i - a, j);
    share_sum(c_.comm, x);
  });
  return x;
}
double Solver::sampled_residual(const Mat& x, const Mat& b, int count) const {
  check(x, this->rows()), check(b, this->rows());
  if (x.cols() != b.cols() || count < 1)
    throw std::invalid_argument("Solver: sampled_residual() needs equal columns and count > 0");
  const auto rows = bit_reversed(int(c_.tree.n), count);
  const int lo = c_.local_range().first, hi = c_.local_range().second;
  const int m = int(rows.size()), nr = x.cols();
  constexpr int chunk = 64;
  const int nc = (hi - lo + chunk - 1) / chunk;
  double rest = 0, size = 0;  // norms of the residual and of the right-hand side
  guarded(c_.comm, [&] {
    Mat r(2 * m, nr);  // residual rows, then right-hand side rows
    std::vector<Mat> part(nc);
    pfor(nc, [&](std::int64_t q) {
      std::vector<int> cols;
      for (int j = lo + int(q) * chunk; j < std::min(hi, lo + (int(q) + 1) * chunk); j++) cols.push_back(j);
      part[q] = mul(c_.raw_entries(rows, cols), x.block(cols[0] - lo, 0, int(cols.size()), nr));
    });
    for (const Mat& p : part) r.add(0, 0, p);
    for (int i = 0; i < m; i++)
      if (rows[i] >= lo && rows[i] < hi)
        for (int j = 0; j < nr; j++) r(i, j) -= b(rows[i] - lo, j), r(m + i, j) = b(rows[i] - lo, j);
    share_sum(c_.comm, r);
    rest = r.block(0, 0, m, nr).norm(), size = r.block(m, 0, m, nr).norm();
  });
  return rest / size;
}

}  // namespace ph2
