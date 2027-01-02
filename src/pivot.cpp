#include "pivot.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <numeric>

#include "threads.hpp"

namespace ph2 {

void Split::move(int n) {
  s = hcat(s, r.block(0, 0, r.rows(), n));
  r = r.block(0, n, r.rows(), r.cols() - n);
}

namespace {
Mat columns(const Mat& a, const std::vector<int>& which) {
  Mat c(a.rows(), int(which.size()), false);
  for (int j = 0; j < c.cols(); j++) std::copy_n(a.col(which[j]), a.rows(), c.col(j));
  return c;
}
}  // namespace

Split extend(Mat u, const Gram& fill, double tau) {
  Split q;
  q.r = complement(u);
  q.s = std::move(u);
  const int m = q.r.cols();
  if (fill.empty() || m == 0) return q;
  const Gram g = gram(q.r, fill, 'C');
  if (g.norm() <= tau * tau) return q;
  std::vector<double> lam;
  Mat w;
  herm_eig(g, lam, w);
  // Below 1e-16 of the largest eigenvalue the rest is noise of both signs: the size decides.
  std::vector<int> order(m);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return std::abs(lam[i]) > std::abs(lam[j]); });
  for (double l : lam) q.added += std::abs(l) > tau * tau;
  q.r = mul(q.r, columns(w, order));
  q.move(q.added);
  return q;
}

namespace {
struct RedundantLu {
  Mat ar, f;            // A_BB V_perp; LU of A_RR = U_perp^* A_BB V_perp  (eq:twosided)
  std::vector<int> ip;  // row swaps of f
  double largest = 0;   // largest pivot, at least the reference
  double ratio = 1;     // smallest pivot / largest
};
// LU of A_RR, with its pivot ratio against the largest pivot or the reference.  (eq:guard)
RedundantLu factor_redundant(const Mat& a, const Split& u, const Split& v, double reference) {
  RedundantLu q;
  q.ar = mul(a, v.r);
  q.f = mul(u.r, q.ar, 'C');
  lu(q.f, q.ip);
  q.largest = reference;
  if (q.f.empty()) return q;
  double least = 1e300;
  for (int i = 0; i < q.f.rows(); i++) {
    least = std::min(least, std::abs(q.f(i, i)));
    q.largest = std::max(q.largest, std::abs(q.f(i, i)));
  }
  q.ratio = q.largest > 0 ? least / q.largest : 0;
  return q;
}

// The weak singular directions of A_RR go to the skeleton of both sides.  The next pivots are the singular values, so
// the limit is relative to the largest of them too.  (sec:guard)
void move_weak(const Mat& ar, double guard, double largest, Split& u, Split& v) {
  std::vector<double> sigma;  // ascending
  Mat x, y;
  svd(mul(u.r, ar, 'C'), x, sigma, y);
  const double limit = std::max(2 * guard * std::max(largest, sigma.back()), 1e-300);
  const int weak = int(std::lower_bound(sigma.begin(), sigma.end(), limit) - sigma.begin());
  u.r = mul(u.r, x);
  v.r = mul(v.r, y);
  u.move(weak);
  v.move(weak);
}
}  // namespace

template <Precision T> Pivot<T> eliminate_box(Mat& a, Split u, Split v, double scale, double guard) {
  const int n = a.rows();
  Pivot<double> p;
  p.added = u.added + v.added;
  // Order of the S coordinates: basis, extension, pad.  Couplings then need no write.
  const int k0 = std::max(u.s.cols(), v.s.cols());
  u.move(k0 - u.s.cols());
  v.move(k0 - v.s.cols());
  // The rounding error of A_RR is relative to the full block, and the fill of the other blocks is relative to
  // the matrix scale (a diagonal block can be tiny): so is the pivot ratio.  (eq:guard)
  const double reference = std::max(a.norm() / std::sqrt(std::max(1.0, double(n))), scale);
  RedundantLu q = factor_redundant(a, u, v, reference);
  // A record in single: always, because A_RR is diagonal then, and the rounding of a direction of T^r or T^c does not
  // go into the others.  (eq:singlenoise)
  if (q.ratio < guard || (std::same_as<T, float> && !q.f.empty())) {
    move_weak(q.ar, guard, q.largest, u, v);
    q = factor_redundant(a, u, v, reference);  // ratio: 2 guard or more
  }
  p.weak = u.s.cols() > k0;
  p.ratio = q.ratio;
  // Factors and Schur complement of A_SS.  (eq:records, eq:twosided)
  const Mat as = mul(a, v.s);  // A_BB V
  Mat ss;
  p.tr = u.r.adjoint();
  p.tc = std::move(v.r);
  pdo(n, {[&] { ss = mul(u.s, as, 'C'); },
          [&] {
            p.hs = mul(u.r, as, 'C');
            lu_left_lower(q.f, q.ip, p.hs);
          },
          [&] {
            p.gs = mul(u.s, q.ar, 'C');
            lu_right_upper(q.f, p.gs);
          },
          [&] { lu_left_lower(q.f, q.ip, p.tr); },
          [&] { lu_right_upper(q.f, p.tc); }});
  gemm('N', 'N', -1.0, p.gs, p.hs, 1.0, ss);
  a = std::move(ss);
  p.us = std::move(u.s);
  p.vs = std::move(v.s);
  const auto r = [](Mat& m) { return rounded<T>(std::move(m)); };
  return {.tr = r(p.tr), .us = r(p.us), .gs = r(p.gs), .tc = r(p.tc), .vs = r(p.vs), .hs = r(p.hs),
          .added = p.added, .weak = p.weak, .ratio = p.ratio};
}
template Pivot<float> eliminate_box(Mat&, Split, Split, double, double);
template Pivot<double> eliminate_box(Mat&, Split, Split, double, double);

}  // namespace ph2
