// Pivot of 1 box: basis extension, guard, factors and Schur complement.  No tree and no messages.
#include "pivot.hpp"

#include <algorithm>
#include <cmath>

#include "solver_ref.hpp"

using namespace ref;

namespace {
Mat orthonormal(int n, int k, double c) {  // another c gives another space
  Mat a(n, k), q, r;
  for (int j = 0; j < k; j++)
    for (int i = 0; i < n; i++) a(i, j) = std::polar(1.0, 0.7 * i * (j + 1) + c * i * i);
  qr_thin(a, q, r);
  return q;
}
Mat last(int n, int k) { return Mat::identity(n).block(0, n - k, n, k); }  // the last k unit vectors
Split split(const Mat& u) { return extend(u, Gram(), 1); }                 // without fill
Mat diagonal(const std::vector<double>& d) {
  Mat a(int(d.size()), int(d.size()));
  for (int i = 0; i < a.rows(); i++) a(i, i) = d[i];
  return a;
}
Mat regular(int n) {  // I + E, |E| < 0.7
  Mat a = rhs(n, n);
  for (std::int64_t i = 0; i < a.size(); i++) a.data()[i] *= 0.1 / n;
  for (int i = 0; i < n; i++) a(i, i) += 1.0;
  return a;
}
// [T^r; U^* - G_S T^r] A [T^c, V - T^c H_S] = [I, 0; 0, S].
double defect(const Mat& a, const Mat& s, const Pivot<double>& p) {
  const int n = a.rows(), k = p.us.cols();
  Mat low = p.us.adjoint(), right = p.vs;
  gemm('N', 'N', -1.0, p.gs, p.tr, 1.0, low);
  gemm('N', 'N', -1.0, p.tc, p.hs, 1.0, right);
  Mat want = Mat::identity(n);
  want.set(n - k, n - k, s);
  return rel_diff(mul(mul(vcat(p.tr, low), a), hcat(p.tc, right)), want);
}
}  // namespace

TEST(factors_reduce_the_box) {
  for (int n : {1, 20, 100})  // 100: parallel statements
    for (int k : {0, n / 3, n}) {
      const Mat a = regular(n);
      Mat s = a;
      const Pivot p = eliminate_box(s, split(orthonormal(n, k, 0.3)), split(orthonormal(n, k, 0.5)), 1, 1e-5);
      CHECK(p.us.cols() == k && p.vs.cols() == k && s.rows() == k && s.cols() == k);
      CHECK(!p.weak && p.added == 0);
      CHECK_LE(defect(a, s, p), 1e-12);
    }
}

// Fill above tau in 3 directions on the row side, in 1 on the column side; the pad takes the row fill below tau.
TEST(bases_of_different_rank_get_a_common_size) {
  const int n = 30;
  const Mat a = regular(n), column = orthonormal(n, 1, 0.9);
  Mat row = orthonormal(n, 4, 0.7);
  for (int i = 0; i < n; i++) row(i, 3) *= 0.05;
  const Split u = extend(orthonormal(n, 4, 0.3), gram(row, 'N'), 0.1);
  const Split v = extend(orthonormal(n, 9, 0.5), gram(column, 'N'), 0.1);
  Mat s = a;
  const Pivot p = eliminate_box(s, u, v, 1, 1e-5);
  CHECK(p.added == 4 && p.us.cols() == 10 && p.vs.cols() == 10);
  CHECK_LE(rel_diff(mul(p.us, mul(p.us, row, 'C')), row), 1e-12);  // the skeleton holds the fill
  CHECK_LE(rel_diff(mul(p.vs, mul(p.vs, column, 'C')), column), 1e-12);
  CHECK_LE(defect(a, s, p), 1e-12);
}

// 3 singular values d: exactly their directions go to the skeleton, the left ones for the rows, the right ones for
// the columns.
TEST(weak_directions_go_to_the_skeleton) {
  for (double d : {0.0, 1e-14, 1e-7}) {
    std::vector<double> size(40, 1.0);
    std::fill_n(size.begin(), 3, d);
    const Mat w = orthonormal(40, 40, 0.3), z = orthonormal(40, 40, 0.5), a = mul(mul(w, diagonal(size)), z, 'N', 'C');
    Mat s = a;
    const Pivot p = eliminate_box(s, split(w.block(0, 34, 40, 6)), split(z.block(0, 34, 40, 6)), 1, 1e-5);
    CHECK(p.weak && p.us.cols() == 6 + 3);
    CHECK_LE(std::abs(p.ratio - 1), 1e-12);
    CHECK_LE(defect(a, s, p), 1e-12);
  }
}

TEST(only_directions_below_2_guards_are_weak) {
  const double g = 1e-3;
  std::vector<double> d(40, 1.0);
  d[0] = 0, d[1] = 1.5 * g, d[2] = 10 * g;
  Mat a = diagonal(d);
  const Pivot p = eliminate_box(a, split(last(40, 6)), split(last(40, 6)), 1, g);
  CHECK(p.weak && p.us.cols() == 6 + 2);
  CHECK_LE(std::abs(p.ratio / (10 * g) - 1), 1e-12);
}

// In single each box takes the SVD: a direction between 1 and 2 guards moves, and the box counts.  (eq:singlenoise)
TEST(single_finds_weak_directions_in_each_box) {
  const double g = 1e-3;
  std::vector<double> d(40, 1.0);
  d[0] = 1.5 * g;
  Mat a = diagonal(d), b = a;
  const Split u = split(last(40, 6));
  const Pivot<double> p = eliminate_box(a, u, u, 1, g);
  const Pivot<float> q = eliminate_box<float>(b, u, u, 1, g);
  CHECK(!p.weak && p.us.cols() == 6);
  CHECK(q.weak && q.us.cols() == 6 + 1);
}

// Without the 2 zeros, all pivots are small against the reference 1.
TEST(second_try_has_the_same_reference) {
  Mat a = diagonal({0, 0, 1e-3, 1e-3, 1e-3, 1e-3});
  const Pivot p = eliminate_box(a, split(Mat(6, 0)), split(Mat(6, 0)), 1, 1e-5);
  CHECK(p.weak && p.us.cols() == 2);
  CHECK_LE(std::abs(p.ratio / 1e-3 - 1), 1e-12);
}

// Singular values 100, 90 x 1, 8 x 5e-4 and 0; the pivots are at most 2, |A| / 10 is 10.  Limit 2 guard x 100: 9 weak
// directions.  With 2 guard x 10 only the 0 moves, the ratio is again below the guard, and all directions stay.
TEST(limit_is_relative_to_the_largest_singular_value) {
  const int n = 100;
  std::vector<double> d(n, 1.0);
  d[0] = 100, d[1] = 0;
  std::fill_n(d.begin() + 2, 8, 5e-4);
  const Mat q = orthonormal(n, n, 0.3), a = mul(q, mul(diagonal(d), q, 'N', 'C'));
  Mat s = a;
  const Pivot p = eliminate_box(s, split(Mat(n, 0)), split(Mat(n, 0)), 1e-9, 1e-5);
  CHECK(p.weak && p.us.cols() == 9);
  CHECK_LE(std::abs(p.ratio / 0.01 - 1), 1e-9);
  CHECK_LE(defect(a, s, p), 1e-12);
}

// All singular values of A_RR are far below the block: the limit is relative to the block too, so 40 of 95 directions
// move, not all.
TEST(limit_is_relative_to_the_block) {
  const double guard = 1e-5, mean = std::sqrt(5.0 / 100);
  const Split u = split(last(100, 5));
  std::vector<double> d(100, 1.0);
  std::fill_n(d.begin(), 40, 0.5 * guard * mean);
  std::fill_n(d.begin() + 40, 55, 10 * guard * mean);
  Mat a = diagonal(d);
  const Pivot p = eliminate_box(a, u, u, 1e-9, guard);
  CHECK(p.weak && p.us.cols() == 5 + 40);
  CHECK_LE(std::abs(p.ratio / (10 * guard) - 1), 1e-8);
}

TEST(box_far_below_the_matrix_scale_keeps_all_directions) {
  const int n = 12;
  const Mat a = regular(n);
  Mat s = a;
  const Pivot p = eliminate_box(s, split(orthonormal(n, 2, 0.3)), split(orthonormal(n, 2, 0.5)), 1e9, 1e-5);
  CHECK(p.weak && p.us.cols() == n && p.ratio == 1);
  CHECK_LE(defect(a, s, p), 1e-12);
}

// The pivots are compared with |A_BB| / sqrt(n), also if the scale of the matrix is small.
TEST(reference_is_the_mean_size_of_the_block) {
  const double guard = 1e-5, mean = std::sqrt(5.0 / 100);
  const Split u = split(last(100, 5));
  for (double f : {0.9, 1.1}) {
    std::vector<double> d(100, 1.0);
    std::fill_n(d.begin(), 95, f * guard * mean);  // all of A_RR
    Mat a = diagonal(d);
    const Pivot p = eliminate_box(a, u, u, 1e-9, guard);
    const double ratio = f < 1 ? 1 : f * guard;  // 1: no redundant part
    CHECK(p.weak == (f < 1));
    CHECK_LE(std::abs(p.ratio / ratio - 1), 1e-9);
  }
}

// Fill energy 1, 1e-4 and 1e-12 in 3 directions of the complement.
TEST(extension_takes_the_directions_above_tau) {
  const int n = 30, k = 5;
  const Mat u = Mat::identity(n).block(0, 0, n, k);
  Gram gram(n, n);
  gram(10, 10) = 1.0, gram(20, 20) = 1e-4, gram(25, 25) = 1e-12;
  for (const auto& [tau, count] : {std::pair{2.0, 0}, {0.1, 1}, {1e-3, 2}, {1e-7, 3}}) {
    const Split s = extend(u, gram, tau);
    CHECK(s.added == count && s.s.cols() == k + count && s.r.cols() == n - k - count);
    CHECK_LE(mul(s.s, s.r, 'C').norm(), 1e-13);
    CHECK_LE(mul(s.r, mul(gram, s.r), 'C').norm(), std::max(1e-15, tau * tau));
  }
  gram = Gram(n, n);  // energy near tau^2, on each side
  gram(10, 10) = 1.1e-4;
  CHECK(extend(u, gram, 1e-2).added == 1);
  gram(20, 20) = 0.9e-4;
  CHECK(extend(u, gram, 1e-2).added == 1);
}

// Rounding errors give eigenvalues of both signs.
TEST(size_of_the_fill_energy_decides) {
  const int n = 30;
  Gram gram(n, n);
  gram(10, 10) = 1.0, gram(20, 20) = -0.5, gram(25, 25) = 1e-12;
  const Split s = extend(Mat::identity(n).block(0, 0, n, 5), gram, 0.1);
  CHECK(s.added == 2);
  CHECK_LE(mul(s.r, mul(gram, s.r), 'C').norm(), 0.01);
}
