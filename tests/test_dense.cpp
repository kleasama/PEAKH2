// Dense layer: products, factorisations, ID, byte account, parallel loop.
#include <omp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <utility>

#include "check.hpp"
#include "data.hpp"
#include "dense.hpp"
#include "threads.hpp"

extern "C" int openblas_get_num_threads() __attribute__((weak));
using namespace ref;

namespace {
#if defined(__linux__) && defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
// No release if the new data fits into the largest memory of the process, or if few pages are free.
TEST(free_pages_go_back_if_the_process_would_grow) {
  const int n = 6000;
  const double data = 16.0 * n * 1600;
  std::vector<Mat> stay(n), part(n);
  for (int i = 0; i < n; i++) part[i] = Mat(40, 40), stay[i] = Mat(12, 12);
  const auto change = [&](double b) {  // of the process memory in make_room
    const double before = memory_of_the_process("VmRSS:");
    mem::make_room(std::int64_t(b));
    return memory_of_the_process("VmRSS:") - before;
  };
  for (int i = 0; i < n; i += 10) part[i] = Mat();
  CHECK_LE(std::abs(change(1e9)), 0.01 * data);
  part.clear();
  const double room = memory_of_the_process("VmHWM:") - memory_of_the_process("VmRSS:");
  CHECK_LE(std::abs(change(room - 4e6)), 0.01 * data);
  CHECK_LE(change(room + 4e6), -0.7 * data);
}
#endif

double off_unitary(const Mat& q) { return abs_diff(mul(q, q, 'C'), Mat::identity(q.cols())); }
// Singular values 10^(-j / 3), random bases.
Mat decaying(int m, int n) {
  Mat u, v, r;
  const int k = std::min(m, n);
  qr_thin(random(m, k, 1), u, r);
  qr_thin(random(n, k, 2), v, r);
  for (int j = 0; j < k; j++)
    for (int i = 0; i < m; i++) u(i, j) *= std::pow(10, -j / 3.0);
  return mul(u, v, 'N', 'C');
}
Mat rows(const Mat& a, const std::vector<int>& p) {
  Mat b(int(p.size()), a.cols());
  for (std::size_t i = 0; i < p.size(); i++) b.set(int(i), 0, a.block(p[i], 0, 1, a.cols()));
  return b;
}
Gram hermitian(int n, unsigned seed) {
  Gram a(n, n);
  a.set(0, 0, random(n, n, seed));
  hermitise(a);
  return a;
}
double sigma1(const Mat& a) {
  std::vector<double> l;
  Mat w;
  herm_eig(gram(a, 'C'), l, w);
  return std::sqrt(l.back());
}
// f() as 1 and as 2 tasks of a loop with t threads: all results have equal bits.
void same_for_any_threads(const std::function<Mat()>& f) {
  const int before = omp_get_max_threads();
  omp_set_num_threads(1);
  const Mat ref = f();
  for (int t : {2, 3, 4}) {
    omp_set_num_threads(t);
    for (int tasks : {1, 2}) {
      std::vector<Mat> in(tasks);
      pfor_each(in, [&](Mat& m) { m = f(); });
      for (const Mat& m : in) CHECK(abs_diff(m, ref) == 0);
    }
  }
  omp_set_num_threads(before);
}
// wait() ends when 2 threads are in it, or after 5 s.
struct Meeting {
  std::atomic<int> here{0};
  void wait() {
    here++;
    const double t0 = omp_get_wtime();
    while (here < 2 && omp_get_wtime() - t0 < 5) {}
    if (here < 2) check::fail(__FILE__, __LINE__, "no second thread");
  }
};
}  // namespace

// The large sizes run as tiles.
TEST(gemm_against_the_triple_loop) {
  const cplx alpha(0.3, -1.1), beta(-0.7, 0.2);
  for (const auto& [m, n, l] : {std::array{5, 4, 7}, std::array{230, 330, 90}, std::array{33, 1200, 60}}) {
    for (char ta : {'N', 'C'})
      for (char tb : {'N', 'C'}) {
        const Mat a = ta == 'N' ? random(m, l, 1) : random(l, m, 1), b = tb == 'N' ? random(l, n, 2) : random(n, l, 2);
        Mat c = random(m, n, 3), ref = c;
        for (int i = 0; i < m; i++)
          for (int j = 0; j < n; j++) {
            cplx s = 0;
            for (int k = 0; k < l; k++)
              s += (ta == 'N' ? a(i, k) : std::conj(a(k, i))) * (tb == 'N' ? b(k, j) : std::conj(b(j, k)));
            ref(i, j) = alpha * s + beta * c(i, j);
          }
        gemm(ta, tb, alpha, a, b, beta, c);
        CHECK_LE(rel_diff(c, ref), 5e-15);
      }
  }
}

TEST(gemm_without_inner_dimension_scales_c) {
  Mat c = random(3, 2, 4), ref = c;
  for (std::int64_t i = 0; i < ref.size(); i++) ref.data()[i] *= cplx(0, 2);
  gemm('N', 'N', 1.0, Mat(3, 0), Mat(0, 2), cplx(0, 2), c);
  CHECK(abs_diff(c, ref) == 0);
  CHECK(mul(Mat(0, 3), Mat(3, 2)).cols() == 2);
  CHECK_THROWS(mul(Mat(3, 2), Mat(3, 2)), std::logic_error);
  CHECK_THROWS(gemm('C', 'N', 1.0, Mat(3, 2), Mat(3, 2), 0.0, c), std::logic_error);
}

TEST(block_operations_agree_with_the_block_product) {
  const Mat a = random(4, 3, 1), b = random(4, 2, 2), c = random(3, 5, 3), d = random(2, 5, 4);
  Mat s = mul(a, c);
  s.add(0, 0, mul(b, d));
  const Mat ab = hcat(a, b), cd = vcat(c, d);
  CHECK_LE(abs_diff(mul(ab, cd), s), 1e-13);
  CHECK(abs_diff(ab.block(1, 3, 3, 2), b.block(1, 0, 3, 2)) == 0);
  CHECK_LE(abs_diff(mul(cd, ab, 'C', 'C'), s.adjoint()), 1e-13);
  CHECK(abs_diff(hcat(Mat(4, 0), b), b) == 0 && abs_diff(vcat(c, Mat(0, 5)), c) == 0);
}

#ifdef __SANITIZE_ADDRESS__
TEST(sanitizer_build_finds_an_entry_out_of_range) {
  Mat a(3, 4);
  const Mat b(2, 2);
  for (const auto& [i, j] : {std::pair(3, 0), {-1, 1}, {0, 4}, {0, -1}}) {
    CHECK_THROWS(a(i, j) = 1.0, std::out_of_range);
    CHECK_THROWS(std::as_const(a)(i, j), std::out_of_range);
  }
  for (const auto& [i, j] : {std::pair(2, 0), {-1, 1}, {0, 3}, {0, -1}}) {
    CHECK_THROWS(a.block(i, j, 2, 2), std::out_of_range);
    CHECK_THROWS(a.set(i, j, b), std::out_of_range);
    CHECK_THROWS(a.add(i, j, b), std::out_of_range);
  }
  a(2, 3) = 1.0, a.set(1, 2, b), a.add(1, 2, a.block(0, 0, 2, 2));
  CHECK(a.norm() == 0);
}
#endif

TEST(matrix_data_start_at_a_cache_line) {
  std::vector<Mat> v;
  for (int n : {1, 2, 3, 5, 9, 200}) v.emplace_back(n, n), v.push_back(v.back());
  for (const Mat& m : v) CHECK(reinterpret_cast<std::uintptr_t>(m.data()) % 64 == 0);
}
TEST(byte_account_follows_the_live_matrices) {
  const auto base = mem::current();
  mem::reset_peak();
  {
    Mat a(10, 20), b = a, c = std::move(a);
    CHECK(mem::current() - base == 2 * 200 * 16);
    b = Mat(1, 1);
    CHECK(mem::current() - base == 201 * 16);
    CHECK(mem::peak() - base == 401 * 16);
    mem::reset_peak();
    CHECK(mem::peak() - base == 201 * 16);
  }
  CHECK(mem::current() == base);
}
TEST(rounded_frees_its_argument) {
  Mat a(10, 20);
  const auto base = mem::current();
  const Matrix<float> b = rounded<float>(std::move(a));
  CHECK(base - mem::current() == 200 * 8);
}
TEST(peak_has_the_matrices_of_all_threads) {
  int bad = 0;
  const double t0 = omp_get_wtime();  // on a full computer each meeting can wait for a time slice
  for (int i = 0; i < 20000 && omp_get_wtime() - t0 < 1; i++) {
    const auto base = mem::current();
    mem::reset_peak();
    Meeting begin, end;
#pragma omp parallel num_threads(2)
    {
      begin.wait();
      const Mat a(1, 1);
      end.wait();
    }
    bad += mem::peak() - base != 32;
  }
  CHECK(bad == 0);
}

template <Precision T>
Matrix<T> basis(const RowId<T>& id) { return id_rows(id.order, id.rest, 0, int(id.order.size())); }
TEST(row_id_error_follows_the_tolerance) {
  const Mat a = decaying(60, 40);
  int last = 0;
  for (double tol : {1e-2, 1e-5, 1e-8}) {
    const RowId id = row_id(a, tol);
    const int r = int(id.piv.size());
    CHECK_LE(abs_diff(mul(basis(id), rows(a, id.piv)), a), 5 * tol);  // sigma_1 = 1
    CHECK(r > last && r <= -3 * std::log10(tol) + 6);
    CHECK(abs_diff(rows(basis(id), id.piv), Mat::identity(r)) == 0);
    last = r;
  }
}

TEST(row_id_finds_the_exact_rank) {
  const Mat a = mul(random(30, 4, 1), random(4, 50, 2));
  const RowId id = row_id(a, 1e-10);
  CHECK(id.piv.size() == 4);
  CHECK_LE(rel_diff(mul(basis(id), rows(a, id.piv)), a), 1e-12);
  CHECK(abs_diff(id_rows(id.order, id.rest, 7, 12), basis(id).block(7, 0, 12, 4)) == 0);
  CHECK(row_id(random(3, 9, 1), 0).piv.size() == 3);  // full row rank: p is a permutation
  for (const Mat& z : {Mat(6, 5), Mat(6, 0)}) {
    const RowId e = row_id(z, 1e-10);
    CHECK(e.piv.empty() && basis(e).rows() == 6 && basis(e).cols() == 0);
  }
}

TEST(row_id_floor_is_absolute) {
  const Mat a = decaying(60, 40);
  const RowId low = row_id(a, 1e-8, 1e-3), all = row_id(a, 1e-8, 1e-12);
  CHECK(low.cut == 1e-3 && all.cut < 1.1e-8);
  CHECK(low.piv.size() + 10 < all.piv.size());
  CHECK_LE(abs_diff(mul(basis(low), rows(a, low.piv)), a), 5e-3);
  const RowId none = row_id(a, 1e-8, 2);  // sigma_1 = 1: all rows are below the floor
  CHECK(none.piv.empty() && basis(none).rows() == 60 && basis(none).cols() == 0);
}

TEST(hermitian_eigenvectors) {
  const Gram a = gram(random(25, 25, 5), 'C');
  std::vector<double> l;
  Mat w;
  herm_eig(a, l, w);
  Mat wl = w;
  for (int j = 0; j < 25; j++)
    for (int i = 0; i < 25; i++) wl(i, j) *= l[j];
  CHECK_LE(abs_diff(mul(a, w), wl) / a.norm(), 1e-13);
  CHECK_LE(off_unitary(w), 1e-12);
  CHECK(std::is_sorted(l.begin(), l.end()));
  herm_eig(Gram(), l, w);
  CHECK(l.empty() && w.empty());
}

TEST(singular_vectors_in_ascending_order) {
  Mat z = random(12, 12, 6);
  for (int i = 0; i < 12; i++) z(i, 4) = z(i, 7);  // rank 11
  for (const Mat& a : {random(25, 25, 5), decaying(20, 20), z, random(1, 1, 3)}) {
    const int n = a.rows();
    std::vector<double> s;
    Mat x, y;
    svd(a, x, s, y);
    CHECK(int(s.size()) == n && std::is_sorted(s.begin(), s.end()) && s[0] >= 0);
    CHECK_LE(std::max(off_unitary(x), off_unitary(y)), 1e-12);
    CHECK_LE(std::abs(s.back() / sigma1(a) - 1), 1e-12);
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++) x(i, j) *= s[j];
    CHECK_LE(rel_diff(mul(x, y, 'N', 'C'), a), 1e-13);
  }
  std::vector<double> s;
  Mat x, y;
  svd(z, x, s, y);
  CHECK_LE(s[0], 1e-14 * s[11]);
  CHECK_LE(mul(z, y.block(0, 0, 12, 1)).norm(), 1e-13);  // column 0 is the weak direction
  svd(Mat(0, 0), x, s, y);
  CHECK(s.empty() && x.empty() && y.empty());
}

TEST(packed_triangle_of_a_hermitian_matrix) {
  for (int n : {0, 1, 2, 3, 40, 257}) {
    Gram a = hermitian(n, 9);
    for (int j = 0; j < n; j++)
      for (int i = 0; i <= j; i++) CHECK(a(i, j) == std::conj(a(j, i)));
    Gram low = a;  // only the lower triangle travels
    for (int j = 0; j < n; j++)
      for (int i = 0; i < j; i++) low(i, j) = 1e300;
    const Mat v = pack_herm(low);
    CHECK(v.size() == std::int64_t(n) * (n + 1) / 2);
    CHECK(abs_diff(unpack_herm(v), a) == 0);
  }
}

TEST(qr_and_complement) {
  for (int n : {1, 6, 20}) {
    const Mat a = random(20, n, 7);
    Mat q, r;
    qr_thin(a, q, r);
    CHECK_LE(rel_diff(mul(q, r), a), 1e-14);
    CHECK_LE(off_unitary(q), 1e-13);
    double low = 0;
    for (int j = 0; j < n; j++)
      for (int i = j + 1; i < n; i++) low += std::abs(r(i, j));
    CHECK(low == 0);
    const Mat c = complement(q);
    CHECK(c.cols() == 20 - n);
    CHECK_LE(off_unitary(hcat(q, c)), 1e-13);
  }
  CHECK(abs_diff(complement(Mat(5, 0)), Mat::identity(5)) == 0);
  Mat q, r;
  qr_thin(random(260, 110, 7), q, r);
  CHECK_LE(off_unitary(hcat(q, complement(q))), 1e-12);
  same_for_any_threads([&] { return complement(q); });
  const Mat wide = random(10, 14, 8);
  qr_thin(wide, q, r);
  CHECK(q.cols() == 10 && r.rows() == 10 && r.cols() == 14);
  CHECK_LE(rel_diff(mul(q, r), wide), 1e-14);
  CHECK_LE(off_unitary(q), 1e-13);
}

TEST(sum_of_hermitian_matrices) {
  for (int n : {1, 31, 200}) {
    const Gram a = hermitian(n, 1), b = hermitian(n, 2), c = hermitian(n, 3);
    Mat ref = a;
    ref.add(0, 0, b), ref.add(0, 0, c);
    const Mat p = pack_herm(a), q = pack_herm(b), r = pack_herm(c);
    CHECK(abs_diff(sum_herm(n, {&p, &q, &r}), ref) == 0);
    same_for_any_threads([&] { return sum_herm(n, {&p, &q, &r}); });
  }
  CHECK(sum_herm(3, {}).norm() == 0);
}

TEST(lu_factors_and_solutions) {
  Mat a = random(30, 30, 8);
  for (int i = 0; i < 30; i++) a(i, i) = 0;  // needs row exchanges
  const Mat x = random(30, 3, 9);
  Mat f = a, b = mul(a, x), e = a;
  std::vector<int> p;
  CHECK(lu(f, p));
  lu_solve(f, p, b);
  CHECK_LE(rel_diff(b, x), 1e-11);
  lu_left_lower(f, p, e);  // L^-1 P A = U
  Mat g = e;
  lu_right_upper(f, e), lu_left_upper(f, g);
  CHECK_LE(abs_diff(e, Mat::identity(30)), 1e-11);
  CHECK_LE(abs_diff(g, Mat::identity(30)), 1e-11);
}

// Right-hand sides in parallel parts.
TEST(triangular_solves_of_a_large_block) {
  const int n = 150;
  Mat f = random(n, n, 8);
  for (int i = 0; i < n; i++) f(i, i) = 0;  // needs row exchanges
  const Mat a = f, b = random(n, 330, 9), c = random(330, n, 10);
  std::vector<int> p;
  CHECK(lu(f, p));
  Mat l = Mat::identity(n), u(n, n), pb = b;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) (i > j ? l : u)(i, j) = f(i, j);
  for (int i = 0; i < n; i++)
    for (int j = 0; j < b.cols(); j++) std::swap(pb(i, j), pb(p[i] - 1, j));
  const auto left = [&] { Mat x = b; lu_left_lower(f, p, x); return x; };
  const auto right = [&] { Mat x = c; lu_right_upper(f, x); return x; };
  CHECK_LE(abs_diff(mul(l, left()), pb) / b.norm(), 1e-11);
  CHECK_LE(rel_diff(mul(right(), u), c), 1e-11);
  same_for_any_threads(left);
  same_for_any_threads(right);
}

// 1 step on the rows r..: the rows above do not change, the others get [L11^-1 P a1; a2 - L21 (L11^-1 P a1)].
TEST(lu_update_continues_a_panel) {
  const int n = 30, w = 7, r = 5;
  for (int m : {n, w}) {  // m = w: no rows below the panel
    Mat pan = random(m, w, 3), a = random(r + m, 9, 4);
    for (int i = 0; i < w; i++) pan(i, i) = 0;  // needs row exchanges
    const Mat p0 = pan, a0 = a;
    std::vector<int> ip;
    CHECK(lu(pan, ip));
    lu_update(pan, ip, r, a);
    CHECK(abs_diff(a.block(0, 0, r, 9), a0.block(0, 0, r, 9)) == 0);
    // Undo: P (panel, a) = L (U, a').
    Mat l = Mat::identity(m), full = hcat(p0, a0.block(r, 0, m, 9)), u(m, w + 9);
    for (int j = 0; j < w; j++) {
      for (int i = 0; i <= j; i++) u(i, j) = pan(i, j);
      for (int i = j + 1; i < m; i++) l(i, j) = pan(i, j);
    }
    u.set(0, w, a.block(r, 0, m, 9));
    for (int i = 0; i < w; i++)
      for (int j = 0; j < full.cols(); j++) std::swap(full(i, j), full(ip[i] - 1, j));
    CHECK_LE(rel_diff(mul(l, u), full), 1e-13);
  }
  Mat a = random(4, 0, 1), b = random(4, 3, 1), c = b;
  lu_update(random(4, 2, 1), {1, 2}, 0, a);  // no columns, no panel
  lu_update(Mat(4, 0), {}, 0, b);
  CHECK(abs_diff(b, c) == 0);
}

// The suites test the algorithms in double.  Here: each function in single gives the result of double to rounding.
TEST(single_agrees_with_double) {
  const Mat a = random(90, 40, 1), b = random(40, 70, 2), v = random(40, 1, 3), d = decaying(60, 80);
  const auto s = [](const Mat& m) { return rounded<float>(Mat(m)); };
  const auto close = [](const Matrix<float>& x, const Mat& y) { CHECK_LE(rel_diff(in_double(x), y), 3e-6); };
  close(s(a), a);
  close(mul(s(a), s(b)), mul(a, b));
  close(mul(s(a), s(v)), mul(a, v));
  close(mul(s(b), s(a), 'C', 'C'), mul(b, a, 'C', 'C'));
  close(vcat(s(b), s(mul(b, b, 'C')).block(0, 0, 9, 70)), vcat(b, mul(b, b, 'C').block(0, 0, 9, 70)));
  CHECK_LE(std::abs(s(a).norm() / a.norm() - 1), 1e-7);
  const RowId<float> id = row_id(s(d), 1e-4);
  CHECK_LE(rel_diff(mul(in_double(basis(id)), rows(d, id.piv)), d), 1e-3);
  CHECK(id.piv == row_id(d, 1e-4).piv);
  Mat f = random(40, 40, 4), x = b, y = b;
  Matrix<float> fs = s(f), xs = s(b), ys = s(b);
  std::vector<int> p, ps;
  CHECK(lu(f, p) && lu(fs, ps) && p == ps);
  close(fs, f);
  lu_left_lower(f, p, x), lu_left_lower(fs, p, xs);
  lu_left_upper(f, y), lu_left_upper(fs, ys);
  CHECK_LE(rel_diff(in_double(xs), x), 1e-4);
  CHECK_LE(rel_diff(in_double(ys), y), 1e-4);
  Mat panel = a, c = random(90, 30, 5);
  Matrix<float> cs = s(c);
  lu(panel, p);
  lu_update(panel, p, 0, c), lu_update(s(panel), p, 0, cs);
  CHECK_LE(rel_diff(in_double(cs), c), 1e-4);
}

// A Gram of a single matrix shows its singular values to 1e-6 of the largest; formed in single, only to 2.4e-4.
TEST(gram_of_a_single_matrix_has_the_digits_of_double) {
  static_assert(!std::is_constructible_v<Mat, Matrix<float>> && !std::is_constructible_v<Gram, Mat>);
  const Matrix<float> f = rounded<float>(decaying(19, 19));  // 1 to 1e-6
  const Gram one = gram(Mat::identity(19), 'N');
  std::vector<double> lam, sigma;
  Mat x, y;
  svd(in_double(f), x, sigma, y);
  for (const Gram& g : {gram(f, 'N'), gram(f, 'C'), gram(f, one, 'N'), gram(f, one, 'C')}) {
    herm_eig(g, lam, x);
    for (int i = 0; i < 19; i++) CHECK_LE(std::abs(std::sqrt(std::abs(lam[i])) / sigma[i] - 1), 1e-2);
  }
}
TEST(gram_with_a_weight_and_a_sum) {
  const Mat f = random(30, 20, 1);
  const Gram g = gram(random(30, 9, 2), 'N'), h = gram(random(20, 9, 3), 'N');
  const Mat rows = mul(mul(f, h), f, 'N', 'C'), cols = mul(mul(f, g, 'C'), f);
  CHECK_LE(rel_diff(gram(f, h, 'N'), rows), 1e-14);
  CHECK_LE(rel_diff(gram(f, g, 'C'), cols), 1e-14);
  Mat twice = rows;
  twice.add(0, 0, rows);
  CHECK_LE(rel_diff(gram(f, h, 'N', gram(f, h, 'N')), twice), 1e-14);
}

TEST(lu_reports_a_zero_pivot) {
  Mat a = random(6, 6, 1);
  for (int i = 0; i < 6; i++) a(i, 3) = 0;
  std::vector<int> p;
  CHECK(!lu(a, p));
  Mat e, b(0, 2), c(3, 0);
  CHECK(lu(e, p) && p.empty());
  lu_solve(e, p, b), lu_left_lower(e, p, b), lu_left_upper(e, b), lu_right_upper(e, c);  // empty systems are legal
}

TEST(norm2_against_the_eigenvalues) {
  for (const Mat& a : {decaying(50, 30), random(40, 40, 3), random(80, 10, 4), random(1, 9, 5)}) {
    const double s = sigma1(a), t = norm2(a);
    CHECK_LE(t, s * (1 + 1e-12));
    CHECK_LE(0.97 * s, t);
  }
  CHECK(norm2(Mat(4, 4)) == 0 && norm2(Mat(4, 0)) == 0);
}

TEST(pfor_runs_each_task_one_time_and_throws_after_the_loop) {
  std::vector<int> n(1000, 0);
  pfor(1000, [&](std::int64_t i) { n[i]++; });
  CHECK(std::count(n.begin(), n.end(), 1) == 1000);
  CHECK_THROWS(pfor(1000, [&](std::int64_t i) {
    n[i]++;
    if (i % 100 == 7) throw std::range_error("task");
  }), std::range_error);
  CHECK(std::count(n.begin(), n.end(), 2) == 1000);
}

// 2 tasks throw at the same time: 1 exception goes on, both objects die.
TEST(pfor_with_2_exceptions) {
  struct Fault {
    std::shared_ptr<int> alive;
  };
  const auto alive = std::make_shared<int>();
  const int before = omp_get_max_threads();
  omp_set_num_threads(2);
  for (int i = 0; i < 5000; i++) {
    Meeting m;
    const auto both = [&](std::int64_t) {
      const Fault f{alive};
      m.wait();
      throw f;
    };
    CHECK_THROWS(pfor(2, both), Fault);
  }
  CHECK(alive.use_count() == 1);
  omp_set_num_threads(before);
}

TEST(pfor_each_gives_each_element_one_time) {
  std::vector<int> v = range(0, 1000);
  pfor_each(v, [](int& e) { e = 2 * e + 1; });
  int good = 0;
  for (int i = 0; i < 1000; i++) good += v[i] == 2 * i + 1;
  CHECK(good == 1000);
}

// Threads in 1 box: task 1 starts a loop while task 0 is short.  Each inner task waits for a second thread.
TEST(idle_threads_join_an_inner_loop) {
  const int before = omp_get_max_threads();
  omp_set_num_threads(2);
  const std::vector<int> two(2);
  for (int outer : {1, 2}) {
    Meeting m;
    pfor(outer, [&](std::int64_t i) {
      if (i > 0 || outer == 1) pfor_each(two, [&](int) { m.wait(); });
    });
  }
  omp_set_num_threads(before);
}

// Also with many tasks: 200 is above the limit of open tasks of libgomp for 2 threads (128).
TEST(long_inner_loops_use_the_idle_threads) {
  const int before = omp_get_max_threads();
  omp_set_num_threads(2);
  std::vector<int> who(200, -1);
  pfor(2, [&](std::int64_t i) {
    if (i == 0) return;
    pfor(200, [&](std::int64_t j) {
      who[j] = omp_get_thread_num();
      const double t0 = omp_get_wtime();
      while (omp_get_wtime() - t0 < 1e-3) {}
    });
  });
  CHECK(std::count(who.begin(), who.end(), 0) > 0 && std::count(who.begin(), who.end(), 1) > 0);
  omp_set_num_threads(before);
}

TEST(long_iteration_of_an_inner_loop_holds_no_other_one) {
  std::atomic<int> done{0};
  int seen = 0;
#pragma omp parallel num_threads(2)
#pragma omp single
  pfor(16, [&](std::int64_t i) {
    const double t0 = omp_get_wtime();
    while (i == 0 && done < 15 && omp_get_wtime() - t0 < 5) {}
    if (i == 0) seen = done;
    done++;
  });
  CHECK(seen == 15);
}

TEST(inner_loops_run_each_task_one_time_and_throw) {
  std::vector<int> n(400, 0);
  const auto loop = [&](bool bad) {
    pfor(20, [&](std::int64_t i) {
      pfor(20, [&](std::int64_t j) {
        n[20 * i + j]++;
        if (bad && i == 11 && j == 3) throw std::range_error("task");
      });
    });
  };
  loop(false);
  CHECK(std::count(n.begin(), n.end(), 1) == 400);
  CHECK_THROWS(loop(true), std::range_error);
  CHECK(std::count(n.begin(), n.end(), 2) == 400);
}

// Task i waits for the tasks i - 7 and i / 2: it finds both complete.
TEST(pgraph_runs_each_task_one_time_after_its_predecessors) {
  const int n = 500;
  std::vector<std::vector<int>> before(n);
  for (int i = 1; i < n; i++) {
    before[i].push_back(i / 2);
    if (i >= 7) before[i].push_back(i - 7);
  }
  std::vector<std::atomic<int>> runs(n);
  std::atomic<int> early{0};
  pgraph(before, [&](int i) {
    early += (i >= 1 && runs[i / 2] != 1) || (i >= 7 && runs[i - 7] != 1);
    runs[i]++;
  });
  CHECK(early == 0);
  CHECK(std::all_of(runs.begin(), runs.end(), [](const auto& r) { return r == 1; }));
  pgraph({}, [&](int) { early++; });
  CHECK(early == 0);
}

// The OpenMP build of OpenBLAS uses 1 thread only inside a parallel region.
TEST(a_loop_of_1_task_is_a_parallel_region) {
  const int before = omp_get_max_threads();
  omp_set_num_threads(2);
  int inside = 0;
  pfor(1, [&](std::int64_t) { inside += omp_in_parallel(); });
  pgraph({{}}, [&](int) { inside += omp_in_parallel(); });
  CHECK(inside == 2);
  omp_set_num_threads(before);
}

// Tasks 0 and 1 run at the same time: they meet.  Task 2 is alone: both threads meet in its loop.
TEST(pgraph_gives_each_thread_a_task_or_a_part_of_a_loop) {
  const int before = omp_get_max_threads();
  omp_set_num_threads(2);
  Meeting tasks, loop;
  pgraph({{}, {}, {0, 1}}, [&](int i) {
    if (i < 2) tasks.wait();
    else pfor(2, [&](std::int64_t) { loop.wait(); });
  });
  omp_set_num_threads(before);
}

TEST(pgraph_starts_no_task_after_an_exception) {
  std::atomic<int> runs{0};
  std::vector<std::vector<int>> chain(50);
  for (int i = 1; i < 50; i++) chain[i].push_back(i - 1);
  CHECK_THROWS(pgraph(chain, [&](int i) {
    runs++;
    if (i == 20) throw std::range_error("task");
  }), std::range_error);
  CHECK(runs == 21);
}

// v[i] = v[i - 1] + v[i / 2] needs the earlier tasks; the times of the tasks differ.
TEST(pfor_in_order_gives_each_task_the_results_it_waits_for) {
  const int n = 3000;
  std::vector<std::int64_t> v(n, 0), want(n, 1);
  for (int i = 1; i < n; i++) want[i] = (want[i - 1] + want[i / 2]) % 1000003;
  pfor_in_order(n, [&](int i, const Wait& wait) {
    wait(i - 1);
    wait(i == 0 ? -1 : i / 2);
    const double t0 = omp_get_wtime();
    while (omp_get_wtime() - t0 < (i % 7) * 1e-7) {}
    v[i] += i == 0 ? 1 : (v[i - 1] + v[i / 2]) % 1000003;
  });
  CHECK(v == want);
  pfor_in_order(0, [&](int, const Wait&) { v[0] = 0; });
  CHECK(v == want);
}

TEST(tasks_of_pfor_in_order_run_at_the_same_time) {
  const int before = omp_get_max_threads();
  omp_set_num_threads(2);
  Meeting m;
  pfor_in_order(2, [&](int, const Wait&) { m.wait(); });
  omp_set_num_threads(before);
}

// The tasks that wait for task 1 end, the later ones do not start.
TEST(pfor_in_order_stops_after_an_exception) {
  std::vector<int> n(1000, 0);
  CHECK_THROWS(pfor_in_order(1000, [&](int i, const Wait& wait) {
    if (i == 1) throw std::range_error("task");
    if (i > 1) wait(1);
    n[i]++;
  }), std::range_error);
  CHECK(std::count(n.begin(), n.end(), 0) == 999);
}

TEST(statements_of_pdo) {
  for (int rows : {64, 65}) {
    int a = 0, b = 0;
    pdo(rows, {[&] { a = 1; }, [&] { b = 2; }});
    CHECK(a == 1 && b == 2);
    CHECK_THROWS(pdo(rows, {[&] { throw std::range_error("task"); }, [&] { b = 3; }}), std::range_error);
    CHECK(b == (rows > 64 ? 3 : 2));  // a loop runs all its tasks
  }
  std::vector<int> order;
  pdo(64, {[&] { order.push_back(0); }, [&] { order.push_back(1); }, [&] { order.push_back(2); }});
  CHECK((order == std::vector<int>{0, 1, 2}));
  const int before = omp_get_max_threads();
  omp_set_num_threads(2);
  Meeting m;
  pdo(65, {[&] { m.wait(); }, [&] { m.wait(); }});
  omp_set_num_threads(before);
}

TEST(blas_thread_control_is_linked) {
  if (!openblas_get_num_threads) return;  // other BLAS
  const int n = openblas_get_num_threads();
  set_blas_threads(2);
  CHECK(openblas_get_num_threads() == 2);
  set_blas_threads(n);
}
