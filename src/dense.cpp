#include "dense.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <numeric>
#include <string>
#ifdef __GLIBC__
#include <malloc.h>  // malloc_trim
#endif

#include "threads.hpp"

extern "C" {
using ph2::cplx;
// The functions for both precisions: z* and c*.
#define PH2_BLAS(z, C, real)                                                                                          \
  void z##gemm_(const char*, const char*, const int*, const int*, const int*, const C*, const C*, const int*,         \
                const C*, const int*, const C*, C*, const int*);                                                      \
  void z##gemv_(const char*, const int*, const int*, const C*, const C*, const int*, const C*, const int*,            \
                const C*, C*, const int*);                                                                            \
  void z##trsm_(const char*, const char*, const char*, const char*, const int*, const int*, const C*, const C*,       \
                const int*, C*, const int*);                                                                          \
  void z##geqp3_(const int*, const int*, C*, const int*, int*, C*, C*, const int*, real*, int*);                      \
  void z##getrf_(const int*, const int*, C*, const int*, int*, int*);                                                 \
  void z##laswp_(const int*, C*, const int*, const int*, const int*, const int*, const int*);
PH2_BLAS(z, std::complex<double>, double)
PH2_BLAS(c, std::complex<float>, float)
void zgeqrf_(const int*, const int*, cplx*, const int*, cplx*, cplx*, const int*, int*);
void zungqr_(const int*, const int*, const int*, cplx*, const int*, const cplx*, cplx*, const int*, int*);
void zlarft_(const char*, const char*, const int*, const int*, const cplx*, const int*, const cplx*, cplx*, const int*);
void zheevd_(const char*, const char*, const int*, cplx*, const int*, double*, cplx*, const int*,
             double*, const int*, int*, const int*, int*);
void zgesdd_(const char*, const int*, const int*, cplx*, const int*, double*, cplx*, const int*, cplx*, const int*,
             cplx*, const int*, double*, int*, int*);
}

namespace ph2 {

namespace {
std::atomic<std::int64_t> g_cur{0}, g_peak{0};

void require(int info, const char* what) {
  if (info != 0) throw std::runtime_error(std::string(what) + ": info " + std::to_string(info));
}
// The BLAS function for T: of<T>(zgemm_, cgemm_).
template <class T, class Z, class C>
constexpr auto of(Z* z, C* c) {
  if constexpr (std::same_as<T, double>) return z;
  else return c;
}
template <class T> int ld(const Matrix<T>& a) { return std::max(1, a.rows()); }

constexpr double kTask = 8e6;  // least number of flops of a task: about 0.5 ms
constexpr int kTile = 32;      // least tile side
// Number of equal parts of n with at least w; begin of part i.
int parts(int n, double w) { return std::max(1, int(n / std::max(w, double(kTile)))); }
int part(int n, int count, int i) { return int(std::int64_t(n) * i / count); }
}  // namespace

namespace mem {
std::int64_t current() { return g_cur.load(); }
std::int64_t peak() { return g_peak.load(); }
void reset_peak() { g_peak.store(g_cur.load()); }
void release() {
#ifdef __GLIBC__
  malloc_trim(0);
#endif
}

namespace {
// Memory of the process (bytes), VmRSS: now, VmHWM: largest; 0 if the system does not tell it.
std::int64_t of_process(const std::string& key) {
  std::ifstream f("/proc/self/status");
  for (std::string w; f >> w;)
    if (std::int64_t kib; w == key && f >> kib) return kib * 1024;
  return 0;
}
}  // namespace

// The heap keeps the pages of the holes between its blocks, and large blocks do not fit into the holes of small ones.
void make_room(std::int64_t b) {
  const std::int64_t now = of_process("VmRSS:");
  if (now + b > of_process("VmHWM:") && now - current() > current() / 4) release();
}
void account(std::int64_t b) {
  const std::int64_t c = g_cur.fetch_add(b) + b;
  std::int64_t p = g_peak.load();
  while (c > p && !g_peak.compare_exchange_weak(p, c)) {}
}
}  // namespace mem

template <Precision T> Matrix<T>::Matrix(int m, int n, bool zero) : m_(m), n_(n) {
  if (size() == 0) return;
  // malloc and a shift to 64 bytes: aligned_alloc leaves holes in the heap (sec:cost).
  const std::size_t bytes = std::size_t(size()) * sizeof(Entry);
  void* const raw = std::malloc(bytes + 64);
  if (!raw) throw std::bad_alloc();
  p_ = reinterpret_cast<Entry*>((reinterpret_cast<std::uintptr_t>(raw) / 64 + 1) * 64);
  reinterpret_cast<void**>(p_)[-1] = raw;
  mem::account(std::int64_t(bytes));
  if (zero) std::memset(static_cast<void*>(p_), 0, bytes);
}
template <Precision T> Matrix<T>::Matrix(const Matrix& o) : Matrix(o.m_, o.n_, false) {
  if (p_) std::memcpy(static_cast<void*>(p_), o.p_, std::size_t(size()) * sizeof(Entry));
}
template <Precision T> Matrix<T>::~Matrix() {
  if (!p_) return;
  mem::account(-size() * std::int64_t(sizeof(Entry)));
  std::free(reinterpret_cast<void**>(p_)[-1]);
}
template <Precision T> void Matrix<T>::swap(Matrix& o) noexcept {
  std::swap(m_, o.m_);
  std::swap(n_, o.n_);
  std::swap(p_, o.p_);
}
template <Precision T> Matrix<T> Matrix<T>::identity(int n) {
  Matrix a(n, n);
  for (int i = 0; i < n; i++) a(i, i) = 1.0;
  return a;
}
template <Precision T> Matrix<T> Matrix<T>::block(int i, int j, int m, int n) const {
  check(i, j, m, n);
  Matrix b(m, n, false);
  for (int c = 0; c < n && m > 0; c++) std::copy_n(col(j + c) + i, m, b.col(c));
  return b;
}
template <Precision T> void Matrix<T>::set(int i, int j, const Matrix& b) {
  check(i, j, b.m_, b.n_);
  for (int c = 0; c < b.n_ && b.m_ > 0; c++) std::copy_n(b.col(c), b.m_, col(j + c) + i);
}
template <Precision T> void Matrix<T>::add(int i, int j, const Matrix& b) {
  check(i, j, b.m_, b.n_);
  for (int c = 0; c < b.n_; c++)
    for (int r = 0; r < b.m_; r++) col(j + c)[i + r] += b(r, c);
}
template <Precision T> Matrix<T> Matrix<T>::adjoint() const {
  Matrix b(n_, m_, false);
  for (int j = 0; j < n_; j++)
    for (int i = 0; i < m_; i++) b(j, i) = std::conj((*this)(i, j));
  return b;
}
template <Precision T> double Matrix<T>::norm() const {
  double s = 0;
  for (std::int64_t i = 0; i < size(); i++) s += std::norm(cplx(p_[i]));
  return std::sqrt(s);
}

Mat in_double(const Matrix<float>& a) {
  Mat b(a.rows(), a.cols(), false);
  std::copy_n(a.data(), a.size(), b.data());
  return b;
}
template <Precision T> Matrix<T> rounded(Mat&& a) {
  if constexpr (std::same_as<T, double>) {
    return std::move(a);
  } else {
    const Mat from = std::move(a);  // free at the end
    Matrix<T> b(from.rows(), from.cols(), false);
    std::transform(from.data(), from.data() + from.size(), b.data(), [](cplx v) { return std::complex<T>(v); });
    return b;
  }
}

Mat hcat(const Mat& a, const Mat& b) {
  Mat c(std::max(a.rows(), b.rows()), a.cols() + b.cols(), false);
  c.set(0, 0, a);
  c.set(0, a.cols(), b);
  return c;
}
template <Precision T> Matrix<T> vcat(const Matrix<T>& a, const Matrix<T>& b) {
  Matrix<T> c(a.rows() + b.rows(), std::max(a.cols(), b.cols()), false);
  c.set(0, 0, a);
  c.set(a.rows(), 0, b);
  return c;
}

template <Precision T>
void gemm(char ta, char tb, typename Matrix<T>::Entry alpha, const Matrix<T>& a, const Matrix<T>& b,
          typename Matrix<T>::Entry beta, Matrix<T>& c) {
  const int m = c.rows(), n = c.cols(), k = ta == 'N' ? a.cols() : a.rows();
  if ((ta == 'N' ? a.rows() : a.cols()) != m || (tb == 'N' ? b.cols() : b.rows()) != n ||
      (tb == 'N' ? b.rows() : b.cols()) != k)
    throw std::logic_error("gemm: size mismatch");
  if (m == 0 || n == 0) return;
  if (k == 0) {
    if (beta != T(1)) for (std::int64_t i = 0; i < c.size(); i++) c.data()[i] *= beta;
    return;
  }
  const int la = ld(a), lb = ld(b), lc = ld(c), one = 1;
  if (n == 1 && tb == 'N') {
    const int ma = a.rows(), na = a.cols();
    of<T>(zgemv_, cgemv_)(&ta, &ma, &na, &alpha, a.data(), &la, b.data(), &one, &beta, c.data(), &one);
    return;
  }
  // Square tiles of c with kTask flops.
  const double side = 8.0 * m * n * k < 2 * kTask ? INT_MAX : std::sqrt(kTask / (8.0 * k));
  const int pm = parts(m, side), pn = parts(n, side);
  pfor(std::int64_t(pm) * pn, [&](std::int64_t q) {
    const int i = part(m, pm, int(q % pm)), j = part(n, pn, int(q / pm));
    const int mi = part(m, pm, int(q % pm) + 1) - i, nj = part(n, pn, int(q / pm) + 1) - j;
    const std::complex<T> *ai = ta == 'N' ? a.data() + i : a.col(i), *bj = tb == 'N' ? b.col(j) : b.data() + j;
    of<T>(zgemm_, cgemm_)(&ta, &tb, &mi, &nj, &k, &alpha, ai, &la, bj, &lb, &beta, c.col(j) + i, &lc);
  });
}
template <Precision T> Matrix<T> mul(const Matrix<T>& a, const Matrix<T>& b, char ta, char tb) {
  Matrix<T> c(ta == 'N' ? a.rows() : a.cols(), tb == 'N' ? b.cols() : b.rows());
  gemm(ta, tb, 1.0, a, b, 0.0, c);
  return c;
}

template <Precision T> Gram gram(const Matrix<T>& f, char side) {
  const Mat& a = in_double(f);
  const int n = side == 'N' ? a.rows() : a.cols();
  Gram g(n, n);
  gemm(side, side == 'N' ? 'C' : 'N', 1.0, a, a, 0.0, g);
  return g;
}
template <Precision T> Gram gram(const Matrix<T>& f, const Gram& w, char side, Gram sum) {
  const Mat& a = in_double(f);
  const int n = side == 'N' ? a.rows() : a.cols();
  if (sum.empty()) sum = Gram(n, n);
  if (side == 'N') gemm('N', 'C', 1.0, mul(a, w), a, 1.0, sum);
  else gemm('C', 'N', 1.0, a, mul(w, a), 1.0, sum);
  return sum;
}
void hermitise(Mat& a) {
  for (int j = 0; j < a.cols(); j++) {
    a(j, j) = a(j, j).real();
    for (int i = j + 1; i < a.rows(); i++) a(j, i) = std::conj(a(i, j));
  }
}
Mat pack_herm(const Gram& a) {
  const int n = a.cols();
  const std::int64_t len = std::int64_t(n) * (n + 1) / 2;
  if (len > INT_MAX) throw std::runtime_error("pack_herm: matrix too large");
  Mat v(int(len), 1, false);
  cplx* p = v.data();
  for (int j = 0; j < n; j++) p = std::copy(a.col(j) + j, a.col(j) + n, p);
  return v;
}
Gram unpack_herm(const Mat& v) {
  const int n = int((std::sqrt(8.0 * double(v.size()) + 1) - 1) / 2 + 0.5);
  Gram a(n, n, false);
  const cplx* p = v.data();
  for (int j = 0; j < n; j++, p += n - j + 1) std::copy_n(p, n - j, a.col(j) + j);
  hermitise(a);
  return a;
}

Gram sum_herm(int n, const std::vector<const Mat*>& v) {
  Gram a(n, n);
  const int count = parts(n, kTile);
  pfor(count, [&](std::int64_t q) {
    for (const Mat* m : v)
      for (int j = part(n, count, int(q)); j < part(n, count, int(q) + 1); j++) {
        const cplx* p = m->data() + std::int64_t(j) * (2 * n - j - 1) / 2;
        for (int i = j; i < n; i++) a(i, j) += p[i];
      }
  });
  hermitise(a);
  return a;
}

template <Precision T> RowId<T> row_id(const Matrix<T>& a, double tol, double floor) {
  const int m = a.rows(), n = a.cols(), k = std::min(m, n);
  RowId<T> out;
  out.order.resize(m);
  std::iota(out.order.begin(), out.order.end(), 0);
  out.rest = Matrix<T>(m, 0);
  if (k == 0) return out;
  // QR with column pivoting of a^H: the pivots are rows of a.
  Matrix<T> h = a.adjoint();
  std::vector<int> jp(m, 0);
  std::vector<std::complex<T>> tau(k);
  std::vector<T> rw(2 * std::size_t(m));
  int info = 0, lw = -1;
  std::complex<T> q;
  of<T>(zgeqp3_, cgeqp3_)(&n, &m, h.data(), &n, jp.data(), tau.data(), &q, &lw, rw.data(), &info);
  lw = int(q.real());
  std::vector<std::complex<T>> w(lw);
  of<T>(zgeqp3_, cgeqp3_)(&n, &m, h.data(), &n, jp.data(), tau.data(), w.data(), &lw, rw.data(), &info);
  require(info, "geqp3");
  int r = 0;
  out.cut = std::max(tol * std::abs(h(0, 0)), floor);
  while (r < k && std::abs(h(r, r)) > out.cut) r++;
  Matrix<T> t = h.block(0, r, r, m - r);
  if (r > 0 && m > r) {
    const Matrix<T> r11 = h.block(0, 0, r, r);
    const int nr = m - r;
    const std::complex<T> one = 1.0;
    of<T>(ztrsm_, ctrsm_)("L", "U", "N", "N", &r, &nr, &one, r11.data(), &r, t.data(), &r);
  }
  for (int i = 0; i < m; i++) out.order[i] = jp[i] - 1;
  out.piv.assign(out.order.begin(), out.order.begin() + r);
  out.rest = t.adjoint();
  return out;
}
template <Precision T> Matrix<T> id_rows(const std::vector<int>& order, const Matrix<T>& rest, int first, int m) {
  const int k = rest.cols();
  Matrix<T> p(m, k);
  for (int j = 0; j < k; j++) {
    const auto set = [&](int row, std::complex<T> v) { if (row >= first && row < first + m) p(row - first, j) = v; };
    set(order[j], 1.0);
    for (int i = k; i < int(order.size()); i++) set(order[i], rest(i - k, j));
  }
  return p;
}

void herm_eig(const Gram& a, std::vector<double>& lam, Mat& w) {
  const int n = a.rows();
  w = a;
  lam.assign(n, 0.0);
  if (n == 0) return;
  int info = 0, lw = -1, lrw = -1, liw = -1, iq = 0;
  cplx q;
  double rq = 0;
  zheevd_("V", "L", &n, w.data(), &n, lam.data(), &q, &lw, &rq, &lrw, &iq, &liw, &info);
  lw = int(q.real()), lrw = int(rq), liw = iq;
  std::vector<cplx> wk(lw);
  std::vector<double> rw(lrw);
  std::vector<int> iw(liw);
  zheevd_("V", "L", &n, w.data(), &n, lam.data(), wk.data(), &lw, rw.data(), &lrw, iw.data(), &liw, &info);
  require(info, "zheevd");
}

void svd(const Mat& a, Mat& x, std::vector<double>& s, Mat& y) {
  const int n = a.rows();
  x = y = Mat(n, n);
  s.assign(n, 0.0);
  if (n == 0) return;
  Mat t = a, u(n, n), vh(n, n);
  std::vector<double> d(n), rw(std::size_t(n) * (5 * std::size_t(n) + 7));
  std::vector<int> iw(8 * std::size_t(n));
  int info = 0, lw = -1;
  cplx q;
  zgesdd_("A", &n, &n, t.data(), &n, d.data(), u.data(), &n, vh.data(), &n, &q, &lw, rw.data(), iw.data(), &info);
  lw = int(q.real());
  std::vector<cplx> w(lw);
  zgesdd_("A", &n, &n, t.data(), &n, d.data(), u.data(), &n, vh.data(), &n, w.data(), &lw, rw.data(), iw.data(), &info);
  require(info, "zgesdd");
  for (int j = 0; j < n; j++) {
    const int k = n - 1 - j;
    s[j] = d[k];
    x.set(0, j, u.block(0, k, n, 1));
    for (int i = 0; i < n; i++) y(i, j) = std::conj(vh(k, i));
  }
}

void qr_thin(const Mat& a, Mat& q, Mat& r) {
  const int m = a.rows(), n = a.cols(), k = std::min(m, n), la = ld(a), lw = 64 * std::max(1, n);
  std::vector<cplx> tau(std::max(1, k)), w(lw);
  Mat t = a;
  int info = 0;
  if (k > 0) zgeqrf_(&m, &n, t.data(), &la, tau.data(), w.data(), &lw, &info);
  require(info, "zgeqrf");
  r = Mat(k, n);
  for (int j = 0; j < n; j++) std::copy_n(t.col(j), std::min(j + 1, k), r.col(j));
  q = t.block(0, 0, m, k);
  if (k > 0) zungqr_(&m, &k, &k, q.data(), &la, tau.data(), w.data(), &lw, &info);
  require(info, "zungqr");
}
// Q = I - V T V^H of the Householder QR of q; the last n - k columns are E_2 - V (T V_2^H).
Mat complement(const Mat& q) {
  const int n = q.rows(), k = q.cols(), r = n - k, lw = 64 * std::max(1, k);
  if (k == 0) return Mat::identity(n);
  if (r == 0) return Mat(n, 0);
  Mat v = q, t(k, k), w(k, r, false), out(n, r);
  std::vector<cplx> tau(k), work(lw);
  int info = 0;
  zgeqrf_(&n, &k, v.data(), &n, tau.data(), work.data(), &lw, &info);
  require(info, "zgeqrf");
  zlarft_("F", "C", &n, &k, v.data(), &n, tau.data(), t.data(), &k);
  for (int j = 0; j < k; j++) {
    std::fill_n(v.col(j), j, cplx(0));
    v(j, j) = 1.0;
    for (int i = 0; i < r; i++) w(j, i) = std::conj(v(k + i, j));
  }
  for (int i = 0; i < r; i++) out(k + i, i) = 1.0;
  gemm('N', 'N', -1.0, v, mul(t, w), 1.0, out);
  return out;
}

template <Precision T> bool lu(Matrix<T>& a, std::vector<int>& ipiv) {
  const int m = a.rows(), n = a.cols(), la = ld(a);
  ipiv.assign(std::min(m, n), 0);
  if (a.empty()) return true;
  int info = 0;
  of<T>(zgetrf_, cgetrf_)(&m, &n, a.data(), &la, ipiv.data(), &info);
  if (info < 0) require(info, "getrf");
  return info == 0;
}
template <Precision T> void lu_left_lower(const Matrix<T>& f, const std::vector<int>& ipiv, Matrix<T>& b) {
  const int n = int(ipiv.size()), m = b.cols(), lb = ld(b), lf = ld(f), i1 = 1;
  if (n == 0 || m == 0) return;
  const std::complex<T> one = 1.0;
  const int count = parts(m, kTask / (4.0 * n * n));
  pfor(count, [&](std::int64_t q) {
    const int j = part(m, count, int(q)), w = part(m, count, int(q) + 1) - j;
    of<T>(zlaswp_, claswp_)(&w, b.col(j), &lb, &i1, &n, ipiv.data(), &i1);
    of<T>(ztrsm_, ctrsm_)("L", "L", "N", "U", &n, &w, &one, f.data(), &lf, b.col(j), &lb);
  });
}
void lu_right_upper(const Mat& f, Mat& b) {
  const int n = b.cols(), m = b.rows(), lb = ld(b), lf = ld(f);
  if (n == 0 || m == 0) return;
  const cplx one = 1.0;
  const int count = parts(m, kTask / (4.0 * n * n));
  pfor(count, [&](std::int64_t q) {
    const int i = part(m, count, int(q)), w = part(m, count, int(q) + 1) - i;
    ztrsm_("R", "U", "N", "N", &w, &n, &one, f.data(), &lf, b.data() + i, &lb);
  });
}
template <Precision T>
void lu_update(const Matrix<T>& pan, const std::vector<int>& ipiv, int r, Matrix<T>& a) {
  const int w = pan.cols(), m = pan.rows() - w, n = a.cols(), la = ld(a), lp = ld(pan), i1 = 1;
  if (n == 0 || w == 0) return;
  const std::complex<T> one = 1.0, neg = -1.0;
  std::complex<T>* p = a.data() + r;
  of<T>(zlaswp_, claswp_)(&n, p, &la, &i1, &w, ipiv.data(), &i1);
  of<T>(ztrsm_, ctrsm_)("L", "L", "N", "U", &w, &n, &one, pan.data(), &lp, p, &la);
  if (m > 0) of<T>(zgemm_, cgemm_)("N", "N", &m, &n, &w, &neg, pan.data() + w, &lp, p, &la, &one, p + w, &la);
}
template <Precision T> void lu_left_upper(const Matrix<T>& f, Matrix<T>& b) {
  const int n = f.cols(), m = b.cols(), lf = ld(f), lb = ld(b);
  if (n == 0 || m == 0) return;
  const std::complex<T> one = 1.0;
  of<T>(ztrsm_, ctrsm_)("L", "U", "N", "N", &n, &m, &one, f.data(), &lf, b.data(), &lb);
}
void lu_solve(const Mat& f, const std::vector<int>& ipiv, Mat& b) {
  lu_left_lower(f, ipiv, b);
  lu_left_upper(f, b);
}

double norm2(const Mat& a) {
  if (a.empty()) return 0;
  Mat x(a.cols(), 1);
  for (int i = 0; i < a.cols(); i++) x(i, 0) = 1.0 + 0.5 * std::cos(double(i) * i);
  double s = 0;
  for (int it = 0; it < 12; it++) {
    const double nx = x.norm();
    if (nx == 0) return 0;
    for (int i = 0; i < x.rows(); i++) x(i, 0) /= nx;
    const Mat y = mul(a, x);
    s = y.norm();
    x = mul(a, y, 'C');
  }
  return s;
}

#define PH2_INSTANTIATE(T)                                                                                            \
  template class Matrix<T>;                                                                                           \
  template Matrix<T> rounded(Mat&&);                                                                                  \
  template Matrix<T> vcat(const Matrix<T>&, const Matrix<T>&);                                                        \
  template void gemm(char, char, std::complex<T>, const Matrix<T>&, const Matrix<T>&, std::complex<T>, Matrix<T>&);   \
  template Matrix<T> mul(const Matrix<T>&, const Matrix<T>&, char, char);                                             \
  template Gram gram(const Matrix<T>&, char);                                                                         \
  template Gram gram(const Matrix<T>&, const Gram&, char, Gram);                                                      \
  template RowId<T> row_id(const Matrix<T>&, double, double);                                                         \
  template Matrix<T> id_rows(const std::vector<int>&, const Matrix<T>&, int, int);                                    \
  template bool lu(Matrix<T>&, std::vector<int>&);                                                                    \
  template void lu_left_upper(const Matrix<T>&, Matrix<T>&);                                                          \
  template void lu_left_lower(const Matrix<T>&, const std::vector<int>&, Matrix<T>&);                                 \
  template void lu_update(const Matrix<T>&, const std::vector<int>&, int, Matrix<T>&);
PH2_INSTANTIATE(float)
PH2_INSTANTIATE(double)

}  // namespace ph2
