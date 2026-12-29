#include "dense.hpp"

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#ifdef __GLIBC__
#include <malloc.h>  // malloc_trim
#endif

extern "C" {
using ph2::cplx;
void zgemm_(const char*, const char*, const int*, const int*, const int*, const cplx*, const cplx*,
            const int*, const cplx*, const int*, const cplx*, cplx*, const int*);
void zgemv_(const char*, const int*, const int*, const cplx*, const cplx*, const int*, const cplx*, const int*,
            const cplx*, cplx*, const int*);
void ztrsm_(const char*, const char*, const char*, const char*, const int*, const int*, const cplx*,
            const cplx*, const int*, cplx*, const int*);
void zgeqp3_(const int*, const int*, cplx*, const int*, int*, cplx*, cplx*, const int*, double*, int*);
void zgeqrf_(const int*, const int*, cplx*, const int*, cplx*, cplx*, const int*, int*);
void zungqr_(const int*, const int*, const int*, cplx*, const int*, const cplx*, cplx*, const int*, int*);
void zlarft_(const char*, const char*, const int*, const int*, const cplx*, const int*, const cplx*, cplx*, const int*);
void zheevd_(const char*, const char*, const int*, cplx*, const int*, double*, cplx*, const int*,
             double*, const int*, int*, const int*, int*);
void zgesdd_(const char*, const int*, const int*, cplx*, const int*, double*, cplx*, const int*, cplx*, const int*,
             cplx*, const int*, double*, int*, int*);
void zgetrf_(const int*, const int*, cplx*, const int*, int*, int*);
void zlaswp_(const int*, cplx*, const int*, const int*, const int*, const int*, const int*);
void openblas_set_num_threads(int) __attribute__((weak));
}

namespace ph2 {

namespace {
std::atomic<std::int64_t> g_cur{0}, g_peak{0};

void require(int info, const char* what) {
  if (info != 0) throw std::runtime_error(std::string(what) + ": info " + std::to_string(info));
}
int ld(const Mat& a) { return std::max(1, a.rows()); }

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
void account(std::int64_t b) {
  const std::int64_t c = g_cur.fetch_add(b) + b;
  std::int64_t p = g_peak.load();
  while (c > p && !g_peak.compare_exchange_weak(p, c)) {}
}
void release() {
#ifdef __GLIBC__
  malloc_trim(0);
#endif
}
}  // namespace mem

Mat::Mat(int m, int n, bool zero) : m_(m), n_(n) {
  if (size() == 0) return;
  // malloc and a shift to 64 bytes: aligned_alloc leaves holes in the heap (tab:heap).
  const std::size_t bytes = std::size_t(size()) * sizeof(cplx);
  void* const raw = std::malloc(bytes + 64);
  if (!raw) throw std::bad_alloc();
  p_ = reinterpret_cast<cplx*>((reinterpret_cast<std::uintptr_t>(raw) / 64 + 1) * 64);
  reinterpret_cast<void**>(p_)[-1] = raw;
  mem::account(std::int64_t(bytes));
  if (zero) std::memset(static_cast<void*>(p_), 0, bytes);
}
Mat::Mat(const Mat& o) : Mat(o.m_, o.n_, false) {
  if (p_) std::memcpy(static_cast<void*>(p_), o.p_, std::size_t(size()) * sizeof(cplx));
}
Mat::~Mat() {
  if (!p_) return;
  mem::account(-size() * std::int64_t(sizeof(cplx)));
  std::free(reinterpret_cast<void**>(p_)[-1]);
}
void Mat::swap(Mat& o) noexcept {
  std::swap(m_, o.m_);
  std::swap(n_, o.n_);
  std::swap(p_, o.p_);
}
Mat Mat::identity(int n) {
  Mat a(n, n);
  for (int i = 0; i < n; i++) a(i, i) = 1.0;
  return a;
}
Mat Mat::block(int i, int j, int m, int n) const {
  Mat b(m, n, false);
  for (int c = 0; c < n && m > 0; c++) std::copy_n(col(j + c) + i, m, b.col(c));
  return b;
}
void Mat::set(int i, int j, const Mat& b) {
  for (int c = 0; c < b.n_ && b.m_ > 0; c++) std::copy_n(b.col(c), b.m_, col(j + c) + i);
}
void Mat::add(int i, int j, const Mat& b) {
  for (int c = 0; c < b.n_; c++)
    for (int r = 0; r < b.m_; r++) col(j + c)[i + r] += b(r, c);
}
Mat Mat::adjoint() const {
  Mat b(n_, m_, false);
  for (int j = 0; j < n_; j++)
    for (int i = 0; i < m_; i++) b(j, i) = std::conj((*this)(i, j));
  return b;
}
double Mat::norm() const {
  double s = 0;
  for (std::int64_t i = 0; i < size(); i++) s += std::norm(p_[i]);
  return std::sqrt(s);
}

Mat hcat(const Mat& a, const Mat& b) {
  Mat c(std::max(a.rows(), b.rows()), a.cols() + b.cols(), false);
  c.set(0, 0, a);
  c.set(0, a.cols(), b);
  return c;
}
Mat vcat(const Mat& a, const Mat& b) {
  Mat c(a.rows() + b.rows(), std::max(a.cols(), b.cols()), false);
  c.set(0, 0, a);
  c.set(a.rows(), 0, b);
  return c;
}

void gemm(char ta, char tb, cplx alpha, const Mat& a, const Mat& b, cplx beta, Mat& c) {
  const int m = c.rows(), n = c.cols(), k = ta == 'N' ? a.cols() : a.rows();
  if ((ta == 'N' ? a.rows() : a.cols()) != m || (tb == 'N' ? b.cols() : b.rows()) != n ||
      (tb == 'N' ? b.rows() : b.cols()) != k)
    throw std::logic_error("gemm: size mismatch");
  if (m == 0 || n == 0) return;
  if (k == 0) {
    if (beta != 1.0) for (std::int64_t i = 0; i < c.size(); i++) c.data()[i] *= beta;
    return;
  }
  const int la = ld(a), lb = ld(b), lc = ld(c), one = 1;
  if (n == 1 && tb == 'N') {
    const int ma = a.rows(), na = a.cols();
    zgemv_(&ta, &ma, &na, &alpha, a.data(), &la, b.data(), &one, &beta, c.data(), &one);
    return;
  }
  // Square tiles of c with kTask flops.
  const double side = 8.0 * m * n * k < 2 * kTask ? INT_MAX : std::sqrt(kTask / (8.0 * k));
  const int pm = parts(m, side), pn = parts(n, side);
  pfor(std::int64_t(pm) * pn, [&](std::int64_t q) {
    const int i = part(m, pm, int(q % pm)), j = part(n, pn, int(q / pm));
    const int mi = part(m, pm, int(q % pm) + 1) - i, nj = part(n, pn, int(q / pm) + 1) - j;
    zgemm_(&ta, &tb, &mi, &nj, &k, &alpha, ta == 'N' ? a.data() + i : a.col(i), &la, tb == 'N' ? b.col(j) : b.data() + j,
           &lb, &beta, c.col(j) + i, &lc);
  });
}
Mat mul(const Mat& a, const Mat& b, char ta, char tb) {
  Mat c(ta == 'N' ? a.rows() : a.cols(), tb == 'N' ? b.cols() : b.rows());
  gemm(ta, tb, 1.0, a, b, 0.0, c);
  return c;
}

void hermitise(Mat& a) {
  for (int j = 0; j < a.cols(); j++) {
    a(j, j) = a(j, j).real();
    for (int i = j + 1; i < a.rows(); i++) a(j, i) = std::conj(a(i, j));
  }
}
Mat pack_herm(const Mat& a) {
  const int n = a.cols();
  const std::int64_t len = std::int64_t(n) * (n + 1) / 2;
  if (len > INT_MAX) throw std::runtime_error("pack_herm: matrix too large");
  Mat v(int(len), 1, false);
  cplx* p = v.data();
  for (int j = 0; j < n; j++) p = std::copy(a.col(j) + j, a.col(j) + n, p);
  return v;
}
Mat unpack_herm(const Mat& v) {
  const int n = int((std::sqrt(8.0 * double(v.size()) + 1) - 1) / 2 + 0.5);
  Mat a(n, n, false);
  const cplx* p = v.data();
  for (int j = 0; j < n; j++, p += n - j + 1) std::copy_n(p, n - j, a.col(j) + j);
  hermitise(a);
  return a;
}

Mat sum_herm(int n, const std::vector<const Mat*>& v) {
  Mat a(n, n);
  const int count = parts(n, kTile);
  pfor(count, [&](std::int64_t q) {
    for (const Mat* m : v)
      for (int j = part(n, count, int(q)); j < part(n, count, int(q) + 1); j++) {
        const cplx* p = m->rows() == n && m->cols() == n ? m->col(j) : m->data() + std::int64_t(j) * (2 * n - j - 1) / 2;
        for (int i = j; i < n; i++) a(i, j) += p[i];
      }
  });
  hermitise(a);
  return a;
}

RowId row_id(const Mat& a, double tol, double floor) {
  const int m = a.rows(), n = a.cols(), k = std::min(m, n);
  RowId out;
  if (k == 0) {
    out.p = Mat(m, 0);
    return out;
  }
  // QR with column pivoting of a^H: the pivots are rows of a.
  Mat h = a.adjoint();
  std::vector<int> jp(m, 0);
  std::vector<cplx> tau(k);
  std::vector<double> rw(2 * std::size_t(m));
  int info = 0, lw = -1;
  cplx q;
  zgeqp3_(&n, &m, h.data(), &n, jp.data(), tau.data(), &q, &lw, rw.data(), &info);
  lw = int(q.real());
  std::vector<cplx> w(lw);
  zgeqp3_(&n, &m, h.data(), &n, jp.data(), tau.data(), w.data(), &lw, rw.data(), &info);
  require(info, "zgeqp3");
  int r = 0;
  out.cut = std::max(tol * std::abs(h(0, 0)), floor);
  while (r < k && std::abs(h(r, r)) > out.cut) r++;
  Mat t = h.block(0, r, r, m - r);
  if (r > 0 && m > r) {
    const Mat r11 = h.block(0, 0, r, r);
    const int nr = m - r;
    const cplx one = 1.0;
    ztrsm_("L", "U", "N", "N", &r, &nr, &one, r11.data(), &r, t.data(), &r);
  }
  out.p = Mat(m, r);
  out.piv.resize(r);
  for (int i = 0; i < r; i++) {
    out.piv[i] = jp[i] - 1;
    out.p(jp[i] - 1, i) = 1.0;
  }
  for (int j = r; j < m; j++)
    for (int i = 0; i < r; i++) out.p(jp[j] - 1, i) = std::conj(t(i, j - r));
  return out;
}

void herm_eig(const Mat& a, std::vector<double>& lam, Mat& w) {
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

bool lu(Mat& a, std::vector<int>& ipiv) {
  const int m = a.rows(), n = a.cols(), la = ld(a);
  ipiv.assign(std::min(m, n), 0);
  if (a.empty()) return true;
  int info = 0;
  zgetrf_(&m, &n, a.data(), &la, ipiv.data(), &info);
  if (info < 0) require(info, "zgetrf");
  return info == 0;
}
void lu_left_lower(const Mat& f, const std::vector<int>& ipiv, Mat& b) {
  const int n = int(ipiv.size()), m = b.cols(), lb = ld(b), lf = ld(f), i1 = 1;
  if (n == 0 || m == 0) return;
  const cplx one = 1.0;
  const int count = parts(m, kTask / (4.0 * n * n));
  pfor(count, [&](std::int64_t q) {
    const int j = part(m, count, int(q)), w = part(m, count, int(q) + 1) - j;
    zlaswp_(&w, b.col(j), &lb, &i1, &n, ipiv.data(), &i1);
    ztrsm_("L", "L", "N", "U", &n, &w, &one, f.data(), &lf, b.col(j), &lb);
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
void lu_update(const Mat& pan, const std::vector<int>& ipiv, int r, Mat& a) {
  const int w = pan.cols(), m = pan.rows() - w, n = a.cols(), la = ld(a), lp = ld(pan), i1 = 1;
  if (n == 0 || w == 0) return;
  const cplx one = 1.0, neg = -1.0;
  cplx* p = a.data() + r;
  zlaswp_(&n, p, &la, &i1, &w, ipiv.data(), &i1);
  ztrsm_("L", "L", "N", "U", &w, &n, &one, pan.data(), &lp, p, &la);
  if (m > 0) zgemm_("N", "N", &m, &n, &w, &neg, pan.data() + w, &lp, p, &la, &one, p + w, &la);
}
void lu_solve(const Mat& f, const std::vector<int>& ipiv, Mat& b) {
  const int n = f.cols(), m = b.cols(), lf = ld(f), lb = ld(b);
  if (n == 0 || m == 0) return;
  lu_left_lower(f, ipiv, b);
  const cplx one = 1.0;
  ztrsm_("L", "U", "N", "N", &n, &m, &one, f.data(), &lf, b.data(), &lb);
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

void set_blas_threads(int n) {
  if (openblas_set_num_threads) openblas_set_num_threads(n);
}

void pfor(std::int64_t n, const std::function<void(std::int64_t)>& f) {
  if (n <= 0) return;
  if (n == 1) return f(0);  // a loop inside f can use all threads
  std::exception_ptr err;
  const auto run = [&](std::int64_t i) {
    try {
      f(i);
    } catch (...) {
#pragma omp critical(ph2_pfor)
      if (!err) err = std::current_exception();
    }
  };
  if (omp_in_parallel()) {
    // libgomp runs all tasks on 1 thread if more than 64 per thread are open.
    const std::int64_t tasks = std::min<std::int64_t>(n, 8 * omp_get_num_threads());
#pragma omp taskloop num_tasks(tasks) shared(run)
    for (std::int64_t i = 0; i < n; i++) run(i);
  } else {
#pragma omp parallel for schedule(dynamic, 1)
    for (std::int64_t i = 0; i < n; i++) run(i);
  }
  if (err) std::rethrow_exception(err);
}
void pdo(bool split, const std::vector<std::function<void()>>& f) {
  if (split) return pfor(std::int64_t(f.size()), [&](std::int64_t i) { f[i](); });
  for (const auto& g : f) g();
}

}  // namespace ph2
