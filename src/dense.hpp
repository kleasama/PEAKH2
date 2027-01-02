// Dense column-major complex matrix with a byte account, and the BLAS/LAPACK calls of the solver.
#pragma once
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ph2 {

using cplx = std::complex<double>;

namespace mem {
std::int64_t current();
std::int64_t peak();
void reset_peak();
void release();  // gives the free heap pages back to the system
// The same, if b new bytes can make the process larger than it ever was and its free pages and other memory are above
// 1/4 of the matrices.  Call it before a loop over threads: there a release needs 5 times the time.  (sec:cost)
void make_room(std::int64_t b);
void account(std::int64_t bytes);  // memory outside Mat: > 0 new, < 0 free
}  // namespace mem

class Mat {
 public:
  Mat() = default;
  Mat(int m, int n, bool zero = true);
  Mat(const Mat& o);
  Mat(Mat&& o) noexcept { swap(o); }
  Mat& operator=(Mat o) noexcept { swap(o); return *this; }
  ~Mat();
  int rows() const { return m_; }
  int cols() const { return n_; }
  std::int64_t size() const { return std::int64_t(m_) * n_; }
  bool empty() const { return size() == 0; }
  cplx* data() { return p_; }
  const cplx* data() const { return p_; }
  cplx* col(int j) { return p_ + std::int64_t(m_) * j; }
  const cplx* col(int j) const { return p_ + std::int64_t(m_) * j; }
  cplx& operator()(int i, int j) { check(i, j, 1, 1); return col(j)[i]; }
  const cplx& operator()(int i, int j) const { check(i, j, 1, 1); return col(j)[i]; }

  static Mat identity(int n);
  Mat block(int i, int j, int m, int n) const;            // copy
  void set(int i, int j, const Mat& b);                   // *this(i.., j..) = b
  void add(int i, int j, const Mat& b);                   // *this(i.., j..) += b
  Mat adjoint() const;
  double norm() const;                                    // Frobenius

 private:
  // Sanitizer build: an error if the m x n entries at (i, j) are not all in the matrix.  AddressSanitizer misses many
  // accesses to std::complex, and each access to a wrong column.
#ifdef __SANITIZE_ADDRESS__
  void check(int i, int j, int m, int n) const {
    if (i < 0 || j < 0 || m < 0 || n < 0 || i > m_ - m || j > n_ - n)
      throw std::out_of_range("Mat: entry out of range");
  }
#else
  void check(int, int, int, int) const {}
#endif
  void swap(Mat& o) noexcept;
  int m_ = 0, n_ = 0;
  cplx* p_ = nullptr;
};

Mat hcat(const Mat& a, const Mat& b);
Mat vcat(const Mat& a, const Mat& b);

// c = alpha op(a) op(b) + beta c;  op: 'N' or 'C'.  A large product runs as parallel tiles.  The tiles depend on
// the sizes only, so the bits do not depend on the number of threads.  (eq:tiles)
void gemm(char ta, char tb, cplx alpha, const Mat& a, const Mat& b, cplx beta, Mat& c);
Mat mul(const Mat& a, const Mat& b, char ta = 'N', char tb = 'N');

// Hermitian matrices: copy the lower triangle to the upper one; lower triangle as 1 column and back.
void hermitise(Mat& a);
Mat pack_herm(const Mat& a);
Mat unpack_herm(const Mat& v);
// Sum of packed Hermitian n x n matrices in the given order.
Mat sum_herm(int n, const std::vector<const Mat*>& v);

// Row interpolative decomposition a ~= p a(piv, :), |R_ii| > cut = max(tol |R_00|, floor).  (eq:rank, eq:id)
struct RowId {
  std::vector<int> piv, order;  // order: piv, then the other rows
  Mat rest;                     // p(order, :) = [I; rest]
  double cut = 0;
};
RowId row_id(const Mat& a, double tol, double floor = 0);
// Rows first to first + m - 1 of p.
Mat id_rows(const std::vector<int>& order, const Mat& rest, int first, int m);

// Hermitian eigen-decomposition a = w diag(lam) w^H, lam ascending.
void herm_eig(const Mat& a, std::vector<double>& lam, Mat& w);

// Singular values of a square matrix a = x diag(s) y^H, ascending.
void svd(const Mat& a, Mat& x, std::vector<double>& s, Mat& y);

// Thin QR a = q r of an m x n matrix: q is m x k, r is k x n (upper trapezoid), k = min(m, n).
void qr_thin(const Mat& a, Mat& q, Mat& r);

// Orthonormal complement (n x (n - k)) of the span of q (n x k, orthonormal columns).  (eq:wy)
Mat complement(const Mat& q);

// In-place LU with partial pivoting; false if a pivot is exactly 0.
bool lu(Mat& a, std::vector<int>& ipiv);
void lu_solve(const Mat& f, const std::vector<int>& ipiv, Mat& b);
void lu_left_upper(const Mat& f, Mat& b);  // b = U^-1 b
// b = L^-1 P b (unit lower) and b = b U^-1 of a square LU factor; parallel over parts of b.
void lu_left_lower(const Mat& f, const std::vector<int>& ipiv, Mat& b);
void lu_right_upper(const Mat& f, Mat& b);
// Right-looking step on the rows r.. of a: row swaps, triangular solve and update with the factored panel.
void lu_update(const Mat& panel, const std::vector<int>& ipiv, int r, Mat& a);

double norm2(const Mat& a);  // largest singular value, power iteration, 1 % level

}  // namespace ph2
