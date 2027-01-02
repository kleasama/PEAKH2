// Dense column-major complex matrix with a byte account, and the BLAS/LAPACK calls of the solver.
#pragma once
#include <complex>
#include <concepts>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ph2 {

using cplx = std::complex<double>;
// Real type of a complex matrix.
template <class T> concept Precision = std::same_as<T, float> || std::same_as<T, double>;

namespace mem {
std::int64_t current();
std::int64_t peak();
void reset_peak();
void release();  // gives the free heap pages back to the system
// The same, if b new bytes can make the process larger than it ever was and its free pages and other memory are above
// 1/4 of the matrices.  Call it before a loop over threads: there a release needs 5 times the time.  (sec:cost)
void make_room(std::int64_t b);
void account(std::int64_t bytes);  // memory outside Matrix: > 0 new, < 0 free
}  // namespace mem

template <Precision T>
class Matrix {
 public:
  using Entry = std::complex<T>;
  Matrix() = default;
  Matrix(int m, int n, bool zero = true);
  Matrix(const Matrix& o);
  Matrix(Matrix&& o) noexcept { swap(o); }
  Matrix& operator=(Matrix o) noexcept { swap(o); return *this; }
  ~Matrix();
  int rows() const { return m_; }
  int cols() const { return n_; }
  std::int64_t size() const { return std::int64_t(m_) * n_; }
  bool empty() const { return size() == 0; }
  Entry* data() { return p_; }
  const Entry* data() const { return p_; }
  Entry* col(int j) { return p_ + std::int64_t(m_) * j; }
  const Entry* col(int j) const { return p_ + std::int64_t(m_) * j; }
  Entry& operator()(int i, int j) { check(i, j, 1, 1); return col(j)[i]; }
  const Entry& operator()(int i, int j) const { check(i, j, 1, 1); return col(j)[i]; }

  static Matrix identity(int n);
  Matrix block(int i, int j, int m, int n) const;         // copy
  void set(int i, int j, const Matrix& b);                // *this(i.., j..) = b
  void add(int i, int j, const Matrix& b);                // *this(i.., j..) += b
  Matrix adjoint() const;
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
  void swap(Matrix& o) noexcept;
  int m_ = 0, n_ = 0;
  Entry* p_ = nullptr;
};

using Mat = Matrix<double>;  // entries of a kernel, vectors of the user, Grams, work on a pivot box

// Only these functions change the precision.  A matrix in double stays as it is, without a copy.  (tab:precision)
inline const Mat& in_double(const Mat& a) { return a; }
inline Mat in_double(Mat&& a) { return std::move(a); }
Mat in_double(const Matrix<float>& a);
template <Precision T> Matrix<T> rounded(Mat&& a);

Mat hcat(const Mat& a, const Mat& b);
template <Precision T> Matrix<T> vcat(const Matrix<T>& a, const Matrix<T>& b);

// c = alpha op(a) op(b) + beta c;  op: 'N' or 'C'.  A large product runs as parallel tiles.  The tiles depend on
// the sizes only, so the bits do not depend on the number of threads.  (eq:tiles)
template <Precision T>
void gemm(char ta, char tb, typename Matrix<T>::Entry alpha, const Matrix<T>& a, const Matrix<T>& b,
          typename Matrix<T>::Entry beta, Matrix<T>& c);
template <Precision T> Matrix<T> mul(const Matrix<T>& a, const Matrix<T>& b, char ta = 'N', char tb = 'N');

// Gram matrix.  Its eigenvalues are squares of singular values and the cuts are squares of a tolerance, but a Gram in
// single has no digits below 6e-8 of the largest eigenvalue.  So it is in double, and only gram() makes it: a matrix
// does not convert to it.  (eq:gramdigits)
struct Gram : Mat {
  using Mat::Mat;
  void add(const Gram& b) { Mat::add(0, 0, b); }  // no other matrix
};
// F F^* (side 'N') or F^* F ('C').
template <Precision T> Gram gram(const Matrix<T>& f, char side);
// sum + F W F^* or F^* W F; an empty sum is 0.
template <Precision T> Gram gram(const Matrix<T>& f, const Gram& w, char side, Gram sum = {});
// Copies the lower triangle to the upper one; lower triangle as 1 column and back.
void hermitise(Mat& a);
Mat pack_herm(const Gram& a);
Gram unpack_herm(const Mat& v);
// Sum of packed n x n Grams in the given order.
Gram sum_herm(int n, const std::vector<const Mat*>& v);
// Eigen-decomposition a = w diag(lam) w^H, lam ascending.
void herm_eig(const Gram& a, std::vector<double>& lam, Mat& w);

// Row interpolative decomposition a ~= p a(piv, :), |R_ii| > cut = max(tol |R_00|, floor).  (eq:rank, eq:id)
template <Precision T>
struct RowId {
  std::vector<int> piv, order;  // order: piv, then the other rows
  Matrix<T> rest;               // p(order, :) = [I; rest]
  double cut = 0;
};
template <Precision T> RowId<T> row_id(const Matrix<T>& a, double tol, double floor = 0);
// Rows first to first + m - 1 of p.
template <Precision T> Matrix<T> id_rows(const std::vector<int>& order, const Matrix<T>& rest, int first, int m);

// Singular values of a square matrix a = x diag(s) y^H, ascending.
void svd(const Mat& a, Mat& x, std::vector<double>& s, Mat& y);

// Thin QR a = q r of an m x n matrix: q is m x k, r is k x n (upper trapezoid), k = min(m, n).
void qr_thin(const Mat& a, Mat& q, Mat& r);

// Orthonormal complement (n x (n - k)) of the span of q (n x k, orthonormal columns).  (eq:wy)
Mat complement(const Mat& q);

// In-place LU with partial pivoting; false if a pivot is exactly 0.
template <Precision T> bool lu(Matrix<T>& a, std::vector<int>& ipiv);
void lu_solve(const Mat& f, const std::vector<int>& ipiv, Mat& b);
template <Precision T> void lu_left_upper(const Matrix<T>& f, Matrix<T>& b);  // b = U^-1 b
// b = L^-1 P b (unit lower) and b = b U^-1 of a square LU factor; parallel over parts of b.
template <Precision T> void lu_left_lower(const Matrix<T>& f, const std::vector<int>& ipiv, Matrix<T>& b);
void lu_right_upper(const Mat& f, Mat& b);
// Right-looking step on the rows r.. of a: row swaps, triangular solve and update with the factored panel.
template <Precision T>
void lu_update(const Matrix<T>& panel, const std::vector<int>& ipiv, int r, Matrix<T>& a);

double norm2(const Mat& a);  // largest singular value, power iteration, 1 % level

}  // namespace ph2
