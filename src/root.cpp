#include "root.hpp"

#include <algorithm>
#include <numeric>

#include "threads.hpp"

namespace ph2 {

template <Precision T> RootLu<T>::RootLu(MPI_Comm c, int n, int tile) : comm_(c), n_(n), nb_(std::max(1, tile)) {
  MPI_Comm_rank(c, &rank_);
  MPI_Comm_size(c, &procs_);
  a_.resize(tiles());
  piv_.resize(tiles());
  for (int k = 0; k < tiles(); k++)
    if (home(k) == rank_) a_[k] = Matrix<T>(n, width(k));
}

template <Precision T> std::vector<int> RootLu<T>::processes_of(int j, int n) const {
  std::vector<int> v;
  if (n > 0)
    for (int k = tile_of(j); k <= tile_of(j + n - 1); k++) v.push_back(home(k));
  return v;
}
template <Precision T> void RootLu<T>::add(int i, int j, const Matrix<T>& b) {
  for (int c = 0; c < b.cols(); c++) {
    const int k = tile_of(j + c);
    if (home(k) == rank_) a_[k].add(i, j + c - begin(k), b.block(0, c, b.rows(), 1));
  }
}

namespace {
// Swaps row off + i with row off + p[i] - 1, ascending i: p of LAPACK counts from 1.
template <Precision T> void swap_rows(Matrix<T>& a, int off, const std::vector<int>& p) {
  for (int j = 0; j < a.cols(); j++)
    for (std::size_t i = 0; i < p.size(); i++) std::swap(a.col(j)[off + int(i)], a.col(j)[off + p[i] - 1]);
}
}  // namespace

template <Precision T> void RootLu<T>::broadcast(int from, Matrix<T>& m, CommStats& st) const {
  if (procs_ == 1) return;
  const Timer timer{st.seconds};
  share_from(comm_, from, m);
  if (rank_ == from) st.bytes += m.size() * std::int64_t(sizeof(std::complex<T>)), st.messages++;
}

// Right-looking LU.  The tile update calls do not depend on the process count: equal bits for any P.  (sec:root)
template <Precision T> void RootLu<T>::factor(CommStats& st) {
  for (int k = 0; k < tiles(); k++) {
    const int r = begin(k), w = width(k), m = n_ - r;
    Matrix<T> pan(m, w, false);
    piv_[k].assign(w, 0);
    int ok = 1;
    if (home(k) == rank_) pfor(1, [&](std::int64_t) {
      pan = a_[k].block(r, 0, m, w);
      ok = lu(pan, piv_[k]);
      a_[k].set(r, 0, pan);
    });
    broadcast(home(k), pan, st);
    MPI_Bcast(piv_[k].data(), w, MPI_INT, home(k), comm_);
    MPI_Bcast(&ok, 1, MPI_INT, home(k), comm_);
    if (!ok) throw CollectiveError("root LU: singular matrix");
    std::vector<int> mine;
    for (int j = 0; j < tiles(); j++)
      if (home(j) == rank_ && j != k) mine.push_back(j);
    pfor_each(mine, [&](int j) {
      if (j < k) swap_rows(a_[j], r, piv_[k]);
      else lu_update(pan, piv_[k], r, a_[j]);
    });
  }
}

// 1 step of a sweep: x = tile k of the solution goes from its home to all processes.
template <Precision T>
void RootLu<T>::subtract_tile(int k, const Matrix<T>& x, int lo, int m, Matrix<T>& b, CommStats& st) const {
  const int w = width(k);
  Matrix<T> message(w + m, b.cols());
  if (home(k) == rank_) pfor(1, [&](std::int64_t) {
    message.set(0, 0, x);
    message.set(w, 0, mul(a_[k].block(lo, 0, m, w), x));
  });
  broadcast(home(k), message, st);
  b.set(begin(k), 0, message.block(0, 0, w, b.cols()));
  for (int j = 0; j < b.cols(); j++)
    for (int i = 0; i < m; i++) b(lo + i, j) -= message(w + i, j);
}

// L z = P b, then U x = z.
template <Precision T> void RootLu<T>::solve(Matrix<T>& b, CommStats& st) const {
  for (int k = 0; k < tiles(); k++) swap_rows(b, begin(k), piv_[k]);
  for (int k = 0; k < tiles(); k++) {
    const int r = begin(k), w = width(k);
    Matrix<T> x;
    if (home(k) == rank_) pfor(1, [&](std::int64_t) {
      std::vector<int> no_swap(w);
      std::iota(no_swap.begin(), no_swap.end(), 1);
      x = b.block(r, 0, w, b.cols());
      lu_left_lower(a_[k].block(r, 0, w, w), no_swap, x);
    });
    subtract_tile(k, x, r + w, n_ - r - w, b, st);
  }
  for (int k = tiles() - 1; k >= 0; k--) {
    const int r = begin(k), w = width(k);
    Matrix<T> x;
    if (home(k) == rank_) pfor(1, [&](std::int64_t) {
      x = b.block(r, 0, w, b.cols());
      lu_left_upper(a_[k].block(r, 0, w, w), x);
    });
    subtract_tile(k, x, 0, r, b, st);
  }
}

template <Precision T> std::int64_t RootLu<T>::bytes() const {
  std::int64_t s = 0;
  for (const Matrix<T>& m : a_) s += m.size();
  return s * std::int64_t(sizeof(std::complex<T>));
}

template class RootLu<float>;
template class RootLu<double>;

}  // namespace ph2
