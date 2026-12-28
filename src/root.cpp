#include "root.hpp"

#include <algorithm>

namespace ph2 {

RootLu::RootLu(MPI_Comm c, int n, int tile) : comm_(c), n_(n), nb_(std::max(1, tile)) {
  MPI_Comm_rank(c, &rank_);
  MPI_Comm_size(c, &procs_);
  a_.resize(tiles());
  piv_.resize(tiles());
  for (int k = 0; k < tiles(); k++)
    if (home(k) == rank_) a_[k] = Mat(n, width(k));
}

void RootLu::add(int i, int j, const Mat& b) {
  for (int c = 0; c < b.cols(); c++) {
    const int k = tile_of(j + c);
    if (home(k) == rank_) a_[k].add(i, j + c - begin(k), b.block(0, c, b.rows(), 1));
  }
}

namespace {
void bcast(MPI_Comm c, int root, Mat& m, CommStats& st, int procs) {
  if (procs == 1) return;
  const double t0 = MPI_Wtime();
  MPI_Bcast(m.data(), int(m.size()), MPI_C_DOUBLE_COMPLEX, root, c);
  st.seconds += MPI_Wtime() - t0;
  st.rounds++;
  int me;
  MPI_Comm_rank(c, &me);
  if (me == root) st.bytes += m.size() * std::int64_t(sizeof(cplx)), st.messages++;
}
void swap_rows(Mat& a, int off, const std::vector<int>& p) {
  for (int j = 0; j < a.cols(); j++)
    for (std::size_t i = 0; i < p.size(); i++) std::swap(a.col(j)[off + int(i)], a.col(j)[off + p[i] - 1]);
}
}  // namespace

// Right-looking LU.  The tile update calls do not depend on the process count: equal bits for any P.
void RootLu::factor(CommStats& st) {
  for (int k = 0; k < tiles(); k++) {
    const int r = begin(k), w = width(k), m = n_ - r;
    Mat pan(m, w, false);
    piv_[k].assign(w, 0);
    int ok = 1;
    if (home(k) == rank_) {
      pan = a_[k].block(r, 0, m, w);
      ok = lu(pan, piv_[k]);
      a_[k].set(r, 0, pan);
    }
    bcast(comm_, home(k), pan, st, procs_);
    MPI_Bcast(piv_[k].data(), w, MPI_INT, home(k), comm_);
    MPI_Bcast(&ok, 1, MPI_INT, home(k), comm_);
    if (!ok) throw std::runtime_error("root LU: singular matrix");
    const Mat l11 = pan.block(0, 0, w, w), l21 = pan.block(w, 0, m - w, w);
    std::vector<int> mine;
    for (int j = 0; j < tiles(); j++)
      if (home(j) == rank_ && j != k) mine.push_back(j);
    pfor(std::int64_t(mine.size()), [&](std::int64_t i) {
      Mat& a = a_[mine[i]];
      if (mine[i] < k) {
        swap_rows(a, r, piv_[k]);
        return;
      }
      Mat t = a.block(r, 0, m, a.cols());
      swap_rows(t, 0, piv_[k]);
      Mat u = t.block(0, 0, w, a.cols()), s = t.block(w, 0, m - w, a.cols());
      std::vector<int> id(w);
      for (int q = 0; q < w; q++) id[q] = q + 1;
      lu_left_lower(l11, id, u);
      gemm('N', 'N', -1.0, l21, u, 1.0, s);
      a.set(r, 0, u);
      a.set(r + w, 0, s);
    });
  }
}

void RootLu::solve(Mat& b, CommStats& st) const {
  const int nr = b.cols();
  for (int k = 0; k < tiles(); k++) swap_rows(b, begin(k), piv_[k]);
  for (int pass : {0, 1})
    for (int q = 0; q < tiles(); q++) {
      const int k = pass ? tiles() - 1 - q : q, r = begin(k), w = width(k);
      // The tile owner solves its diagonal block and sends the solution with the update.
      const int lo = pass ? 0 : r + w, m = pass ? r : n_ - r - w;
      Mat msg(w + m, nr);
      if (home(k) == rank_) {
        const Mat f = a_[k].block(r, 0, w, w);
        Mat x = b.block(r, 0, w, nr);
        std::vector<int> id(w);
        for (int i = 0; i < w; i++) id[i] = i + 1;
        if (pass) {
          Mat g(w, w);  // x = U^-1 x through the right-sided kernel on the adjoint form
          for (int i = 0; i < w; i++) g(i, i) = 1.0;
          lu_right_upper(f, g);
          x = mul(g, x);
        } else {
          lu_left_lower(f, id, x);
        }
        msg.set(0, 0, x);
        msg.set(w, 0, mul(a_[k].block(lo, 0, m, w), x));
      }
      bcast(comm_, home(k), msg, st, procs_);
      b.set(r, 0, msg.block(0, 0, w, nr));
      for (int j = 0; j < nr; j++)
        for (int i = 0; i < m; i++) b(lo + i, j) -= msg(w + i, j);
    }
}

std::int64_t RootLu::bytes() const {
  std::int64_t s = 0;
  for (const Mat& m : a_) s += m.size();
  return s * std::int64_t(sizeof(cplx));
}

}  // namespace ph2
