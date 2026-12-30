#include "root.hpp"

#include <algorithm>

#include "threads.hpp"

namespace ph2 {

RootLu::RootLu(MPI_Comm c, int n, int tile) : comm_(c), n_(n), nb_(std::max(1, tile)) {
  MPI_Comm_rank(c, &rank_);
  MPI_Comm_size(c, &procs_);
  a_.resize(tiles());
  piv_.resize(tiles());
  for (int k = 0; k < tiles(); k++)
    if (home(k) == rank_) a_[k] = Mat(n, width(k));
}

std::vector<int> RootLu::processes_of(int j, int n) const {
  std::vector<int> v;
  if (n > 0)
    for (int k = tile_of(j); k <= tile_of(j + n - 1); k++) v.push_back(home(k));
  return v;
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
  const Timer timer{st.seconds};
  share_from(c, root, m);
  int me;
  MPI_Comm_rank(c, &me);
  if (me == root) st.bytes += m.size() * std::int64_t(sizeof(cplx)), st.messages++;
}
void swap_rows(Mat& a, int off, const std::vector<int>& p) {
  for (int j = 0; j < a.cols(); j++)
    for (std::size_t i = 0; i < p.size(); i++) std::swap(a.col(j)[off + int(i)], a.col(j)[off + p[i] - 1]);
}
}  // namespace

// Right-looking LU.  The tile update calls do not depend on the process count: equal bits for any P.  (sec:root)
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
    if (!ok) throw CollectiveError("root LU: singular matrix");
    for (int i = 0; i < w; i++) lo_ = std::min(lo_, std::abs(pan(i, i))), hi_ = std::max(hi_, std::abs(pan(i, i)));
    std::vector<int> mine;
    for (int j = 0; j < tiles(); j++)
      if (home(j) == rank_ && j != k) mine.push_back(j);
    pfor_each(mine, [&](int j) {
      if (j < k) swap_rows(a_[j], r, piv_[k]);
      else lu_update(pan, piv_[k], r, a_[j]);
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
          Mat g = Mat::identity(w);  // g = U^-1, x = g x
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
