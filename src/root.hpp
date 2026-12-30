// Dense LU with partial pivoting of the root system: column tiles, block-cyclic over the processes.
#pragma once
#include <mpi.h>

#include <algorithm>
#include <vector>

#include "comm.hpp"

namespace ph2 {

class RootLu {
 public:
  RootLu(MPI_Comm c, int n, int tile);
  int size() const { return n_; }
  int tiles() const { return n_ == 0 ? 0 : (n_ - 1) / nb_ + 1; }
  int tile_of(int col) const { return col / nb_; }
  int home(int tile) const { return tile % procs_; }
  int begin(int tile) const { return tile * nb_; }
  int width(int tile) const { return std::min(nb_, n_ - tile * nb_); }
  // Home of each tile that holds some of the columns j to j + n - 1, in the order of the tiles.
  std::vector<int> processes_of(int j, int n) const;
  // a(i.., j..) += b for the columns that this process owns.
  void add(int i, int j, const Mat& b);
  void factor(CommStats& st);
  void solve(Mat& b, CommStats& st) const;  // b: n x nrhs, the same on all processes
  std::int64_t bytes() const;
  double pivot_ratio() const { return n_ > 0 ? lo_ / hi_ : 1; }  // min |U_kk| / max |U_kk|

 private:
  void broadcast(int from, Mat& m, CommStats& st) const;
  // x: tile k of the solution, at its home.  b(tile k) = x; b(lo + i, :) -= A(lo + i, tile k) x for i < m.
  void subtract_tile(int k, const Mat& x, int lo, int m, Mat& b, CommStats& st) const;

  MPI_Comm comm_;
  int rank_ = 0, procs_ = 1, n_ = 0, nb_ = 1;
  double lo_ = 1e300, hi_ = 0;
  std::vector<Mat> a_;                 // local tiles (n x width), empty if remote
  std::vector<std::vector<int>> piv_;  // per tile, on all processes
};

}  // namespace ph2
