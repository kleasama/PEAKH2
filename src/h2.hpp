// H2-matrix: nested bases, near and coupling blocks; build by nested ID, Gram recompression, product.
#pragma once
#include <mpi.h>

#include <string>
#include <vector>

#include "comm.hpp"
#include "kernel.hpp"
#include "tree.hpp"

namespace ph2 {

struct Options {
  double eps = 1e-4;       // target tolerance
  double eta = 2;          // admissibility: far if max diameter <= eta * distance
  int nleaf = 50;
  double id_factor = 20;   // ID tolerance = eps / id_factor
  double sample = 1;       // scale of the far-field sample size
  double gap = 0;          // gap-snap split (0: pure rank-median)
  double guard = 1e-8;     // smallest pivot ratio of A_RR before the common-basis fallback
  double screen = 200;     // skip a Schur update with |G| |H| <= eps * scale / screen (0: never skip)
  int root_tile = 96;      // column tile of the distributed root LU
  bool keep_h2 = false;    // keep near and coupling blocks for products after the LU
  bool trace = false;      // record the Schur updates for the replay model
};

struct Stats {
  double t_symbolic = 0, t_sample = 0, t_id = 0, t_coup = 0, t_near = 0, t_recomp = 0;
  double t_gram = 0, t_pivot = 0, t_panel = 0, t_update = 0, t_level = 0, t_root = 0, t_factor = 0, t_solve = 0;
  CommStats c_build, c_factor, c_solve;
  std::int64_t entries = 0;                              // matrix entries evaluated
  std::int64_t updates = 0, skipped = 0;                 // Schur updates done, screened out
  std::int64_t b_h2 = 0, b_factor = 0, b_peak = 0;       // bytes on this process
  int root_size = 0, guarded = 0, fill_added = 0;
  double scale = 0, min_pivot = 1;
};

// Data that every module shares.  The tree, the lists and the owner map are equal on all processes.
struct Context {
  MPI_Comm comm;
  int rank = 0, procs = 1;
  const Kernel& a;
  Options opt;
  Tree tree;
  Lists lists;
  Owner owner;
  Stats st;
  Context(const Kernel& k, const Options& o, MPI_Comm c);
  bool mine(int x) const { return owner.home(x) == rank; }
  std::vector<int> homes(int level) const;          // boxes of a level with home on this process
  std::vector<int> groups(int level) const;         // boxes of a level with this process in the group
  Mat entries(const std::vector<int>& rows, const std::vector<int>& cols) const;  // tree positions
  std::pair<int, int> local_range() const;          // tree positions of the local vector part
};

struct H2 {
  std::vector<Mat> u, v;                  // at home: leaf basis, or stacked transfers of the 2 children
  std::vector<std::vector<int>> su, sv;   // at home: row and column skeletons (tree positions)
  std::vector<int> ru, rv;                // ranks, on all processes
  BlockMap near, coup;                    // at the block owner
  std::int64_t bytes() const;
};

H2 build_h2(Context& c);
void recompress(Context& c, H2& h);
// y = A_H2 x for the local parts (rows = local_range).
Mat h2_apply(Context& c, const H2& h, const Mat& x);

}  // namespace ph2
