// Options, counters, and the data that every module shares: tree, lists, owner map, scaling, matrix entries.
#pragma once
#include <mpi.h>

#include <array>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "comm.hpp"
#include "kernel.hpp"
#include "tree.hpp"

namespace ph2 {

struct Options {
  double eps = 1e-4;       // target tolerance
  double eta = 2;          // admissibility: far if max diameter <= eta * distance
  int nleaf = 50;          // largest leaf size with gap 0; each cut at a gap can make a leaf up to 5/4 larger
  double id_factor = 20;   // ID tolerance = eps / id_factor
  double sample = 1;       // scale of the first far-field sample
  int test_columns = 16;   // near and random test columns (each) of the ID, and 1 in each far box; 0: no test
  double gap = 0.3;        // cut at a gap above gap x side; 0: at the median, better for cells of very different widths
  bool equilibrate = true; // scale A to D A D: the tolerance holds on small and large mesh elements
  double guard = 2e-5;     // smallest pivot ratio of A_RR, 1e-8 or more; weaker directions go to the skeleton
  double screen = 200;     // skip a Schur update with |G| |H| <= eps * s / screen (0: never skip)
  int root_tile = 96;      // column tile of the distributed root LU
  bool keep_h2 = false;    // keep near and coupling blocks for products after the LU
  bool trace = false;      // record the tiles of the ID and the Schur updates for the replay model
};

// Totals since the last Solver::build().
struct Stats {
  // On this process.
  double t_symbolic = 0, t_sample = 0, t_id = 0, t_coup = 0, t_near = 0, t_recomp = 0;
  double t_gram = 0, t_pivot = 0, t_panel = 0, t_update = 0, t_level = 0, t_root = 0, t_factor = 0;
  CommStats c_build, c_factor, c_solve;
  std::int64_t entries = 0;                         // matrix entries evaluated
  std::int64_t updates = 0, skipped = 0;            // Schur updates done, screened out
  std::int64_t b_h2 = 0, b_factor = 0, b_peak = 0;  // bytes; b_peak: largest value since build()
  // Equal on all processes.
  int root_size = 0, resampled = 0;                 // rows of the root; box sides that failed the test of the ID
  int weak_pivots = 0, fill_added = 0;              // boxes with weak pivots; directions added for the fill
  double min_pivot = 1;                             // smallest pivot ratio of the boxes
};

struct Where {  // a block of the matrix: tree positions
  std::vector<int> rows, cols;
};

// Data that every module shares.  The tree, the lists and the owner map are equal on all processes.
struct Context {
  MPI_Comm comm = MPI_COMM_NULL;  // own copy of the communicator of the caller
  int rank = 0, procs = 1;
  const Kernel& a;                // must live as long as the solver
  std::unique_ptr<Kernel> memory;  // a.with_memory() during Solver::build
  Options opt;
  Tree tree;
  Lists lists;
  Owner owner;
  // The solver works on D A D.  build_h2 sets both values.
  std::vector<double> d;          // diagonal of D in tree order  (eq:equilibrate)
  double scale = 0;               // s: largest 2-norm of a leaf diagonal block of D A D, 1 or more with D  (eq:scale)
  Stats st;
  // Collective.  The tree is that of the points of process 0; options and points that differ are an error on all.
  Context(const Kernel& k, const Options& o, MPI_Comm c);
  ~Context();
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
  bool mine(int x) const { return owner.home(x) == rank; }
  std::vector<int> homes(int level) const;          // boxes of a level with home on this process
  std::vector<int> groups(int level) const;         // boxes of a level with this process in the group
  // Entries at tree positions: of D A D, and of A.  An entry that is not finite is an error.
  Mat entries(const std::vector<int>& rows, const std::vector<int>& cols) const;
  Mat raw_entries(const std::vector<int>& rows, const std::vector<int>& cols) const;
  // The same for 2 blocks in 1 call of Kernel::both.
  std::array<Mat, 2> entries(const Where& there, const Where& back) const;
  std::array<Mat, 2> raw_entries(const Where& there, const Where& back) const;
  std::pair<int, int> local_range() const;          // tree positions of the local vector part
  // Absolute cut of the ID and of the truncation at the relative tolerance tol: the result does not need a far
  // field that is weaker.  (eq:rank, eq:trunc)
  double absolute_cut(double tol) const { return 0.02 * tol * scale; }
};

// Vector segments x[p] at home(p); the messages count in c_solve.  (sec:apply, alg:solve)
// Up: x[p] = [x[2p]; x[2p + 1]] for the boxes p of a level.
void stack_children(Context& c, int level, std::vector<Mat>& x);
// Down: x[p] of a level is cut into x[2p] and x[2p + 1]; child ch gets rows[ch] rows.  Frees x[p].
void split_to_children(Context& c, int level, const std::vector<int>& rows, std::vector<Mat>& x);

}  // namespace ph2
