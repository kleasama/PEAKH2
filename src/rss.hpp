// Recursive strong skeletonisation LU of an H2-matrix, colour by colour, owner computes: factors and solve.
#pragma once
#include <array>
#include <memory>
#include <vector>

#include "h2.hpp"
#include "pivot.hpp"
#include "root.hpp"
#include "threads.hpp"

namespace ph2 {

// Result of the elimination: the part on this process of the factors of D A D, in tree order.  (sec:solve)
template <Precision T>
struct Factors {
  struct Level {
    int level;
    std::vector<std::vector<int>> colours;  // [colour]: pivot boxes that touch this process
    BlockMap<T> g, h;                       // at the block owner: G(X, B) and H(B, Y), key(Kind::G, X, B) and (H, B, Y)
  };
  std::vector<int> active, kept;            // [box], on all processes: unknowns before, skeleton after its elimination
  std::vector<Pivot<T>> pivot;              // [box], at home
  std::vector<Level> levels;                // in the order of the elimination: leaf level first
  int root_level = 0;                       // the skeletons of its boxes are the unknowns of the root
  std::vector<int> root_begin;              // first root row of each box of this level, then the size
  std::unique_ptr<RootLu<T>> root;          // dense LU
  std::vector<std::array<int, 3>> trace;    // Schur updates {pivot box, row box, column box} (Options::trace)
  std::int64_t bytes() const;
};
// Consumes the near blocks, the bases and the couplings of h (a copy is made if keep_h2).  (alg:rss)
template <Precision T> Factors<T> factorise(Context& c, H2<T>& h);

template <Precision T>
class Rss {
 public:
  Rss(Context& c, H2<T>& h);
  // Local rows (Context::local_range) of the right-hand sides in, of the solution out.
  void solve(Matrix<T>& b) const;
  const Factors<T>& factors() const { return f_; }

 private:
  using Level = typename Factors<T>::Level;
  struct Sweep;
  // A step of box p in a sweep.  q = p: its unknowns; else the product of G(p, q) or H(p, q) with the vector of q.
  struct Step {
    int q, colour;     // position of the colour of q in the sweep; -1: its vector is known from the parent level
    const Matrix<T>* block;  // null if another process has it
  };
  void sweep(Sweep& w) const;
  void sweep_level(Sweep& w, const Level& lv) const;
  void advance(Sweep& w, int p, int colour, const Wait& wait) const;
  void solve_box(Sweep& w, int p) const;
  void send_products(Sweep& w, const Level& lv, int colour) const;
  void solve_root(Sweep& w) const;

  Context& c_;
  const Factors<T> f_;
  std::vector<int> colour_;                              // [box]
  std::array<std::vector<std::vector<Step>>, 2> steps_;  // [forward, backward][box], at home: in ascending colour
};

}  // namespace ph2
