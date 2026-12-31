// Recursive strong skeletonisation LU of an H2-matrix, colour by colour, owner computes: factors and solve.
#pragma once
#include <array>
#include <memory>
#include <vector>

#include "h2.hpp"
#include "pivot.hpp"
#include "root.hpp"

namespace ph2 {

// Result of the elimination: the part on this process of the factors of D A D, in tree order.  (sec:solve)
struct Factors {
  struct Level {
    int level;
    std::vector<std::vector<int>> colours;  // [colour]: pivot boxes that touch this process
    BlockMap g, h;                          // at the block owner: G(X, B) and H(B, Y), key(Kind::G, X, B) and (H, B, Y)
  };
  std::vector<int> active, kept;            // [box], on all processes: unknowns before, skeleton after its elimination
  std::vector<Pivot> pivot;                 // [box], at home
  std::vector<Level> levels;                // in the order of the elimination: leaf level first
  int root_level = 0;                       // the skeletons of its boxes are the unknowns of the root
  std::vector<int> root_begin;              // first root row of each box of this level, then the size
  std::unique_ptr<RootLu> root;             // dense LU
  std::vector<std::array<int, 3>> trace;    // Schur updates {pivot box, row box, column box} (Options::trace)
  std::int64_t bytes() const;
};
// Consumes the near blocks, the bases and the couplings of h (a copy is made if keep_h2).  (alg:rss)
Factors factorise(Context& c, H2& h);

class Rss {
 public:
  Rss(Context& c, H2& h) : c_(c), f_(factorise(c, h)) {}
  // Local rows (Context::local_range) of the right-hand sides in, of the solution out.
  void solve(Mat& b) const;
  const Factors& factors() const { return f_; }

 private:
  // Segments of a vector, 1 for each box, at home.  x: active part, y: redundant part.
  void forward(std::vector<Mat>& x, std::vector<Mat>& y) const;
  void solve_root(std::vector<Mat>& x, int cols) const;
  void backward(std::vector<Mat>& x, std::vector<Mat>& y) const;

  Context& c_;
  const Factors f_;
};

}  // namespace ph2
