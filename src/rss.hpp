// Recursive strong skeletonisation LU of an H2-matrix, colour by colour, owner computes: factors and solve.
#pragma once
#include <array>
#include <memory>
#include <vector>

#include "h2.hpp"
#include "pivot.hpp"
#include "root.hpp"

namespace ph2 {

// Result of the elimination: all that the solve needs.
struct Factors {
  struct Level {
    int level;
    std::vector<std::vector<int>> colours;  // boxes that touch this process, per colour
    BlockMap g, h;                          // panels G(X, B), H(B, Y) at the block owner
  };
  std::vector<int> n, k;        // active size, skeleton size of each box; k is shared at the level end
  std::vector<Pivot> pivot;     // of each box, at home
  std::vector<Level> levels;    // in the order of the elimination: leaf level first
  int root_level = 0;
  std::vector<int> root_begin;  // first root row of each box of the root level, then the size
  std::unique_ptr<RootLu> root;
  std::vector<std::array<int, 3>> trace;  // Schur updates {pivot box, row box, column box} (Options::trace)
  std::int64_t bytes() const;
};
// Consumes the near blocks, the bases and the couplings of h (a copy is made if keep_h2).  (alg:rss)
Factors factorise(Context& c, H2& h);

class Rss {
 public:
  Rss(Context& c, H2& h) : c_(c), f_(factorise(c, h)) {}
  // Local rows (Context::local_range) of the right-hand sides in, of the solution out.
  void solve(Mat& b) const;
  // Active size and skeleton size per node: input of the scaling model.
  const std::vector<int>& active() const { return f_.n; }
  const std::vector<int>& kept() const { return f_.k; }
  const std::vector<std::array<int, 3>>& trace() const { return f_.trace; }

 private:
  using Segments = std::vector<Mat>;  // of a vector, 1 for each box, at home: x active part, y redundant part
  void forward(Segments& x, Segments& y) const;
  void solve_root(Segments& x, int cols) const;
  void backward(Segments& x, Segments& y) const;
  void subtract_products(Kind kind, const BlockMap& panel, const std::vector<std::array<int, 2>>& pairs,
                         const Segments& from, Segments& to) const;
  std::vector<int> mine(const std::vector<int>& boxes) const;  // the boxes with home on this process

  Context& c_;
  const Factors f_;
};

}  // namespace ph2
