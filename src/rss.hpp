// Recursive strong skeletonisation LU of an H2-matrix, colour by colour, owner computes.
#pragma once
#include <array>
#include <memory>
#include <vector>

#include "h2.hpp"
#include "root.hpp"

namespace ph2 {

class Rss {
 public:
  // Consumes the near and coupling blocks of h (a copy is made if keep_h2).
  Rss(Context& c, H2& h);
  // Local rows (Context::local_range) of the right-hand sides in, of the solution out.
  void solve(Mat& b) const;
  // Active size and skeleton size per node: input of the scaling model.
  const std::vector<int>& active() const { return n_; }
  const std::vector<int>& kept() const { return k_; }
  // Schur updates {pivot box, row box, column box} in the order of the elimination (Options::trace).
  const std::vector<std::array<int, 3>>& trace() const { return trace_; }

 private:
  struct Pivot {  // factors of 1 box, at home  (eq:records)
    Mat tr, us, gs, tc, vs, hs;
    const Mat& get(Kind k) const;
  };
  struct Level {
    int level;
    std::vector<std::vector<int>> colours;   // boxes that touch this process, per colour
    BlockMap g, h;                           // panels G(X, B), H(B, Y) at the block owner
  };
  struct Split {  // orthonormal basis of a box: skeleton part s = U, redundant part r = U_perp  (eq:split)
    Mat s, r;
    int added = 0;
    void move(int n);
  };
  struct Slot;   // 1 block of the row or column of a pivot box
  struct Round;  // the slots of 1 colour
  struct Panel;  // a panel G or H and its norm
  static Split extend(Mat u, const Mat& gram, double tau);
  void open_level(int level);
  void eliminate(Level& lv, const std::vector<int>& boxes);        // 1 colour: K0 to K3
  std::vector<Mat> fill_grams(const Round& r);                     // K0, W1
  void extend_and_pivot(const Round& r, std::vector<Mat> gram);    // K1
  void pivot(int b, Split& u, Split& v);
  void panels(const Round& r);                                     // W2, K2
  std::vector<Panel> send_panels(const Round& r, BlockMap& got);   // W3
  void updates(const Round& r);                                    // W3, K3
  Mat child_block(int x, int y);
  void assemble_parent(int level);  // near and fill blocks of a level, each from its 4 child blocks
  void assemble_root(int level);    // dense root from all blocks of the level
  using Segments = std::vector<Mat>;  // of a vector, 1 for each box, at home: x active part, y redundant part
  void forward(Segments& x, Segments& y) const;
  void solve_root(Segments& x, int cols) const;
  void backward(Segments& x, Segments& y) const;
  void subtract_products(Kind kind, const BlockMap& panel, const std::vector<std::array<int, 2>>& pairs,
                         const Segments& from, Segments& to) const;
  std::vector<int> mine(const std::vector<int>& boxes) const;  // the boxes with home on this process

  Context& c_;
  H2& h_;
  double tau_ = 0;                  // absolute fill threshold eps * s
  std::vector<int> n_, k_;          // active size, skeleton size (k_ shared at the level end)
  std::vector<Pivot> piv_;
  std::vector<Mat> ub_, vb_;        // bases in active coordinates, at home
  BlockMap near_, fill_;            // working blocks of the current level
  std::vector<Level> levels_;
  std::unique_ptr<RootLu> root_;
  std::vector<int> root_off_;
  int root_level_ = 0;
  std::vector<std::array<int, 3>> trace_;
  std::int64_t guarded_ = 0, added_ = 0;
  double min_pivot_ = 1;
};

}  // namespace ph2
