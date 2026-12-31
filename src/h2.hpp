// H2-matrix: nested bases, near and coupling blocks; build by nested ID, Gram recompression, product.
#pragma once
#include <mpi.h>

#include <array>
#include <cstdint>
#include <vector>

#include "context.hpp"
#include "threads.hpp"

namespace ph2 {

// Of a box X: its rows with the basis U and the transfers E, its columns with the basis V and the transfers F.
enum Side { kRow, kCol };

struct H2 {
  std::vector<Mat> u, v;                  // at home: leaf basis, or stacked transfers of the 2 children
  std::vector<std::vector<int>> su, sv;   // at home: row and column skeletons (tree positions)
  std::vector<int> ru, rv;                // ranks, on all processes
  BlockMap near, coup;                    // at the block owner
  std::array<std::vector<std::vector<int>>, 2> tiles;  // [side], at home: IdSide::tile_begin (Options::trace)
  std::vector<Mat>& basis(Side s) { return s == kRow ? u : v; }
  const std::vector<Mat>& basis(Side s) const { return s == kRow ? u : v; }
  const std::vector<int>& rank(Side s) const { return s == kRow ? ru : rv; }
  std::int64_t bytes() const;
  void share_ranks(MPI_Comm comm);        // ru, rv from the columns of u, v
};

// Parallel loop over both sides of the boxes of a level with home on this process: f(x, side).
template <class F>
void for_sides(const Context& c, int level, const F& f) {
  const auto x = c.homes(level);
  pfor(2 * std::int64_t(x.size()), [&](std::int64_t i) { f(x[i / 2], Side(i % 2)); });
}

// Items of a message: the data key(x, side) of the boxes x of a level go to the owners of their coupling blocks.
void add_to_owners(const Context& c, int level, Exchange& ex, std::uint64_t (*key)(int x, Side side));

constexpr int kScalingSteps = 6;  // (eq:maxscaling); the model of the build (bench/replay.cpp) reads it too

H2 build_h2(Context& c);                 // nested bases, couplings, diagonal near blocks
void recompress(Context& c, H2& h);      // orthonormal nested bases with the ranks of eps, couplings in these bases
void build_near(Context& c, H2& h);      // the other near blocks: last, they are the largest part
// y = A_H2 x for the local parts (rows = local_range).
Mat h2_apply(Context& c, const H2& h, const Mat& x);

}  // namespace ph2
