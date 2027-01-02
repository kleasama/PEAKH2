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
  // [side][box]
  std::array<std::vector<Mat>, 2> basis;                  // at home: leaf basis, or stacked transfers of the 2 children
  // At home, from the ID to recompress: the basis has no identity rows.  First these rows, 1 for each column, then the
  // others.
  std::array<std::vector<std::vector<int>>, 2> order;
  std::array<std::vector<std::vector<int>>, 2> skeleton;  // at home: tree positions
  std::array<std::vector<int>, 2> rank;                   // columns of the basis, on all processes
  std::array<std::vector<std::vector<int>>, 2> columns, tiles;  // at home: sample, sizes of its tiles (Options::trace)
  BlockMap<double> near, coup;                                    // at the block owner
  std::int64_t bytes() const;
  void share_ranks(MPI_Comm comm);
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

H2 build_h2(Context& c);                 // nested bases without identity rows, couplings, diagonal near blocks
void recompress(Context& c, H2& h);      // orthonormal nested bases with the ranks of eps, couplings in these bases
void build_near(Context& c, H2& h);      // the other near blocks: last, they are the largest part
// y = A_H2 x for the local parts (rows = local_range).
Mat h2_apply(Context& c, const H2& h, const Mat& x);

}  // namespace ph2
