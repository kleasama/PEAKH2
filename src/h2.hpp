// H2-matrix: nested bases, near and coupling blocks; build by nested ID, Gram recompression, product.
#pragma once
#include <mpi.h>

#include <cstdint>
#include <vector>

#include "context.hpp"

namespace ph2 {

struct H2 {
  std::vector<Mat> u, v;                  // at home: leaf basis, or stacked transfers of the 2 children
  std::vector<std::vector<int>> su, sv;   // at home: row and column skeletons (tree positions)
  std::vector<int> ru, rv;                // ranks, on all processes
  BlockMap near, coup;                    // at the block owner
  std::int64_t bytes() const;
  void share_ranks(MPI_Comm comm);        // ru, rv from the columns of u, v
};

H2 build_h2(Context& c);                 // nested bases, couplings, diagonal near blocks
void recompress(Context& c, H2& h);      // orthonormal nested bases with the ranks of eps, couplings in these bases
void build_near(Context& c, H2& h);      // the other near blocks: last, they are the largest part
// y = A_H2 x for the local parts (rows = local_range).
Mat h2_apply(Context& c, const H2& h, const Mat& x);

}  // namespace ph2
