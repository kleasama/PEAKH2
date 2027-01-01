// Columns of the far field of a box: the sample for its ID, and the columns that test the ID.
#pragma once
#include <cstdint>
#include <vector>

#include "tree.hpp"

namespace ph2 {

// Local positions 0..n-1 in bit-reversed order (positions >= n are skipped).  (eq:bitrev)
std::vector<int> bit_reversed(int n, int count);

// For each node at most 64 of its tree positions in farthest-point order (x: coordinates in tree order), and the gap of
// each one: its distance to the nearest point before it, for the first one the diameter of the box.  All DoFs on
// 1 point (vector kernels) come together.  (eq:spread)
struct Spread {
  std::vector<std::vector<int>> at;
  std::vector<std::vector<double>> gap;
};
Spread spread_points(const Tree& t, const std::vector<double>& x);
// Far-field sample of a node: the `count` far points with the largest gap / distance to the node.  So the sample is
// dense near the node, and a point that stands alone comes early.  (alg:sample)
std::vector<int> far_sample(const Tree& t, const Lists& l, const Spread& spread, const std::vector<double>& x, int node,
                            int count);
std::int64_t far_size(const Tree& t, const Lists& l, int node);  // DoFs of the full far field |F_X|  (eq:farfield)
// Columns for the test of the ID.  (tab:testcolumns)
// All new DoFs (not in `skip`) on the nearest point of each of the `count` nearest boxes in the far lists of the node
// and of its ancestors.  x: coordinates in tree order.
std::vector<int> far_nearest(const Tree& t, const Lists& l, const std::vector<double>& x, int node, int count,
                             const std::vector<int>& skip);
// The children of a node get the same points as the node in its far field: the node takes these entries from them.
// 1 pseudo-random point of each box in these lists, or the next one that is not in `columns`; none if all are.
std::vector<int> far_each(const Tree& t, const Lists& l, int node, std::vector<int> columns, std::uint64_t seed);
// `count` pseudo-random points of the full far field; some can be in the sample.
std::vector<int> far_random(const Tree& t, const Lists& l, int node, int count, std::uint64_t seed);
// Appends the elements of w that v does not have.
void add_new(std::vector<int>& v, const std::vector<int>& w);

}  // namespace ph2
