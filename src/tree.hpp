// Cluster tree (split at a gap or at the median), dual tree traversal lists, distance-2 colours.
// Nodes use heap numbers: root 1, children 2i and 2i+1, level l = nodes [2^l, 2^(l+1)).
#pragma once
#include <cstdint>
#include <vector>

namespace ph2 {

struct Box3 {
  double lo[3], hi[3];
};
double diam(const Box3& a);
double dist(const Box3& a, const Box3& b);

struct TreeOptions {
  int nleaf = 50;    // largest leaf size with gap 0; each cut at a gap can make a leaf up to 5/4 larger
  double gap = 0.3;  // cut at a coordinate gap above gap * side in the middle 25 %; 0: always at the median  (eq:gap)
};

struct Tree {
  std::int64_t n = 0;
  int depth = 0;                  // leaf level L
  std::vector<int> perm;          // tree position -> DoF
  std::vector<int> beg, end;      // DoF range of a node (tree positions)
  std::vector<Box3> box;
  int first(int level) const { return 1 << level; }
  int count(int level) const { return 1 << level; }
  int nodes() const { return 2 << depth; }
  int size(int t) const { return end[t] - beg[t]; }
};
int level_of(int node);

// points: 3 x n coordinates.  The order is a pure function of the coordinates and the DoF numbers.  (sec:split)
Tree build_tree(const std::vector<double>& points, const TreeOptions& opt);

struct Lists {
  double eta = 2;
  std::vector<std::vector<int>> near, far, ring;  // N (with the node itself), I, D2; sorted
  int top = 0;             // coarsest level with a far pair; depth + 1 if there is none
  bool is_near(int s, int t) const;
  bool is_far(int s, int t) const;
};
bool admissible(const Box3& a, const Box3& b, double eta);  // (eq:adm)
Lists build_lists(const Tree& t, double eta);                // (alg:traverse, eq:ring)

// Greedy colours of the squared neighbour graph, in node order: classes[c] = nodes of colour c.  (sec:colouring)
std::vector<std::vector<int>> colour_level(const Tree& t, const Lists& l, int level);

// Local positions 0..n-1 in bit-reversed order (positions >= n are skipped).  (eq:bitrev)
std::vector<int> bit_reversed(int n, int count);

// For each node at most 16 of its tree positions in farthest-point order (x: coordinates in tree order).  A few large
// cells between many small ones are found by their place, not by their number.  (sec:sample)
using Spread = std::vector<std::vector<int>>;
Spread spread_points(const Tree& t, const std::vector<double>& x);
// Far-field sample of a node: tree positions, dense near the node; in each far cluster first its spread points, then
// the others in bit-reversed order.  (alg:sample)
std::vector<int> far_sample(const Tree& t, const Lists& l, const Spread& spread, int node, int count);
std::int64_t far_size(const Tree& t, const Lists& l, int node);  // DoFs of the full far field |F_X|  (eq:farfield)
// Columns for the test of the ID.  (tab:testcolumns)
// The nearest new point (not in `skip`) of each of the `count` nearest boxes in the far lists of the node and of its
// ancestors.  x: coordinates in tree order.
std::vector<int> far_nearest(const Tree& t, const Lists& l, const std::vector<double>& x, int node, int count,
                             const std::vector<int>& skip);
// 1 new point of each box in these lists that has no test column: the next one in the order of the sample.
// test: the test columns; none of them is in the sample.
std::vector<int> far_each(const Tree& t, const Lists& l, const Spread& spread, int node, std::vector<int> sample,
                          std::vector<int> test);
// `count` pseudo-random points of the full far field; some can be in the sample.
std::vector<int> far_random(const Tree& t, const Lists& l, int node, int count, std::uint64_t seed);
// Appends the elements of w that v does not have.
void add_new(std::vector<int>& v, const std::vector<int>& w);

}  // namespace ph2
