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
double dist(const Box3& a, const Box3& b);  // 0 if they touch or overlap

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
  std::vector<int> positions(int t) const;  // beg[t] .. end[t] - 1
};
int level_of(int node);

// points: 3 x n coordinates.  nleaf, gap: as in Options (eq:gap).  The order is a pure function of the coordinates and
// the DoF numbers.  (sec:split)
Tree build_tree(const std::vector<double>& points, int nleaf, double gap);

struct Lists {
  std::vector<std::vector<int>> near, far, ring;  // N (with the node itself), I, D2; sorted
  int top = 0;             // coarsest level with a far pair; depth + 1 if there is none
  bool is_near(int s, int t) const;
  bool is_far(int s, int t) const;
};
bool admissible(const Box3& a, const Box3& b, double eta);  // (eq:adm)
Lists build_lists(const Tree& t, double eta);                // (alg:traverse, eq:ring)

// Greedy colours of the squared neighbour graph, in node order: classes[c] = nodes of colour c.  (sec:colouring)
std::vector<std::vector<int>> colour_level(const Tree& t, const Lists& l, int level);

}  // namespace ph2
