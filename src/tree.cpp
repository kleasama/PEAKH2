#include "tree.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <numeric>
#include <stdexcept>

#include "threads.hpp"

namespace ph2 {

double diam(const Box3& a) {
  double s = 0;
  for (int c = 0; c < 3; c++) s += (a.hi[c] - a.lo[c]) * (a.hi[c] - a.lo[c]);
  return std::sqrt(s);
}
// dist and admissible are not inline: each inlined copy can round in its own way (fused products), and on a regular
// mesh many distances are equal or exactly at the limit.
[[gnu::noinline]] double dist(const Box3& a, const Box3& b) {
  double s = 0;
  for (int c = 0; c < 3; c++) {
    const double d = std::max({0.0, a.lo[c] - b.hi[c], b.lo[c] - a.hi[c]});
    s += d * d;
  }
  return std::sqrt(s);
}
[[gnu::noinline]] bool admissible(const Box3& a, const Box3& b, double eta) {
  const double d = dist(a, b);
  return d > 0 && std::max(diam(a), diam(b)) <= eta * d;
}
int level_of(int node) { return std::bit_width(unsigned(node)) - 1; }
std::vector<int> Tree::positions(int t) const {
  std::vector<int> v(size(t));
  std::iota(v.begin(), v.end(), beg[t]);
  return v;
}

namespace {
// 1 DoF.  The sort moves the points with the numbers, so it reads the memory in order.
struct Dof {
  double x[3];
  int id;
};
Box3 bounding_box(const Dof* p, int n) {
  Box3 b{{1e300, 1e300, 1e300}, {-1e300, -1e300, -1e300}};
  for (int k = 0; k < n; k++)
    for (int c = 0; c < 3; c++) {
      b.lo[c] = std::min(b.lo[c], p[k].x[c]);
      b.hi[c] = std::max(b.hi[c], p[k].x[c]);
    }
  return b;
}
int longest_side(const Box3& b) {
  int ax = 0;
  for (int c = 1; c < 3; c++)
    if (b.hi[c] - b.lo[c] > b.hi[ax] - b.lo[ax]) ax = c;
  return ax;
}
// Order along 1 axis.  A strict total order (coordinate, DoF number): the tree is unique.
struct Along {
  int ax;
  bool operator()(const Dof& u, const Dof& v) const {
    return u.x[ax] < v.x[ax] || (u.x[ax] == v.x[ax] && u.id < v.id);
  }
};
// Splits n DoFs at the largest gap above `least` in the middle 25 %, else at the median, and gives the size of the
// first part.  Each part keeps `need` DoFs, 1 for each leaf below it.  (eq:gap)
int gap_split(Dof* p, int n, const Along& less, double least, int need) {
  const int from = std::max(need, int(std::int64_t(3) * n / 8));
  const int to = std::min(n - need, int(std::int64_t(5) * n / 8));
  // Only p[from - 1 .. to] needs the full order.
  std::nth_element(p, p + from - 1, p + n, less);
  std::nth_element(p + from, p + to, p + n, less);
  std::sort(p + from, p + to, less);
  int cut = n / 2;
  for (int k = from; k <= to; k++) {
    const double gap = p[k].x[less.ax] - p[k - 1].x[less.ax];
    if (gap > least) least = gap, cut = k;
  }
  return cut;
}
}  // namespace

Tree build_tree(const std::vector<double>& x, int nleaf, double gap) {
  Tree t;
  t.n = std::int64_t(x.size() / 3);
  if (t.n < 1 || nleaf < 1) throw std::invalid_argument("build_tree: empty input");
  // No leaf is empty: 2^depth <= n.
  while (((t.n - 1) >> t.depth) + 1 > nleaf && (t.n >> (t.depth + 1)) > 0) t.depth++;
  std::vector<Dof> dofs(t.n);
  for (std::int64_t i = 0; i < t.n; i++) dofs[i] = {{x[3 * i], x[3 * i + 1], x[3 * i + 2]}, int(i)};
  t.perm.resize(t.n);
  t.beg.assign(t.nodes(), 0);
  t.end.assign(t.nodes(), 0);
  t.box.assign(t.nodes(), Box3{});
  t.end[1] = int(t.n);
  const auto split = [&](int i, int level) {
    Dof* p = dofs.data() + t.beg[i];
    const int n = t.size(i);
    const Box3 b = bounding_box(p, n);
    const Along less{longest_side(b)};
    t.box[i] = b;
    if (level == t.depth) {
      std::sort(p, p + n, less);
      for (int k = 0; k < n; k++) t.perm[t.beg[i] + k] = p[k].id;
      return;
    }
    int cut = n / 2;
    if (gap > 0)
      cut = gap_split(p, n, less, gap * (b.hi[less.ax] - b.lo[less.ax]), 1 << (t.depth - level - 1));
    else
      std::nth_element(p, p + cut, p + n, less);
    t.beg[2 * i] = t.beg[i];
    t.end[2 * i] = t.beg[2 * i + 1] = t.beg[i] + cut;
    t.end[2 * i + 1] = t.end[i];
  };
  for (int l = 0; l <= t.depth; l++) pfor(t.count(l), [&](std::int64_t i) { split(t.first(l) + int(i), l); });
  return t;
}

bool Lists::is_near(int s, int t) const {
  return std::binary_search(near[s].begin(), near[s].end(), t);
}
bool Lists::is_far(int s, int t) const {
  return std::binary_search(far[s].begin(), far[s].end(), t);
}

namespace {
// f(from, to) for the runs of boxes that make up a level.  At most 64 runs, so each can have its own work arrays.
void for_runs(const Tree& t, int level, const std::function<void(int, int)>& f) {
  const int runs = std::min(t.count(level), 64), size = t.count(level) / runs;  // powers of 2
  pfor(runs, [&](std::int64_t run) {
    const int from = t.first(level) + int(run) * size;
    f(from, from + size);
  });
}
// near and far of a level from the near lists of its parents: these are sorted, so the new lists are sorted too.
void near_and_far(const Tree& t, int level, double eta, Lists& l) {
  for_runs(t, level, [&](int from, int to) {
    std::vector<int> near, far;  // the lists are copies: no spare capacity
    for (int s = from; s < to; s++) {
      near.clear(), far.clear();
      for (int parent : l.near[s / 2])
        for (int r : {2 * parent, 2 * parent + 1})
          (admissible(t.box[s], t.box[r], eta) ? far : near).push_back(r);
      l.near[s] = near, l.far[s] = far;
    }
  });
}
void rings(const Tree& t, int level, Lists& l) {
  const int first = t.first(level);
  for_runs(t, level, [&](int from, int to) {
    std::vector<int> seen(t.count(level), 0), ring;  // seen[y - first] = s: y is in near[s] or in ring[s]
    for (int s = from; s < to; s++) {
      ring.clear();
      for (int z : l.near[s]) seen[z - first] = s;
      for (int z : l.near[s])
        for (int y : l.near[z])
          if (seen[y - first] != s) seen[y - first] = s, ring.push_back(y);
      std::sort(ring.begin(), ring.end());
      l.ring[s] = ring;
    }
  });
}
}  // namespace

Lists build_lists(const Tree& t, double eta) {
  Lists l;
  l.near.resize(t.nodes());
  l.far.resize(t.nodes());
  l.ring.resize(t.nodes());
  l.near[1].push_back(1);
  for (int level = 1; level <= t.depth; level++) near_and_far(t, level, eta, l), rings(t, level, l);
  // The nodes are in the order of the levels.
  const auto coarsest = std::find_if(l.far.begin(), l.far.end(), [](const auto& far) { return !far.empty(); });
  l.top = coarsest == l.far.end() ? t.depth + 1 : level_of(int(coarsest - l.far.begin()));
  return l;
}

std::vector<std::vector<int>> colour_level(const Tree& t, const Lists& l, int level) {
  std::vector<std::vector<int>> cls;
  std::vector<int> col(t.count(level), -1), used;
  const int f = t.first(level);
  for (int b = f; b < 2 * f; b++) {
    used.assign(cls.size() + 1, 0);
    for (const auto* v : {&l.near[b], &l.ring[b]})
      for (int y : *v)
        if (col[y - f] >= 0) used[col[y - f]] = 1;
    const int c = int(std::find(used.begin(), used.end(), 0) - used.begin());
    if (c == int(cls.size())) cls.emplace_back();
    cls[c].push_back(b);
    col[b - f] = c;
  }
  return cls;
}

}  // namespace ph2
