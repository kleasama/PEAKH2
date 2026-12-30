#include "tree.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

#include "threads.hpp"

namespace ph2 {

double diam(const Box3& a) {
  double s = 0;
  for (int c = 0; c < 3; c++) s += (a.hi[c] - a.lo[c]) * (a.hi[c] - a.lo[c]);
  return std::sqrt(s);
}
double dist(const Box3& a, const Box3& b) {
  double s = 0;
  for (int c = 0; c < 3; c++) {
    const double d = std::max({0.0, a.lo[c] - b.hi[c], b.lo[c] - a.hi[c]});
    s += d * d;
  }
  return std::sqrt(s);
}
bool admissible(const Box3& a, const Box3& b, double eta) {
  const double d = dist(a, b);
  return d > 0 && std::max(diam(a), diam(b)) <= eta * d;
}
int level_of(int node) { return std::bit_width(unsigned(node)) - 1; }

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
// Cut of n sorted DoFs at the largest gap above `least` in the middle 25 %, else at the median.  Each side keeps
// `need` DoFs, 1 for each leaf below it.  (eq:gap)
int gap_cut(const Dof* p, int n, int ax, double least, int need) {
  const int from = int(std::int64_t(3) * n / 8), to = int(std::int64_t(5) * n / 8);
  int cut = n / 2;
  for (int k = std::max(need, from); k <= std::min(to, n - need); k++) {
    const double gap = p[k].x[ax] - p[k - 1].x[ax];
    if (gap > least) least = gap, cut = k;
  }
  return cut;
}
}  // namespace

Tree build_tree(const std::vector<double>& x, const TreeOptions& opt) {
  Tree t;
  t.n = std::int64_t(x.size() / 3);
  if (t.n < 1 || opt.nleaf < 1) throw std::invalid_argument("build_tree: empty input");
  // No leaf is empty: 2^depth <= n.
  while (((t.n - 1) >> t.depth) + 1 > opt.nleaf && (t.n >> (t.depth + 1)) > 0) t.depth++;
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
    const int ax = longest_side(b);
    t.box[i] = b;
    // Strict total order (coordinate, DoF number): the tree is unique.
    const auto less = [ax](const Dof& u, const Dof& v) {
      return u.x[ax] < v.x[ax] || (u.x[ax] == v.x[ax] && u.id < v.id);
    };
    if (level == t.depth) {
      std::sort(p, p + n, less);
      for (int k = 0; k < n; k++) t.perm[t.beg[i] + k] = p[k].id;
      return;
    }
    int cut = n / 2;
    if (opt.gap > 0) {
      std::sort(p, p + n, less);
      cut = gap_cut(p, n, ax, opt.gap * (b.hi[ax] - b.lo[ax]), 1 << (t.depth - level - 1));
    } else {
      std::nth_element(p, p + cut, p + n, less);
    }
    t.beg[2 * i] = t.beg[i];
    t.end[2 * i] = t.beg[2 * i + 1] = t.beg[i] + cut;
    t.end[2 * i + 1] = t.end[i];
  };
  for (int l = 0; l <= t.depth; l++) pfor(t.count(l), [&](std::int64_t i) { split(t.first(l) + int(i), l); });
  return t;
}

namespace {
// Dual tree traversal: each inadmissible pair goes to near and, above the leaves, to its 4 child pairs.
void traverse(const Tree& t, Lists& l, int s, int r) {
  if (s != r && admissible(t.box[s], t.box[r], l.eta)) {
    l.far[s].push_back(r);
    return;
  }
  l.near[s].push_back(r);
  if (s >= t.first(t.depth)) return;
  for (int a = 0; a < 2; a++)
    for (int b = 0; b < 2; b++) traverse(t, l, 2 * s + a, 2 * r + b);
}
}  // namespace

bool Lists::is_near(int s, int t) const {
  return std::binary_search(near[s].begin(), near[s].end(), t);
}
bool Lists::is_far(int s, int t) const {
  return std::binary_search(far[s].begin(), far[s].end(), t);
}

Lists build_lists(const Tree& t, double eta) {
  Lists l;
  l.eta = eta;
  l.near.resize(t.nodes());
  l.far.resize(t.nodes());
  l.ring.resize(t.nodes());
  traverse(t, l, 1, 1);
  l.top = t.depth + 1;
  std::vector<int> seen(t.nodes(), 0);
  for (int i = t.nodes() - 1; i >= 1; i--) {
    std::sort(l.near[i].begin(), l.near[i].end());
    std::sort(l.far[i].begin(), l.far[i].end());
    if (!l.far[i].empty()) l.top = std::min(l.top, level_of(i));
  }
  for (int i = 1; i < t.nodes(); i++) {
    for (int z : l.near[i]) seen[z] = i;
    for (int z : l.near[i])
      for (int y : l.near[z])
        if (seen[y] != i) seen[y] = i, l.ring[i].push_back(y);
    std::sort(l.ring[i].begin(), l.ring[i].end());
  }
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

std::vector<int> bit_reversed(int n, int count) {
  std::vector<int> out;
  int bits = 0;
  while ((std::int64_t(1) << bits) < n) bits++;
  count = std::min(count, n);
  out.reserve(count);
  for (int i = 0; int(out.size()) < count; i++) {
    int r = 0;
    for (int b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
    if (r < n) out.push_back(r);
  }
  return out;
}

namespace {
void sample_group(const Tree& t, const std::vector<int>& g, int want, std::vector<int>& out) {
  std::int64_t total = 0;
  for (int c : g) total += t.size(c);
  int left = int(std::min<std::int64_t>(want, total));
  // Even share; small clusters give all they have and pass the rest on.
  std::vector<int> take(g.size(), 0);
  while (left > 0) {
    int open = 0;
    for (std::size_t k = 0; k < g.size(); k++) open += take[k] < t.size(g[k]);
    const int share = std::max(1, left / open);
    for (std::size_t k = 0; k < g.size() && left > 0; k++) {
      const int a = std::min({share, t.size(g[k]) - take[k], left});
      take[k] += a;
      left -= a;
    }
  }
  for (std::size_t k = 0; k < g.size(); k++)
    for (int p : bit_reversed(t.size(g[k]), take[k])) out.push_back(t.beg[g[k]] + p);
}
}  // namespace

std::vector<int> far_sample(const Tree& t, const Lists& l, int node, int count) {
  std::vector<int> upper, out;
  for (int a = node >> 1; a >= 1; a >>= 1) upper.insert(upper.end(), l.far[a].begin(), l.far[a].end());
  const auto& same = l.far[node];
  // Half of the sample from the own list, half from the far field of the ancestors; a short half passes the rest on.
  const auto points = [&](const std::vector<int>& g) {
    std::int64_t s = 0;
    for (int c : g) s += t.size(c);
    return int(std::min<std::int64_t>(s, count));
  };
  const int a = std::min(points(same), std::max(count / 2, count - points(upper)));
  sample_group(t, same, a, out);
  sample_group(t, upper, count - a, out);
  return out;
}

std::vector<int> far_nearest(const Tree& t, const Lists& l, const std::vector<double>& x, int node, int count,
                             const std::vector<int>& skip) {
  auto have = skip;
  std::sort(have.begin(), have.end());
  std::vector<std::pair<double, int>> box;
  for (int y : l.far[node]) box.emplace_back(dist(t.box[node], t.box[y]), y);
  std::sort(box.begin(), box.end());
  if (int(box.size()) > count) box.resize(count);
  std::vector<int> out;
  for (const auto& e : box) {
    double best = 0;
    int at = -1;
    for (int j = t.beg[e.second]; j < t.end[e.second]; j++) {
      double d = 0;
      for (int a = 0; a < 3; a++) {
        const double p = x[3 * std::size_t(j) + a], g = std::max({0.0, t.box[node].lo[a] - p, p - t.box[node].hi[a]});
        d += g * g;
      }
      if ((at < 0 || d < best) && !std::binary_search(have.begin(), have.end(), j)) best = d, at = j;
    }
    if (at >= 0) out.push_back(at);
  }
  return out;
}

std::vector<int> far_random(const Tree& t, const Lists& l, int node, int count, std::uint64_t seed) {
  std::vector<int> box, out;
  std::vector<std::int64_t> end;
  std::int64_t total = 0;
  for (int a = node; a >= 1; a >>= 1)
    for (int y : l.far[a]) box.push_back(y), end.push_back(total += t.size(y));
  std::uint64_t z = seed + std::uint64_t(node) * 0xd1342543de82ef95u;
  for (int i = 0; i < count && total > 0; i++) {
    // splitmix64: a pure function of node and seed.
    std::uint64_t r = z += 0x9e3779b97f4a7c15u;
    r = (r ^ (r >> 30)) * 0xbf58476d1ce4e5b9u;
    r = (r ^ (r >> 27)) * 0x94d049bb133111ebu;
    const std::int64_t q = std::int64_t((r ^ (r >> 31)) % std::uint64_t(total));
    const std::size_t b = std::upper_bound(end.begin(), end.end(), q) - end.begin();
    out.push_back(t.end[box[b]] - int(end[b] - q));
  }
  return out;
}

void add_new(std::vector<int>& v, const std::vector<int>& w) {
  auto have = v;
  std::sort(have.begin(), have.end());
  const std::size_t n = v.size();
  for (int j : w) {
    if (std::binary_search(have.begin(), have.end(), j)) continue;
    if (std::find(v.begin() + n, v.end(), j) == v.end()) v.push_back(j);
  }
}

}  // namespace ph2
