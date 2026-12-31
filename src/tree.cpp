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
double dist(const Box3& a, const Box3& b) {
  double s = 0;
  for (int c = 0; c < 3; c++) {
    const double d = std::max({0.0, a.lo[c] - b.hi[c], b.lo[c] - a.hi[c]});
    s += d * d;
  }
  return std::sqrt(s);
}
// Not inline: each inlined copy can round in its own way (fused products), and on a regular mesh 2 boxes can be
// exactly at the limit.
[[gnu::noinline]] bool admissible(const Box3& a, const Box3& b, double eta) {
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
    const Along less{longest_side(b)};
    t.box[i] = b;
    if (level == t.depth) {
      std::sort(p, p + n, less);
      for (int k = 0; k < n; k++) t.perm[t.beg[i] + k] = p[k].id;
      return;
    }
    int cut = n / 2;
    if (opt.gap > 0)
      cut = gap_split(p, n, less, opt.gap * (b.hi[less.ax] - b.lo[less.ax]), 1 << (t.depth - level - 1));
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
void near_and_far(const Tree& t, int level, Lists& l) {
  for_runs(t, level, [&](int from, int to) {
    std::vector<int> near, far;  // the lists are copies: no spare capacity
    for (int s = from; s < to; s++) {
      near.clear(), far.clear();
      for (int parent : l.near[s / 2])
        for (int r : {2 * parent, 2 * parent + 1})
          (s != r && admissible(t.box[s], t.box[r], l.eta) ? far : near).push_back(r);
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
  l.eta = eta;
  l.near.resize(t.nodes());
  l.far.resize(t.nodes());
  l.ring.resize(t.nodes());
  l.near[1] = {1};
  for (int level = 1; level <= t.depth; level++) near_and_far(t, level, l), rings(t, level, l);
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
// Not inline, as admissible(): on a regular mesh many distances are equal, up to the rounding.
[[gnu::noinline]] double squared_distance(const double* x, const double* y) {
  double s = 0;
  for (int c = 0; c < 3; c++) s += (x[c] - y[c]) * (x[c] - y[c]);
  return s;
}
// At most 16 of the positions `from` in the box b: first the one nearest to the centre, then always the one with the
// largest distance to its nearest point in the list.  Equal distances: the first in `from`.
std::vector<int> farthest_points(const std::vector<double>& x, const std::vector<int>& from, const Box3& b) {
  const double centre[3] = {(b.lo[0] + b.hi[0]) / 2, (b.lo[1] + b.hi[1]) / 2, (b.lo[2] + b.hi[2]) / 2};
  const auto point = [&](int i) { return &x[3 * std::size_t(i)]; };
  std::vector<double> d;  // squared distance to the nearest point in the list; -1: in the list
  for (int i : from) d.push_back(squared_distance(point(i), centre));
  std::size_t next = std::min_element(d.begin(), d.end()) - d.begin();
  std::fill(d.begin(), d.end(), HUGE_VAL);
  std::vector<int> out(std::min<std::size_t>(16, from.size()));
  for (int& chosen : out) {
    chosen = from[next];
    d[next] = -1;
    for (std::size_t i = 0; i < d.size(); i++) d[i] = std::min(d[i], squared_distance(point(from[i]), point(chosen)));
    next = std::max_element(d.begin(), d.end()) - d.begin();
  }
  return out;
}
}  // namespace

Spread spread_points(const Tree& t, const std::vector<double>& x) {
  Spread s(t.nodes());
  for (int l = t.depth; l >= 0; l--)
    pfor(t.count(l), [&](std::int64_t i) {
      const int b = t.first(l) + int(i);
      std::vector<int> from(l == t.depth ? t.size(b) : 0);
      std::iota(from.begin(), from.end(), t.beg[b]);
      if (l < t.depth)
        for (int ch : {2 * b, 2 * b + 1}) from.insert(from.end(), s[ch].begin(), s[ch].end());
      s[b] = farthest_points(x, from, t.box[b]);
    });
  return s;
}

namespace {
// The first `count` positions of the box b for a sample: its spread points, then the others in bit-reversed order.
std::vector<int> first_points(const Tree& t, const Spread& spread, int b, int count) {
  auto v = spread[b], rest = bit_reversed(t.size(b), count);
  for (int& p : rest) p += t.beg[b];
  add_new(v, rest);
  v.resize(std::min(count, t.size(b)));
  return v;
}
// Adds `want` positions of the boxes g to out, or all if they have fewer.
void sample_group(const Tree& t, const Spread& spread, const std::vector<int>& g, int want, std::vector<int>& out) {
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
  for (std::size_t k = 0; k < g.size(); k++) {
    if (take[k] == 0) continue;
    const auto v = first_points(t, spread, g[k], take[k]);
    out.insert(out.end(), v.begin(), v.end());
  }
}
}  // namespace

std::vector<int> far_sample(const Tree& t, const Lists& l, const Spread& spread, int node, int count) {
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
  sample_group(t, spread, same, a, out);
  sample_group(t, spread, upper, count - a, out);
  return out;
}

std::int64_t far_size(const Tree& t, const Lists& l, int node) {
  std::int64_t s = 0;
  for (int a = node; a >= 1; a >>= 1)
    for (int y : l.far[a]) s += t.size(y);
  return s;
}

namespace {
// Finds the point of the box y that is nearest to the box b and not in `skip` (sorted).  best: (squared distance,
// position), the least so far.  Nearer child first; a child that is farther than `best` has no nearer point.
void search_nearest(const Tree& t, const std::vector<double>& x, const Box3& b, const std::vector<int>& skip, int y,
                    std::pair<double, int>& best) {
  if (y >= t.first(t.depth)) {
    for (int j = t.beg[y]; j < t.end[y]; j++) {
      double d = 0;
      for (int a = 0; a < 3; a++) {
        const double p = x[3 * std::size_t(j) + a], g = std::max({0.0, b.lo[a] - p, p - b.hi[a]});
        d += g * g;
      }
      if (std::pair(d, j) < best && !std::binary_search(skip.begin(), skip.end(), j)) best = {d, j};
    }
    return;
  }
  std::pair near{dist(b, t.box[2 * y]), 2 * y}, other{dist(b, t.box[2 * y + 1]), 2 * y + 1};
  if (other < near) std::swap(near, other);
  for (const auto& [d, child] : {near, other})
    if (d * d * (1 - 1e-12) <= best.first) search_nearest(t, x, b, skip, child, best);
}
}  // namespace

std::vector<int> far_nearest(const Tree& t, const Lists& l, const std::vector<double>& x, int node, int count,
                             const std::vector<int>& skip) {
  auto have = skip;
  std::sort(have.begin(), have.end());
  std::vector<std::pair<double, int>> box;
  for (int a = node; a >= 1; a >>= 1)
    for (int y : l.far[a]) box.emplace_back(dist(t.box[node], t.box[y]), y);
  std::sort(box.begin(), box.end());
  if (int(box.size()) > count) box.resize(count);
  std::vector<int> out;
  for (const auto& e : box) {
    std::pair best{HUGE_VAL, -1};
    search_nearest(t, x, t.box[node], have, e.second, best);
    if (best.second >= 0) out.push_back(best.second);
  }
  return out;
}

std::vector<int> far_each(const Tree& t, const Lists& l, const Spread& spread, int node, std::vector<int> sample,
                          std::vector<int> test) {
  std::sort(sample.begin(), sample.end());
  std::sort(test.begin(), test.end());
  const auto in_box = [&](const std::vector<int>& v, int y) {
    return int(std::lower_bound(v.begin(), v.end(), t.end[y]) - std::lower_bound(v.begin(), v.end(), t.beg[y]));
  };
  std::vector<int> out;
  const auto add_first_new = [&](const std::vector<int>& v) {
    const auto p = std::find_if(v.begin(), v.end(), [&](int j) {
      return !std::binary_search(sample.begin(), sample.end(), j);
    });
    if (p != v.end()) out.push_back(*p);
    return p != v.end();
  };
  for (int a = node; a >= 1; a >>= 1)
    for (int y : l.far[a])
      if (in_box(test, y) == 0 && !add_first_new(spread[y]))
        add_first_new(first_points(t, spread, y, in_box(sample, y) + 1));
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
