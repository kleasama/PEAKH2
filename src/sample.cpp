#include "sample.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <tuple>
#include <utility>

#include "threads.hpp"

namespace ph2 {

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
// splitmix64: number i of the sequence of a node.
std::uint64_t pseudo_random(int node, std::uint64_t seed, int i) {
  std::uint64_t r = seed + std::uint64_t(node) * 0xd1342543de82ef95u + std::uint64_t(i) * 0x9e3779b97f4a7c15u;
  r = (r ^ (r >> 30)) * 0xbf58476d1ce4e5b9u;
  r = (r ^ (r >> 27)) * 0x94d049bb133111ebu;
  return r ^ (r >> 31);
}
// Not inline, as admissible() of tree.cpp: on a regular mesh many distances are equal, up to the rounding.
[[gnu::noinline]] double squared_distance(const double* x, const double* y) {
  double s = 0;
  for (int c = 0; c < 3; c++) s += (x[c] - y[c]) * (x[c] - y[c]);
  return s;
}
// 0 in the box.
double distance(const double* x, const Box3& b) {
  double s = 0;
  for (int c = 0; c < 3; c++) s += std::pow(std::max({0.0, b.lo[c] - x[c], x[c] - b.hi[c]}), 2);
  return std::sqrt(s);
}
// At most 64 of the positions `from` in the box b: first the one nearest to the centre, then always the one with the
// largest distance to its nearest point in the list.  Equal distances: the first in `from`.
void farthest_points(const std::vector<double>& x, const std::vector<int>& from, const Box3& b, std::vector<int>& at,
                     std::vector<double>& gap) {
  constexpr std::size_t most = 64;
  const double centre[3] = {(b.lo[0] + b.hi[0]) / 2, (b.lo[1] + b.hi[1]) / 2, (b.lo[2] + b.hi[2]) / 2};
  const auto point = [&](std::size_t i) { return &x[3 * std::size_t(from[i])]; };
  std::vector<double> d;  // squared distance to the nearest point in the list; -1: in the list
  for (std::size_t i = 0; i < from.size(); i++) d.push_back(squared_distance(point(i), centre));
  std::size_t next = std::min_element(d.begin(), d.end()) - d.begin();
  std::fill(d.begin(), d.end(), HUGE_VAL);
  for (double g = diam(b); at.size() < most && at.size() < from.size(); g = std::sqrt(d[next])) {
    const double* chosen = point(next);
    for (std::size_t i = 0; i < d.size(); i++) {
      d[i] = std::min(d[i], squared_distance(point(i), chosen));
      if (d[i] == 0) at.push_back(from[i]), gap.push_back(g), d[i] = -1;
    }
    next = std::max_element(d.begin(), d.end()) - d.begin();
  }
  at.resize(std::min(most, at.size()));
  gap.resize(at.size());
}
}  // namespace

Spread spread_points(const Tree& t, const std::vector<double>& x) {
  Spread s;
  s.at.resize(t.nodes()), s.gap.resize(t.nodes());
  for (int l = t.depth; l >= 0; l--)
    pfor(t.count(l), [&](std::int64_t i) {
      const int b = t.first(l) + int(i);
      std::vector<int> from(l == t.depth ? t.size(b) : 0);
      std::iota(from.begin(), from.end(), t.beg[b]);
      if (l < t.depth)
        for (int ch : {2 * b, 2 * b + 1}) from.insert(from.end(), s.at[ch].begin(), s.at[ch].end());
      farthest_points(x, from, t.box[b], s.at[b], s.gap[b]);
    });
  return s;
}

std::int64_t far_size(const Tree& t, const Lists& l, int node) {
  std::int64_t s = 0;
  for (int a = node; a >= 1; a >>= 1)
    for (int y : l.far[a]) s += t.size(y);
  return s;
}

namespace {
// Tree position of DoF q of the far field of a node.
int far_position(const Tree& t, const Lists& l, int node, std::int64_t q) {
  for (int a = node; a >= 1; a >>= 1)
    for (int y : l.far[a]) {
      if (q < t.size(y)) return t.beg[y] + int(q);
      q -= t.size(y);
    }
  return -1;
}
}  // namespace

std::vector<int> far_sample(const Tree& t, const Lists& l, const Spread& spread, const std::vector<double>& x, int node,
                            int count) {
  struct Point {
    double ratio;  // gap / distance to the node
    int order, at;
  };
  std::vector<Point> points;
  for (int a = node; a >= 1; a >>= 1)
    for (int y : l.far[a])
      for (int i = 0; i < int(spread.at[y].size()); i++) {
        const int j = spread.at[y][i];
        points.push_back({spread.gap[y][i] / distance(&x[3 * std::size_t(j)], t.box[node]), i, j});
      }
  const auto end = points.begin() + std::min<std::size_t>(count, points.size());
  std::partial_sort(points.begin(), end, points.end(), [](const Point& a, const Point& b) {
    return std::tie(b.ratio, a.order, a.at) < std::tie(a.ratio, b.order, b.at);
  });
  std::vector<int> out;
  for (auto p = points.begin(); p != end; ++p) out.push_back(p->at);
  if (int(out.size()) == count) return out;
  // The far boxes have more points than their orders.
  std::vector<int> rest = bit_reversed(int(far_size(t, l, node)), count);
  for (int& j : rest) j = far_position(t, l, node, j);
  add_new(out, rest);
  out.resize(std::min(int(out.size()), count));
  return out;
}

std::vector<int> far_nearest(const Tree& t, const Lists& l, const std::vector<double>& x, int node, int count,
                             const std::vector<int>& skip) {
  auto have = skip;
  std::sort(have.begin(), have.end());
  std::vector<std::pair<double, int>> box;
  for (int a = node; a >= 1; a >>= 1)
    for (int y : l.far[a]) box.emplace_back(dist(t.box[node], t.box[y]), y);
  std::sort(box.begin(), box.end());
  if (int(box.size()) > count) box.resize(count);
  const auto point = [&](int j) { return &x[3 * std::size_t(j)]; };
  std::vector<int> out;
  for (const auto& e : box) {
    double best = 0;
    std::vector<int> at;  // all on 1 point: the fields of a vector kernel have different entries
    for (int j = t.beg[e.second]; j < t.end[e.second]; j++) {
      const double d = distance(point(j), t.box[node]);
      const bool same = !at.empty() && std::equal(point(j), point(j) + 3, point(at[0]));
      if ((!at.empty() && !same && d >= best) || std::binary_search(have.begin(), have.end(), j)) continue;
      if (!same) best = d, at.clear();
      at.push_back(j);
    }
    out.insert(out.end(), at.begin(), at.end());
  }
  return out;
}

std::vector<int> far_each(const Tree& t, const Lists& l, int node, std::vector<int> columns, std::uint64_t seed) {
  std::sort(columns.begin(), columns.end());
  std::vector<int> out;
  for (int a = node; a >= 1; a >>= 1)
    for (int y : l.far[a]) {
      const int n = t.size(y), first = int(pseudo_random(a, seed, y) % std::uint64_t(n));
      for (int i = 0; i < n; i++) {
        const int j = t.beg[y] + (first + i) % n;
        if (std::binary_search(columns.begin(), columns.end(), j)) continue;
        out.push_back(j);
        break;
      }
    }
  return out;
}

// Draw i is uniform in the far field.  If it is not in the far list of the node, draw i of the parent takes its place.
std::vector<int> far_random(const Tree& t, const Lists& l, int node, int count, std::uint64_t seed) {
  std::vector<int> out;
  if (far_size(t, l, node) == 0) return out;
  for (int i = 1; i <= count; i++)
    for (int a = node; a >= 1; a >>= 1) {
      std::int64_t q = std::int64_t(pseudo_random(a, seed, i) % std::uint64_t(far_size(t, l, a)));
      const auto y = std::find_if(l.far[a].begin(), l.far[a].end(), [&](int b) { return (q -= t.size(b)) < 0; });
      if (y == l.far[a].end()) continue;
      out.push_back(t.end[*y] + int(q));
      break;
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
