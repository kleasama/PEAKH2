#include "sample.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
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
      // Random order: of the DoFs on 1 point (vector kernels) each field can be the first.
      std::sort(from.begin(), from.end(),
                [&](int i, int j) { return pseudo_random(b, 0, i) < pseudo_random(b, 0, j); });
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
      double d = 0;
      for (int a = 0; a < 3; a++) {
        const double p = point(j)[a], g = std::max({0.0, t.box[node].lo[a] - p, p - t.box[node].hi[a]});
        d += g * g;
      }
      const bool same = !at.empty() && std::equal(point(j), point(j) + 3, point(at[0]));
      if ((!at.empty() && !same && d >= best) || std::binary_search(have.begin(), have.end(), j)) continue;
      if (!same) best = d, at.clear();
      at.push_back(j);
    }
    out.insert(out.end(), at.begin(), at.end());
  }
  return out;
}

std::vector<int> far_each(const Tree& t, const Lists& l, int node, std::vector<int> columns) {
  std::sort(columns.begin(), columns.end());
  std::vector<int> out;
  for (int a = node; a >= 1; a >>= 1)
    for (int y : l.far[a]) {
      auto used = std::lower_bound(columns.begin(), columns.end(), t.beg[y]);
      const int left = t.size(y) - int(std::lower_bound(used, columns.end(), t.end[y]) - used);
      if (left == 0) continue;
      int j = t.beg[y] + int(pseudo_random(node, columns.size(), y) % std::uint64_t(left));
      for (; used != columns.end() && *used <= j; ++used) j++;  // skips the columns that exist
      out.push_back(j);
    }
  return out;
}

std::vector<int> far_random(const Tree& t, const Lists& l, int node, int count, std::uint64_t seed) {
  std::vector<int> box, out;
  std::vector<std::int64_t> end;
  std::int64_t total = 0;
  for (int a = node; a >= 1; a >>= 1)
    for (int y : l.far[a]) box.push_back(y), end.push_back(total += t.size(y));
  for (int i = 1; i <= count && total > 0; i++) {
    const std::int64_t q = std::int64_t(pseudo_random(node, seed, i) % std::uint64_t(total));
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
