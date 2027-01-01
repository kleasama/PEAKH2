// Cluster tree, interaction lists, colours, far-field samples.
#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <set>

#include "check.hpp"
#include "kernel_point.hpp"
#include "sample.hpp"
#include "tree.hpp"

using namespace ph2;

namespace {
Tree tree(const std::vector<double>& x, int nleaf, double gap = 0) {  // 0: always at the median
  return build_tree(x, nleaf, gap);
}
std::vector<double> tree_order(const Tree& t, const std::vector<double>& pts) {
  std::vector<double> x(pts.size());
  for (int i = 0; i < t.n; i++) std::copy_n(&pts[3 * t.perm[i]], 3, &x[3 * i]);
  return x;
}
std::vector<std::vector<double>> clouds() {
  return {ellipsoid(700, {1, 0.6, 0.35}).x, ellipsoid(333, {1, 1, 8}).x, two_plates(800, 0.05).x};
}
// Ellipsoid with the semi-axis 0.3 above and 0.1 below: the sides have different numbers of points.
std::vector<double> flat_half(int n) {
  auto x = ellipsoid(n, {1, 0.6, 0.3}).x;
  for (std::size_t i = 2; i < x.size(); i += 3) x[i] /= x[i] < 0 ? 3 : 1;
  return x;
}
// From a point to a box.
double squared_distance(const Box3& b, const double* x) {
  double d = 0;
  for (int a = 0; a < 3; a++) d += std::pow(std::max({0.0, b.lo[a] - x[a], x[a] - b.hi[a]}), 2);
  return d;
}
// Graph distance 0, 1, 2 or 3 (= more) of 2 nodes, from the box geometry only.
int hops(const Tree& t, int level, int a, int b, double eta) {
  if (a == b) return 0;
  if (!admissible(t.box[a], t.box[b], eta)) return 1;
  for (int c = t.first(level); c < 2 * t.first(level); c++)
    if (!admissible(t.box[a], t.box[c], eta) && !admissible(t.box[c], t.box[b], eta)) return 2;
  return 3;
}
}  // namespace

TEST(rank_median_split_sizes) {
  const auto x = ellipsoid(1023, {1, 0.6, 0.35}).x;
  for (int n : {1, 7, 8, 9, 64, 1000, 1023}) {
    const Tree t = tree({x.begin(), x.begin() + 3 * n}, 8);
    auto p = t.perm;
    std::sort(p.begin(), p.end());
    for (int i = 0; i < n; i++) CHECK(p[i] == i);
    for (int l = 0; l <= t.depth; l++)
      for (int i = t.first(l); i < 2 * t.first(l); i++) CHECK(t.size(i) == n >> l || t.size(i) == (n >> l) + 1);
    int leaf = 0, above = 9;
    for (int i = t.first(t.depth); i < t.nodes(); i++) leaf = std::max(leaf, t.size(i));
    if (t.depth) above = t.size(3 * t.first(t.depth - 1) / 2);
    CHECK(leaf <= 8);
    CHECK(above >= 8);  // the tree is not deeper than necessary
  }
}

TEST(no_leaf_is_empty) {
  const auto x = ellipsoid(1000, {1, 0.6, 0.35}).x;
  for (int n : {1, 3, 5, 33, 100, 1000})
    for (int nleaf : {1, 2, 3})
      for (double gap : {0.0, 0.005, 0.02, 0.1}) {
        const Tree t = tree({x.begin(), x.begin() + 3 * n}, nleaf, gap);
        int low = n, sum = 0;
        for (int i = t.first(t.depth); i < t.nodes(); i++) low = std::min(low, t.size(i)), sum += t.size(i);
        CHECK(low >= 1 && sum == n);
        CHECK(t.depth == 0 || n > nleaf);
        CHECK(2 * t.count(t.depth) > n || (n - 1) / t.count(t.depth) + 1 <= nleaf);  // the tree is deep enough
      }
}

TEST(split_is_at_the_median_of_the_longest_side) {
  for (const auto& x : clouds()) {
    const Tree t = tree(x, 20);
    for (int i = 1; i < t.first(t.depth); i++) {
      const Box3 &b = t.box[i], &l = t.box[2 * i], &r = t.box[2 * i + 1];
      double side = 0, gap = -1e300;
      for (int c = 0; c < 3; c++) side = std::max(side, b.hi[c] - b.lo[c]);
      for (int c = 0; c < 3; c++) {
        if (b.hi[c] - b.lo[c] == side) gap = std::max(gap, r.lo[c] - l.hi[c]);
        CHECK(std::min(l.lo[c], r.lo[c]) == b.lo[c] && std::max(l.hi[c], r.hi[c]) == b.hi[c]);
      }
      CHECK(gap >= 0);
    }
  }
}

TEST(tree_does_not_depend_on_the_input_order) {
  const auto x = ellipsoid(500, {1, 0.6, 0.35}).x;
  std::vector<int> s(500);
  std::iota(s.begin(), s.end(), 0);
  std::shuffle(s.begin(), s.end(), std::mt19937(1));
  std::vector<double> y;
  for (int i : s) y.insert(y.end(), &x[3 * i], &x[3 * i] + 3);
  const Tree a = tree(x, 16), b = tree(y, 16);
  for (int i = 0; i < 500; i++) CHECK(a.perm[i] == s[b.perm[i]]);
  const Spread p = spread_points(a, tree_order(a, x)), q = spread_points(b, tree_order(b, y));
  CHECK(p.at == q.at && p.gap == q.gap);
}

TEST(equal_coordinates_are_ordered_by_number) {
  std::vector<double> x(3 * 40, 1.0);
  const Tree t = tree(x, 5);
  for (int i = 0; i < 40; i++) CHECK(t.perm[i] == i);
}

TEST(gap_split_keeps_sheets_apart) {
  // 200 points on a line, a gap of 0.5 after `cut` points.
  const auto split = [](int cut, double gap) {
    std::vector<double> x;
    for (int i = 0; i < 200; i++) x.insert(x.end(), {i / 200.0 + (i < cut ? 0 : 0.5), 0, 0});
    return tree(x, 50, gap).size(2);
  };
  CHECK(split(75, 0.1) == 75 && split(125, 0.1) == 125);    // limits of the middle 25 %
  CHECK(split(74, 0.1) == 100 && split(126, 0.1) == 100);
  CHECK(split(80, 0) == 100);     // option off
  CHECK(split(80, 0.5) == 100);   // gap below the threshold
  std::vector<double> x;  // 2 gaps: the largest one, not the last one
  for (int i = 0; i < 200; i++) x.insert(x.end(), {i / 200.0 + (i < 90 ? 0 : 0.5) + (i < 110 ? 0 : 0.3), 0, 0});
  CHECK(tree(x, 50, 0.1).size(2) == 90);
}

// The rule of eq:gap with a full sort of each box.
TEST(split_is_equal_to_a_split_after_a_full_sort) {
  auto all = clouds();
  all.push_back(flat_half(2000));
  std::vector<double> steps;  // equal gaps and equal points
  for (int i = 0; i < 300; i++) steps.insert(steps.end(), {double(i / 7), double(i % 2), 0});
  all.push_back(steps);
  for (const auto& x : all)
    for (double gap : {0.0, 0.005, 0.02, 0.1, 0.3}) {
      const Tree t = tree(x, 10, gap);
      std::vector<int> p(x.size() / 3), begin;  // begin: of the leaves
      std::iota(p.begin(), p.end(), 0);
      const std::function<void(int, int, int)> split = [&](int beg, int end, int leaves) {
        const int n = end - beg, need = leaves / 2;
        const auto value = [&](int k, int c) { return x[3 * p[beg + k] + c]; };
        double side = -1;
        int ax = 0, cut = n / 2;
        for (int c = 0; c < 3; c++) {
          double lo = 1e300, hi = -1e300;
          for (int k = 0; k < n; k++) lo = std::min(lo, value(k, c)), hi = std::max(hi, value(k, c));
          if (hi - lo > side) side = hi - lo, ax = c;
        }
        std::sort(&p[beg], &p[beg] + n, [&](int i, int j) {
          return std::pair(x[3 * i + ax], i) < std::pair(x[3 * j + ax], j);
        });
        if (leaves == 1) return begin.push_back(beg);
        double most = gap * side;
        for (int k = std::max(need, 3 * n / 8); gap > 0 && k <= std::min(n - need, 5 * n / 8); k++)
          if (value(k, ax) - value(k - 1, ax) > most) most = value(k, ax) - value(k - 1, ax), cut = k;
        split(beg, beg + cut, need), split(beg + cut, end, need);
      };
      split(0, int(p.size()), t.count(t.depth));
      CHECK(t.perm == p);
      CHECK(begin == std::vector<int>(&t.beg[t.first(t.depth)], t.beg.data() + t.nodes()));
    }
}

// The upper half has more points than the lower half: the median leaves some of them in a box with the lower side.
// Such a leaf is as wide as the body is thick, and all leaves around it are its neighbours.
TEST(leaves_do_not_join_2_sides_of_a_body) {
  const auto x = flat_half(32000);
  const auto colours = [&](double gap) {
    const Tree t = tree(x, 50, gap);
    return colour_level(t, build_lists(t, 2), t.depth).size();
  };
  CHECK(colours(0.3) <= 40);  // 25
  CHECK(colours(0) >= 100);   // 150: the case needs the gap split
}

TEST(ellipsoid_and_sphere_have_no_gap) {
  for (int n : {1000, 8000, 32000})
    for (double y : {0.6, 1.0}) {
      const auto x = ellipsoid(n, {1, y, y == 1 ? 1 : 0.35}).x;
      CHECK(tree(x, 50, 0.3).perm == tree(x, 50).perm);
    }
}

TEST(tree_rejects_empty_input) {
  CHECK_THROWS(tree({}, 8), std::invalid_argument);
  CHECK_THROWS(tree({0, 0, 0}, 0), std::invalid_argument);
}

TEST(box_distance_and_admissibility) {
  const Box3 a{{0, 0, 0}, {1, 2, 2}}, b{{4, 6, 1}, {5, 6, 3}}, c{{1, 0, 0}, {2, 2, 2}};
  CHECK_LE(std::abs(diam(a) - 3), 1e-15);
  CHECK_LE(std::abs(dist(a, b) - 5), 1e-15);  // 3-4-5 triangle, overlap in z
  CHECK(dist(b, a) == dist(a, b) && dist(a, c) == 0);
  CHECK(admissible(a, b, 0.61) && !admissible(a, b, 0.59));
  CHECK(!admissible(a, c, 1e9));  // boxes in contact are never far
}

TEST(lists_follow_the_rule_at_its_limit) {
  // Regular mesh: for some pairs of boxes the diameter is equal to the distance, up to the rounding.
  const Tree t = tree(two_plates(1058, 0.3).x, 50, 0.3);
  const Lists l = build_lists(t, 1);
  int limit = 0;
  for (int s = 1; s < t.nodes(); s++) {
    const auto far = [&](int r) { return admissible(t.box[s], t.box[r], 1); };
    CHECK(std::none_of(l.near[s].begin(), l.near[s].end(), far) && std::all_of(l.far[s].begin(), l.far[s].end(), far));
    for (int r : l.far[s])
      limit += std::max(diam(t.box[s]), diam(t.box[r])) > dist(t.box[s], t.box[r]) * (1 - 1e-14);
  }
  CHECK(limit > 0);
}

TEST(traversal_covers_each_index_pair_one_time) {
  for (const auto& x : clouds())
    for (double eta : {1.0, 2.0, 3.0}) {
      const Tree t = tree(x, 16);
      const Lists l = build_lists(t, eta);
      const int n = int(t.n);
      std::vector<int> hit(std::size_t(n) * n, 0);
      const auto mark = [&](int s, int r) {
        for (int i = t.beg[s]; i < t.end[s]; i++)
          for (int j = t.beg[r]; j < t.end[r]; j++) hit[std::size_t(i) * n + j]++;
      };
      int top = t.depth + 1;
      for (int s = 1; s < t.nodes(); s++) {
        for (const auto* v : {&l.near[s], &l.far[s], &l.ring[s]}) CHECK(std::is_sorted(v->begin(), v->end()));
        for (int r : l.far[s]) {
          mark(s, r);
          CHECK(admissible(t.box[s], t.box[r], eta) && level_of(s) == level_of(r));
          top = std::min(top, level_of(s));
        }
        if (level_of(s) == t.depth) for (int r : l.near[s]) mark(s, r);
      }
      CHECK(std::count(hit.begin(), hit.end(), 1) == std::int64_t(n) * n);
      CHECK(l.top == top);
    }
}

TEST(near_and_ring_are_graph_distance_1_and_2) {
  for (const auto& x : clouds()) {
    const Tree t = tree(x, 16);
    const Lists l = build_lists(t, 2);
    for (int lev = 0; lev <= t.depth; lev++)
      for (int a = t.first(lev); a < 2 * t.first(lev); a++)
        for (int b = t.first(lev); b < 2 * t.first(lev); b++) {
          const int h = hops(t, lev, a, b, 2);
          CHECK(l.is_near(a, b) == (h <= 1));
          CHECK(std::binary_search(l.ring[a].begin(), l.ring[a].end(), b) == (h == 2));
        }
  }
}

TEST(tree_without_far_pairs) {
  const auto pts = ellipsoid(40, {1, 1, 1}).x;
  const Tree t = tree(pts, 20);
  const Lists l = build_lists(t, 0.1);
  CHECK(l.top == t.depth + 1);
  CHECK(l.near[2] == std::vector<int>({2, 3}) && l.ring[2].empty());
  const auto x = tree_order(t, pts);
  CHECK(far_sample(t, l, spread_points(t, x), x, 2, 10).empty());
}

TEST(colour_classes_have_distance_above_2) {
  for (const auto& x : clouds()) {
    const Tree t = tree(x, 8);
    const Lists l = build_lists(t, 2);
    for (int lev = 0; lev <= t.depth; lev++) {
      const auto cls = colour_level(t, l, lev);
      std::vector<int> all;
      for (const auto& c : cls) {
        all.insert(all.end(), c.begin(), c.end());
        for (int a : c)
          for (int b : c) CHECK(a == b || hops(t, lev, a, b, 2) == 3);
      }
      std::sort(all.begin(), all.end());
      CHECK(int(all.size()) == t.count(lev) && std::unique(all.begin(), all.end()) == all.end());
      std::size_t deg = 0;  // greedy bound: degree of the squared graph + 1
      for (int a = t.first(lev); a < 2 * t.first(lev); a++) deg = std::max(deg, l.near[a].size() + l.ring[a].size());
      CHECK(cls.size() <= deg);
    }
  }
}

TEST(bit_reversed_prefix_is_spread) {
  // The limit of the numbers is N < 2^31.
  CHECK(bit_reversed((1 << 30) + 1, 3) == std::vector<int>({0, 1 << 30, 1 << 29}));
  CHECK(bit_reversed(8, 8) == std::vector<int>({0, 4, 2, 6, 1, 5, 3, 7}));
  CHECK(bit_reversed(6, 9) == std::vector<int>({0, 4, 2, 1, 5, 3}));
  CHECK(bit_reversed(0, 3).empty());
  for (int n : {5, 64, 100, 257})
    for (int c = 1; c <= n; c++) {
      auto p = bit_reversed(n, c);
      const auto full = bit_reversed(n, n);
      CHECK(int(p.size()) == c && std::equal(p.begin(), p.end(), full.begin()));
      std::sort(p.begin(), p.end());
      p.push_back(n);
      int gap = p[0];
      for (int i = 0; i < c; i++) gap = std::max(gap, p[i + 1] - p[i]);
      CHECK(p[0] == 0 && gap * c <= 4 * n);  // each gap is at most 4 times the mean gap
      CHECK(std::adjacent_find(p.begin(), p.end()) == p.end());
    }
}

// Independent rule: the distances are computed again for each new point.  On a mesh of powers of 2 many distances are
// equal: then each of these points is correct.  DoFs on 1 point follow each other and have the same gap.
TEST(spread_points_are_in_farthest_point_order) {
  std::vector<double> twins;
  for (int i = 0; i < 100; i++) twins.insert(twins.end(), {double(i / 40), 0, 0});  // 3 different points
  for (const auto& pts : {ellipsoid(700, {1, 0.6, 0.35}).x, two_plates(512, 0.125).x, twins}) {
    const Tree t = tree(pts, 90);
    const auto p = tree_order(t, pts);
    const Spread spread = spread_points(t, p);
    const auto distance = [&](int i, const double* y) {
      return std::pow(p[3 * i] - y[0], 2) + std::pow(p[3 * i + 1] - y[1], 2) + std::pow(p[3 * i + 2] - y[2], 2);
    };
    for (int x = 1; x < t.nodes(); x++) {
      std::vector<int> from;
      if (level_of(x) == t.depth)
        for (int i = t.beg[x]; i < t.end[x]; i++) from.push_back(i);
      else
        for (int ch : {2 * x, 2 * x + 1}) from.insert(from.end(), spread.at[ch].begin(), spread.at[ch].end());
      const Box3& b = t.box[x];
      const double centre[3] = {(b.lo[0] + b.hi[0]) / 2, (b.lo[1] + b.hi[1]) / 2, (b.lo[2] + b.hi[2]) / 2};
      std::vector<int> have;
      for (std::size_t q = 0; q < spread.at[x].size(); q++) {
        const int chosen = spread.at[x][q];
        double most = -1e300, value = 1e300;
        bool twin = false;  // a DoF on the last point is not in the list
        for (int i : from) {
          if (std::find(have.begin(), have.end(), i) != have.end()) continue;
          double d = have.empty() ? -distance(i, centre) : 1e300;
          for (int j : have) d = std::min(d, distance(i, &p[3 * j]));
          most = std::max(most, d);
          if (i == chosen) value = d;
          twin = twin || (!have.empty() && distance(i, &p[3 * have.back()]) == 0);
        }
        CHECK(value == (twin ? 0 : most));
        const double gap = have.empty() ? diam(b) : twin ? spread.gap[x][q - 1] : std::sqrt(most);
        CHECK_LE(std::abs(spread.gap[x][q] - gap), 1e-15 * diam(b));
        have.push_back(chosen);
      }
      CHECK(have.size() == std::min<std::size_t>(64, from.size()) && spread.gap[x].size() == have.size());
    }
  }
}

// Vector kernel, 3 DoFs on each point: columns of 1 field only hide the other fields from the sample and from its test.
TEST(columns_are_of_all_fields) {
  const auto p = ellipsoid(1000, {1, 1, 1}).x;
  std::vector<double> pts;
  for (int i = 0; i < 3000; i++) pts.insert(pts.end(), &p[i / 3 * 3], &p[i / 3 * 3] + 3);
  const Tree t = tree(pts, 60);
  const std::vector<double> x = tree_order(t, pts);
  const Lists l = build_lists(t, 2);
  const Spread spread = spread_points(t, x);
  int whole = 0;
  for (int s = t.first(t.depth); s < t.nodes(); s++) {
    std::map<int, std::set<int>> fields;  // [point]: its columns in the sample
    for (int j : far_sample(t, l, spread, x, s, 100)) fields[t.perm[j] / 3].insert(t.perm[j] % 3);
    for (const auto& f : fields) whole += f.second.size() == 3;
    CHECK(fields.size() <= 45);  // 34 points if no box has a part of a point
  }
  CHECK(whole > 25 * t.count(t.depth));

  int columns = 0, boxes = 0;
  for (int s = 1; s < t.nodes(); s++) {
    const auto near = far_nearest(t, l, x, s, 1000, {5});
    for (int a = s; a >= 1; a >>= 1)
      for (int y : l.far[a]) {
        std::set<int> point, dofs;  // the point and its DoFs in the box y
        for (int j : near)
          if (t.beg[y] <= j && j < t.end[y]) columns++, point.insert(t.perm[j] / 3), dofs.insert(j);
        CHECK(point.size() == 1);
        for (int j = t.beg[y]; j < t.end[y]; j++) CHECK(dofs.count(j) == (j != 5 && point.count(t.perm[j] / 3)));
        boxes++;
      }
  }
  CHECK(columns > 2.5 * boxes);  // a box can have a part of a point
}

TEST(far_sample_is_in_the_far_field) {
  const auto pts = ellipsoid(900, {1, 0.6, 0.35}).x;
  const Tree t = tree(pts, 16);
  const auto x = tree_order(t, pts);
  const Spread spread = spread_points(t, x);
  const Lists l = build_lists(t, 2);
  for (int s = t.first(l.top); s < t.nodes(); s++) {
    std::set<int> far;
    for (int i = 0; i < t.n; i++) far.insert(far.end(), i);
    for (int r : l.near[s])
      for (int i = t.beg[r]; i < t.end[r]; i++) far.erase(i);
    CHECK(far_size(t, l, s) == std::int64_t(far.size()));
    std::map<int, double> ratio;  // of the points in the orders of the far boxes
    for (int a = s; a >= 1; a >>= 1)
      for (int r : l.far[a])
        for (std::size_t q = 0; q < spread.at[r].size(); q++)
          ratio[spread.at[r][q]] = spread.gap[r][q] / std::sqrt(squared_distance(t.box[s], &x[3 * spread.at[r][q]]));
    for (int count : {1, 10, 40, 300, 1800}) {
      const auto p = far_sample(t, l, spread, x, s, count);
      const std::set<int> q(p.begin(), p.end());
      CHECK(q.size() == p.size() && p.size() == std::min(far.size(), std::size_t(count)));  // no short sample
      CHECK(std::includes(far.begin(), far.end(), q.begin(), q.end()));
      if (count == 1800) CHECK(q == far);  // a large count takes the full far field
      double in = 1e300, out = 0;          // least ratio in the sample, largest ratio of the others
      for (const auto& [j, v] : ratio) q.count(j) ? in = std::min(in, v) : out = std::max(out, v);
      CHECK(out <= in * (1 + 1e-12));
      if (p.size() >= ratio.size()) CHECK(out == 0);  // first these points, then the others
    }
  }
}

// 1 point far from 399 others in the same box: in each sample.
TEST(a_point_that_stands_alone_is_in_the_sample) {
  auto pts = ellipsoid(400, {0.01, 0.01, 0.01}).x;
  for (int i = 0; i < 400; i++) pts[3 * i] += 3;
  pts[3 * 123 + 1] = 0.5;
  const auto other = ellipsoid(400, {0.3, 0.3, 0.3}).x;
  pts.insert(pts.end(), other.begin(), other.end());
  const Tree t = tree(pts, 400);
  const auto x = tree_order(t, pts);
  const int s = pts[3 * t.perm[0]] < 1 ? 2 : 3;
  const auto p = far_sample(t, build_lists(t, 2), spread_points(t, x), x, s, 2);
  CHECK(t.depth == 1 && p.size() == 2 && (t.perm[p[0]] == 123 || t.perm[p[1]] == 123));
}

TEST(columns_that_test_the_id) {
  const auto pts = ellipsoid(900, {1, 0.6, 0.35}).x;
  const Tree t = tree(pts, 16);
  const Lists l = build_lists(t, 2);
  const std::vector<double> x = tree_order(t, pts);
  const Spread spread = spread_points(t, x);
  const auto off = [&](int s, int i) { return squared_distance(t.box[s], &x[3 * i]); };
  int left_out = 0;  // boxes that are not among the nearest
  for (int s = t.first(l.top); s < t.nodes(); s++) {
    std::vector<int> smp = far_sample(t, l, spread, x, s, 40);
    const int count = s % 2 == 0 ? 16 : 100;  // the default; all boxes
    const auto near = far_nearest(t, l, x, s, count, smp);
    // Independent rule: the nearest boxes of all lists, from each the nearest point that is not in the sample.
    std::vector<std::pair<double, int>> box;
    for (int a = s; a >= 1; a >>= 1)
      for (int y : l.far[a]) box.emplace_back(dist(t.box[s], t.box[y]), y);
    std::sort(box.begin(), box.end());
    left_out += int(box.size()) > count;
    CHECK(box.size() < 100);
    std::size_t k = 0;
    for (std::size_t b = 0; b < std::min<std::size_t>(count, box.size()); b++) {
      double best = 1e300;
      for (int i = t.beg[box[b].second]; i < t.end[box[b].second]; i++)
        if (std::find(smp.begin(), smp.end(), i) == smp.end()) best = std::min(best, off(s, i));
      if (best == 1e300) continue;
      CHECK(k < near.size());
      if (k == near.size()) break;
      CHECK(std::find(smp.begin(), smp.end(), near[k]) == smp.end());
      CHECK(t.beg[box[b].second] <= near[k] && near[k] < t.end[box[b].second]);
      CHECK_LE(std::abs(off(s, near[k]) - best), 1e-14);
      k++;
    }
    CHECK(k == near.size());

    std::set<int> far;
    for (int a = s; a >= 1; a >>= 1)
      for (int y : l.far[a])
        for (int i = t.beg[y]; i < t.end[y]; i++) far.insert(i);
    const auto r = far_random(t, l, s, 4000, 3);
    CHECK(r == far_random(t, l, s, 4000, 3) && (far.empty() || r != far_random(t, l, s, 4000, 4)));
    CHECK(r.size() == (far.empty() ? 0 : 4000));
    const std::set<int> q(r.begin(), r.end());
    CHECK(std::includes(far.begin(), far.end(), q.begin(), q.end()));
    CHECK(q.size() > 0.95 * far.size() || far.empty());  // no part of the far field is left out
  }
  CHECK(left_out > 0);
  CHECK(far_random(t, l, 1, 10, 0).empty() && far_nearest(t, l, x, 1, 10, {}).empty());
  std::vector<int> v{5, 1};
  add_new(v, {1, 7, 5, 7, 2});
  CHECK((v == std::vector<int>{5, 1, 7, 2}));
}

// Each box in the far lists of a node and of its ancestors gives 1 point that is not one of the columns; a box without
// such a point gives none.
TEST(each_far_box_has_a_test_column) {
  const auto pts = ellipsoid(900, {1, 0.6, 0.35}).x;
  const Tree t = tree(pts, 16);
  const Lists l = build_lists(t, 2);
  const auto x = tree_order(t, pts);
  const Spread spread = spread_points(t, x);
  int full = 0, own = 0, upper = 0;
  for (int count : {40, 300})
    for (int s = 1; s < t.nodes(); s++) {
      const auto columns = far_sample(t, l, spread, x, s, count), out = far_each(t, l, s, columns, 0);
      std::size_t k = 0;
      for (int a = s; a >= 1; a >>= 1)
        for (int y : l.far[a]) {
          const auto in = [&](int i) { return t.beg[y] <= i && i < t.end[y]; };
          if (std::count_if(columns.begin(), columns.end(), in) == t.size(y)) {
            full++;
            continue;
          }
          (a == s ? own : upper)++;
          const int j = k < out.size() ? out[k++] : -1;
          CHECK(in(j) && std::find(columns.begin(), columns.end(), j) == columns.end());
        }
      CHECK(k == out.size());
    }
  CHECK(full > 0 && own > 0 && upper > 0);
}

// The place in the box is random: in other rounds each other point of the far field has its turn.
TEST(test_columns_of_the_far_boxes_leave_no_point_out) {
  const auto pts = ellipsoid(900, {1, 0.6, 0.35}).x;
  const Tree t = tree(pts, 16);
  const Lists l = build_lists(t, 2);
  const auto x = tree_order(t, pts);
  const int s = t.nodes() - 1;
  const auto columns = far_sample(t, l, spread_points(t, x), x, s, 40);
  std::set<int> seen(columns.begin(), columns.end());
  for (int seed = 0; seed < 2000; seed++)
    for (int j : far_each(t, l, s, columns, seed)) seen.insert(j);
  CHECK(std::int64_t(seen.size()) == far_size(t, l, s));
}

// A node takes the entries of its test columns from its children: they have the same points in its far field.
TEST(children_have_the_test_columns_of_the_parent) {
  const auto pts = ellipsoid(900, {1, 0.6, 0.35}).x;
  const Tree t = tree(pts, 16);
  const Lists l = build_lists(t, 2);
  int own = 0, upper = 0;
  for (int s = 2; s < t.nodes(); s++) {
    const auto each = far_each(t, l, s, {}, 7), parent = far_each(t, l, s / 2, {}, 7);
    CHECK(each.size() == parent.size() + l.far[s].size());
    CHECK(std::equal(parent.begin(), parent.end(), each.end() - parent.size()));
    if (far_size(t, l, s / 2) == 0) continue;
    const auto draw = far_random(t, l, s, 50, 7), above = far_random(t, l, s / 2, 50, 7);
    for (int i = 0; i < 50; i++) {
      const bool in = std::any_of(l.far[s].begin(), l.far[s].end(),
                                  [&](int y) { return t.beg[y] <= draw[i] && draw[i] < t.end[y]; });
      CHECK(in || draw[i] == above[i]);
      (in ? own : upper)++;
    }
  }
  CHECK(own > 0 && upper > 0);
}
