// Vectors of 3, index lists, full matrices and mesh edges for test_kernel and test_rwg.
#pragma once
#include <array>
#include <cmath>
#include <set>
#include <utility>
#include <vector>

#include "kernel.hpp"

namespace geometry {
using namespace ph2;
using V3 = std::array<double, 3>;
inline V3 at(const std::vector<double>& x, int i) { return {x[3 * i], x[3 * i + 1], x[3 * i + 2]}; }
inline V3 operator+(V3 a, V3 b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline V3 operator*(double s, V3 a) { return {s * a[0], s * a[1], s * a[2]}; }
inline V3 operator-(V3 a, V3 b) { return a + -1.0 * b; }
inline double dot(V3 a, V3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline V3 cross(V3 a, V3 b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline double len(V3 a) { return std::sqrt(dot(a, a)); }

inline std::vector<int> range(int n) {
  std::vector<int> v(n);
  for (int i = 0; i < n; i++) v[i] = i;
  return v;
}
inline Mat full(const Kernel& a) {
  Mat m(a.size(), a.size());
  a.block(range(a.size()), range(a.size()), m);
  return m;
}
// Directed edges; a surface with one orientation has each of them at most 1 time.
inline std::set<std::pair<int, int>> directed_edges(const Mesh& m) {
  std::set<std::pair<int, int>> e;
  for (std::size_t t = 0; t < m.t.size(); t += 3)
    for (int a = 0; a < 3; a++) e.insert({m.t[t + a], m.t[t + (a + 1) % 3]});
  return e;
}
}  // namespace geometry
