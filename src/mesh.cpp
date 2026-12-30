#include "mesh.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>
#include <utility>

namespace ph2 {

Mesh icosphere(int q, std::array<double, 3> s) {
  const double g = std::numbers::phi;
  const double p[12][3] = {{-1, g, 0}, {1, g, 0}, {-1, -g, 0}, {1, -g, 0}, {0, -1, g}, {0, 1, g},
                           {0, -1, -g}, {0, 1, -g}, {g, 0, -1}, {g, 0, 1}, {-g, 0, -1}, {-g, 0, 1}};
  const int f[20][3] = {{0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
                        {11, 10, 2}, {10, 7, 6}, {7, 1, 8}, {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8},
                        {3, 8, 9}, {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
  Mesh m;
  // A vertex key is the sorted list of (corner, weight): shared vertices get 1 number and 1 coordinate set.
  std::map<std::array<int, 6>, int> id;
  const auto vert = [&](const int* c, int a, int b) {
    std::array<std::pair<int, int>, 3> w{{{c[0], q - a - b}, {c[1], a}, {c[2], b}}};
    std::sort(w.begin(), w.end());
    std::array<int, 6> k{};
    int u = 0;
    for (const auto& [corner, weight] : w)
      if (weight > 0) k[u++] = corner + 1, k[u++] = weight;
    const auto [it, fresh] = id.try_emplace(k, int(m.v.size() / 3));
    if (fresh) {
      double x[3] = {0, 0, 0}, r = 0;
      for (int e = 0; e < u; e += 2)
        for (int d = 0; d < 3; d++) x[d] += p[k[e] - 1][d] * k[e + 1];
      for (double d : x) r += d * d;
      for (int d = 0; d < 3; d++) m.v.push_back(s[d] * x[d] / std::sqrt(r));
    }
    return it->second;
  };
  for (const auto& c : f)
    for (int a = 0; a < q; a++)
      for (int b = 0; a + b < q; b++) {
        const int v0 = vert(c, a, b), v1 = vert(c, a + 1, b), v2 = vert(c, a, b + 1);
        m.t.insert(m.t.end(), {v0, v1, v2});
        if (a + b + 1 < q) m.t.insert(m.t.end(), {v1, vert(c, a + 1, b + 1), v2});
      }
  return m;
}

Mesh plate(int nx, int ny, double lx, double ly) {
  Mesh m;
  for (int j = 0; j <= ny; j++)
    for (int i = 0; i <= nx; i++) m.v.insert(m.v.end(), {lx * i / nx, ly * j / ny, 0.0});
  for (int j = 0; j < ny; j++)
    for (int i = 0; i < nx; i++) {
      const int a = j * (nx + 1) + i;
      m.t.insert(m.t.end(), {a, a + 1, a + nx + 2, a, a + nx + 2, a + nx + 1});
    }
  return m;
}

Mesh box(int q) {
  Mesh m;
  std::map<std::array<int, 3>, int> id;  // a vertex of 2 or 3 faces gets 1 number
  for (int axis : {0, 1, 2})
    for (int side : {0, q}) {
      const auto vert = [&](int a, int b) {
        std::array<int, 3> p;
        p[axis] = side, p[(axis + 1) % 3] = side ? a : b, p[(axis + 2) % 3] = side ? b : a;  // normal outwards
        const auto [it, fresh] = id.try_emplace(p, int(m.v.size() / 3));
        if (fresh)
          for (int c : p) m.v.push_back(double(c) / q);
        return it->second;
      };
      for (int b = 0; b < q; b++)
        for (int a = 0; a < q; a++) {
          const int v0 = vert(a, b), v1 = vert(a + 1, b), v2 = vert(a + 1, b + 1), v3 = vert(a, b + 1);
          m.t.insert(m.t.end(), {v0, v1, v2, v0, v2, v3});
        }
    }
  return m;
}

}  // namespace ph2
