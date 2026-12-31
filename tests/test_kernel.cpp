// Synthetic point kernels and meshes.
#include <algorithm>
#include <numbers>

#include "check.hpp"
#include "geometry.hpp"
#include "kernel_point.hpp"

using namespace geometry;
using std::numbers::pi;

namespace {
double volume(const Mesh& m) {  // divergence theorem: positive if the normals point outwards
  double s = 0;
  for (std::size_t t = 0; t < m.t.size(); t += 3)
    s += dot(at(m.v, m.t[t]), cross(at(m.v, m.t[t + 1]), at(m.v, m.t[t + 2]))) / 6;
  return s;
}
}  // namespace

TEST(normals_point_out_of_the_body) {
  for (const PointCloud& c : {ellipsoid(400, {1, 0.6, 0.35}), two_plates(200, 0.1)}) {
    const int n = int(c.x.size() / 3);
    double top = -1, unit = 0;
    for (int i = 0; i < n; i++) {  // convex body: each point is behind each tangent plane
      unit = std::max(unit, std::abs(len(at(c.n, i)) - 1));
      for (int j = 0; j < n; j++) top = std::max(top, dot(at(c.x, j) - at(c.x, i), at(c.n, i)));
    }
    CHECK_LE(top, 1e-14);
    CHECK_LE(unit, 1e-14);
  }
}

TEST(point_weights_integrate_polynomials) {
  const PointCloud s = ellipsoid(2000, {1, 1, 1}), p = two_plates(800, 0.3);
  double x2 = 0, xy = 0, z = 0, z2 = 0, q = 0;
  for (int i = 0; i < 2000; i++) {
    const V3 x = at(s.x, i);
    x2 += s.w * x[0] * x[0], z2 += s.w * x[2] * x[2], xy += s.w * x[0] * x[1], z += s.w * x[2];
  }
  for (std::size_t i = 0; i < p.x.size(); i += 3) q += p.w * p.x[i] * p.x[i + 1] * p.x[i + 2];
  CHECK_LE(std::abs(x2 - 4 * pi / 3), 1e-5);
  CHECK_LE(std::abs(z2 - 4 * pi / 3), 1e-5);
  CHECK_LE(std::abs(xy), 1e-5);
  CHECK_LE(std::abs(z), 1e-12);  // the heights are symmetric
  CHECK_LE(std::abs(q - 0.3 / 4), 1e-14);  // plate at z = 0.3 only
}

TEST(second_kind_entries_against_finite_differences) {
  const PointCloud c = ellipsoid(50, {1, 0.6, 0.35});
  const double k = 3, h = 1e-5;
  const Mat a = full(PointKernel(c, k));
  double err = 0, top = 0;
  for (int i = 0; i < 50; i++)
    for (int j = 0; j < 50; j++) {
      if (i == j) continue;
      const V3 x = at(c.x, i), y = at(c.x, j), n = at(c.n, j);
      const auto g = [&](double s) {
        const double r = len(y + s * n - x);
        return c.w * std::exp(cplx(0, k * r)) / (4 * pi * r);
      };
      err = std::max(err, std::abs(a(i, j) - ((g(h) - g(-h)) / (2 * h) - cplx(0, k) * g(0))));
      top = std::max(top, std::abs(a(i, j)));
    }
  CHECK_LE(err / top, 1e-7);
}

TEST(row_sums_against_the_potentials_of_a_sphere) {
  // Uniform density on the unit sphere, k = 0: 1/2 + double layer = 0, single layer S = 1.
  // Double layer = -S / 2 here; the matrix leaves out its self term.
  const int n = 2000;
  const PointCloud c = ellipsoid(n, {1, 1, 1});
  const Mat d = full(PointKernel(c, 0)), s = full(PointKernel(c, 0, true));
  double ed = 0, es = 0;
  for (int i = 0; i < n; i++) {
    cplx rd = 0, rs = 0;
    for (int j = 0; j < n; j++) rd += d(i, j), rs += s(i, j);
    ed = std::max(ed, std::abs(rd - 0.5 * s(i, i))), es = std::max(es, std::abs(rs - 1.0));
  }
  CHECK_LE(ed, 5e-3);
  CHECK_LE(es, 5e-3);  // the self term is 2e-2
}

TEST(icosphere_is_closed_and_oriented) {
  for (int q : {1, 2, 3, 5}) {
    const Mesh m = icosphere(q, {1, 0.6, 0.35});
    const int nv = int(m.v.size() / 3), nt = int(m.t.size() / 3);
    const auto e = directed_edges(m);
    CHECK(int(e.size()) == 3 * nt);
    for (const auto& [a, b] : e) CHECK(e.count({b, a}));
    CHECK(nt == 20 * q * q && nv - int(e.size()) / 2 + nt == 2);
    for (int i = 0; i < nv; i++) {
      const V3 x = at(m.v, i);
      CHECK_LE(std::abs(x[0] * x[0] + x[1] * x[1] / 0.36 + x[2] * x[2] / 0.1225 - 1), 1e-14);
    }
  }
  const double v = 4 * pi / 3 * 0.6 * 0.35;
  const double e4 = v - volume(icosphere(4, {1, 0.6, 0.35})), e8 = v - volume(icosphere(8, {1, 0.6, 0.35}));
  CHECK_LE(std::abs(e4 / e8 - 4), 0.2);  // second order, from below
  CHECK(e8 > 0 && e8 < 0.02 * v);
}

TEST(plate_has_the_correct_area_and_boundary) {
  const Mesh m = plate(4, 3, 2, 0.5);
  const auto e = directed_edges(m);
  const int nt = int(m.t.size() / 3);
  int rim = 0;
  double area = 0;
  for (const auto& [a, b] : e) rim += !e.count({b, a});
  for (int t = 0; t < nt; t++) {
    const V3 a = at(m.v, m.t[3 * t]), n = cross(at(m.v, m.t[3 * t + 1]) - a, at(m.v, m.t[3 * t + 2]) - a);
    CHECK(n[2] > 0);
    area += n[2] / 2;
  }
  CHECK(int(e.size()) == 3 * nt && rim == 2 * (4 + 3));
  CHECK_LE(std::abs(area - 1), 1e-14);
}

TEST(box_is_closed_and_oriented) {
  for (int q : {1, 2, 5}) {
    const Mesh m = box(q);
    const int nv = int(m.v.size() / 3), nt = int(m.t.size() / 3);
    const auto e = directed_edges(m);
    CHECK(nt == 12 * q * q && int(e.size()) == 3 * nt && nv - int(e.size()) / 2 + nt == 2);
    for (const auto& [a, b] : e) CHECK(e.count({b, a}));
    double area = 0;
    for (int t = 0; t < nt; t++) {
      const V3 a = at(m.v, m.t[3 * t]), n = cross(at(m.v, m.t[3 * t + 1]) - a, at(m.v, m.t[3 * t + 2]) - a);
      CHECK_LE(std::abs(len(n) - 1.0 / (q * q)), 1e-15);
      area += len(n) / 2;
    }
    CHECK_LE(std::abs(area - 6), 1e-13);
    CHECK_LE(std::abs(volume(m) - 1), 1e-13);  // outward normals
  }
}
