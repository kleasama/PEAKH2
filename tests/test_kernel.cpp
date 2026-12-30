// Matrix entries: synthetic point kernels, meshes, RWG functions with PEAKMOM.
#include <algorithm>
#include <atomic>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <numbers>
#include <numeric>
#include <random>
#include <set>

#include "check.hpp"
#include "kernel.hpp"
#ifdef PEAKH2_WITH_PEAKMOM
#include <dlfcn.h>
#include <omp.h>
#include <peakmom.h>

#include "far_pairs.hpp"
#endif

using namespace ph2;
using std::numbers::pi;

namespace {
using V3 = std::array<double, 3>;
V3 at(const std::vector<double>& x, int i) { return {x[3 * i], x[3 * i + 1], x[3 * i + 2]}; }
V3 operator+(V3 a, V3 b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
V3 operator*(double s, V3 a) { return {s * a[0], s * a[1], s * a[2]}; }
V3 operator-(V3 a, V3 b) { return a + -1.0 * b; }
double dot(V3 a, V3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 cross(V3 a, V3 b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
double len(V3 a) { return std::sqrt(dot(a, a)); }

std::vector<int> range(int n) {
  std::vector<int> v(n);
  for (int i = 0; i < n; i++) v[i] = i;
  return v;
}
Mat full(const Kernel& a) {
  Mat m(a.size(), a.size());
  a.block(range(a.size()), range(a.size()), m);
  return m;
}
double volume(const Mesh& m) {  // divergence theorem: positive if the normals point outwards
  double s = 0;
  for (std::size_t t = 0; t < m.t.size(); t += 3)
    s += dot(at(m.v, m.t[t]), cross(at(m.v, m.t[t + 1]), at(m.v, m.t[t + 2]))) / 6;
  return s;
}
// Directed edges; a surface with one orientation has each of them at most 1 time.
std::set<std::pair<int, int>> directed_edges(const Mesh& m) {
  std::set<std::pair<int, int>> e;
  for (std::size_t t = 0; t < m.t.size(); t += 3)
    for (int a = 0; a < 3; a++) e.insert({m.t[t + a], m.t[t + (a + 1) % 3]});
  return e;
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
  double x2 = 0, xy = 0, z2 = 0, q = 0;
  for (int i = 0; i < 2000; i++) {
    const V3 x = at(s.x, i);
    x2 += s.w * x[0] * x[0], z2 += s.w * x[2] * x[2], xy += s.w * x[0] * x[1];
  }
  for (std::size_t i = 0; i < p.x.size(); i += 3) q += p.w * p.x[i] * p.x[i + 1] * p.x[i + 2];
  CHECK_LE(std::abs(x2 - 4 * pi / 3), 1e-3);
  CHECK_LE(std::abs(z2 - 4 * pi / 3), 1e-3);
  CHECK_LE(std::abs(xy), 1e-3);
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

#ifdef PEAKH2_WITH_PEAKMOM
namespace {
double max_abs(const Mat& a) {  // infinity for NaN
  double t = 0;
  for (std::int64_t i = 0; i < a.size(); i++) {
    const double v = std::abs(a.data()[i]);
    if (!(v <= t)) t = std::isnan(v) ? std::numeric_limits<double>::infinity() : v;
  }
  return t;
}
double max_diff(Mat a, const Mat& b) {
  for (std::int64_t i = 0; i < a.size(); i++) a.data()[i] -= b.data()[i];
  return max_abs(a);
}
// RWG function from the mesh alone: + on the triangle with the lower number.
struct Rwg {
  int a, b;                 // edge vertices
  std::array<int, 2> t, p;  // triangles (+, -) and their opposite vertices
};
std::vector<Rwg> functions(const Mesh& m) {  // in the order in which the second triangle of an edge comes
  std::map<std::pair<int, int>, Rwg> e;
  std::vector<Rwg> out;
  for (int t = 0; t < int(m.t.size() / 3); t++)
    for (int c = 0; c < 3; c++) {
      const int w = m.t[3 * t + c], u = m.t[3 * t + (c + 1) % 3], v = m.t[3 * t + (c + 2) % 3];
      const auto [it, fresh] = e.try_emplace(std::minmax(u, v), Rwg{u, v, {t, -1}, {w, -1}});
      if (fresh) continue;
      it->second.t[1] = t, it->second.p[1] = w;
      out.push_back(it->second);
    }
  return out;
}
// Triangle rule, n^2 points: collapsed Gauss-Legendre, clustered at the edges (weak singularities).
struct Rule {
  std::vector<V3> l;
  std::vector<double> w;  // sum = 1
};
Rule rule(int n) {
  std::vector<double> x(n), w(n);
  for (int i = 0; i < n; i++) {
    double z = std::cos(pi * (i + 0.75) / (n + 0.5)), d = 1;
    for (int it = 0; it < 20; it++) {
      const double p = std::legendre(n, z);
      d = n * (z * p - std::legendre(n - 1, z)) / (z * z - 1);
      z -= p / d;
    }
    const double s = (1 + z) / 2;
    x[i] = s * s * s * (10 - 15 * s + 6 * s * s);
    w[i] = 30 * s * s * (1 - s) * (1 - s) / ((1 - z * z) * d * d);
  }
  Rule r;
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) {
      r.l.push_back({1 - x[i], x[i] * (1 - x[j]), x[i] * x[j]});
      r.w.push_back(2 * x[i] * w[i] * w[j]);
    }
  return r;
}
// Entry of the EFIE and of the MFIE: point moments of the source triangle, outer rule on the test triangle.
std::array<cplx, 2> reference(const Mesh& m, const Rwg& f, const Rwg& g, cplx k, const Rule& r) {
  std::array<cplx, 2> z{};
  const double lf = len(at(m.v, f.a) - at(m.v, f.b)), lg = len(at(m.v, g.a) - at(m.v, g.b));
  for (int hf = 0; hf < 2; hf++)
    for (int hg = 0; hg < 2; hg++) {
      V3 v[3], s[3];
      for (int c = 0; c < 3; c++) v[c] = at(m.v, m.t[3 * f.t[hf] + c]), s[c] = at(m.v, m.t[3 * g.t[hg] + c]);
      const V3 nv = cross(v[1] - v[0], v[2] - v[0]);
      const double af = len(nv) / 2, ag = len(cross(s[1] - s[0], s[2] - s[0])) / 2, sign = hf == hg ? 1 : -1;
      const V3 pf = at(m.v, f.p[hf]), pg = at(m.v, g.p[hg]);
      for (std::size_t q = 0; q < r.w.size(); q++) {
        const V3 x = r.l[q][0] * v[0] + r.l[q][1] * v[1] + r.l[q][2] * v[2];
        cplx pot[3], normal[3], grad[9];
        CHECK(peakmom_eval_point_moments(&s[0][0], k.real(), k.imag(), 1, 1, x.data(), 0, pot, normal, grad) ==
              PEAKMOM_OK);
        const V3 fx = lf / (2 * af) * (x - pf), nf = 1 / (2 * af) * cross(nv, fx);
        const double w = sign * r.w[q] * af;
        for (int j = 0; j < 3; j++) {
          const V3 gj = lg / (2 * ag) * (s[j] - pg);
          z[0] += w * pot[j] * cplx(0, -1) * k * (dot(fx, gj) - lf * lg / (af * ag * k * k));
          if (f.t[hf] == g.t[hg]) continue;  // flat triangle: n x f . (grad g x f) = 0
          const V3 c = cross(gj, nf);  // nf . (grad x gj) = grad . (gj x nf)
          for (int d = 0; d < 3; d++) z[1] += w * grad[3 * j + d] * c[d];
        }
        if (f.t[hf] == g.t[hg]) z[1] += 0.5 * w * dot(fx, lg / (2 * ag) * (x - pg));
      }
    }
  return z;
}
Mat solve(Mat a, Mat b) {
  std::vector<int> p;
  CHECK(lu(a, p));
  lu_solve(a, p, b);
  return b;
}
}  // namespace

TEST(rwg_entries_against_point_moments) {
  const Mesh m = icosphere(2, {1, 0.6, 0.35});
  const std::vector<int> rows = {0, 41, 87};
  const Rule r = rule(10);
  for (const cplx k : {cplx(2), cplx(2, 0.5)}) {
    const RwgKernel efie(m, k, 1), mfie(m, k, 0), cfie(m, k, 0.3);
    const auto f = functions(m);
    CHECK(efie.size() == 120 && f.size() == 120);
    Mat z[3] = {Mat(3, 120), Mat(3, 120), Mat(3, 120)}, ref[3] = {z[0], z[0], z[0]};
    efie.block(rows, range(120), z[0]);
    mfie.block(rows, range(120), z[1]);
    cfie.block(rows, range(120), z[2]);
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 120; j++) {
        const auto e = reference(m, f[rows[i]], f[j], k, r);
        ref[0](i, j) = e[0], ref[1](i, j) = e[1], ref[2](i, j) = 0.3 * e[0] + 0.7 * e[1];
      }
    for (int q = 0; q < 3; q++) CHECK_LE(max_diff(z[q], ref[q]) / max_abs(ref[q]), 1e-5);
  }
}

// A shift c of the mesh multiplies the plane wave by exp(i k d.c) and the far moment by exp(-i k d.c).
TEST(waves_with_loss_follow_a_shift_of_the_mesh) {
  const cplx k(2, 0.5);
  const V3 pol = {0, 1, 0}, dir = {0.6, 0, 0.8}, c = {0.7, -0.4, 0.5};
  const Mesh m = icosphere(2, {1, 0.6, 0.35});
  Mesh moved = m;
  for (std::size_t i = 0; i < m.v.size(); i++) moved.v[i] += c[i % 3];
  const cplx phase = std::exp(cplx(0, dot(dir, c)) * k);
  const RwgKernel a(m, k, 0.3), b(moved, k, 0.3);
  Mat x = a.plane_wave(pol, dir);
  const cplx far = a.far_moment(x, pol, dir);
  CHECK_LE(std::abs(b.far_moment(x, pol, dir) * phase - far) / std::abs(far), 1e-13);
  for (int i = 0; i < x.rows(); i++) x(i, 0) *= phase;
  CHECK_LE(max_diff(b.plane_wave(pol, dir), x) / max_abs(x), 1e-13);
}

TEST(rwg_functions_have_the_order_of_their_second_triangle) {
  for (const Mesh& m : {plate(4, 3, 1, 1), icosphere(3, {1, 0.6, 0.35})}) {
    std::vector<double> mid;
    for (const Rwg& f : functions(m))
      for (double x : 0.5 * (at(m.v, f.a) + at(m.v, f.b))) mid.push_back(x);
    CHECK(RwgKernel(m, 1, 1).points() == mid);
  }
  CHECK(RwgKernel(plate(4, 3, 1, 1), 1, 1).size() == (3 * 24 - 14) / 2);  // interior edges only
}

// k -> 0: int f dS = l / 3 (p- - p+), p: vertices opposite the edge.  The matrix has only products of 2 signs.
TEST(long_wave_gives_the_sign_of_each_rwg_function) {
  const Mesh m = icosphere(3, {1, 0.6, 0.35});
  const V3 pol = {0.48, 0.6, -0.64};
  const auto f = functions(m);
  const Mat b = RwgKernel(m, 1e-6, 1).plane_wave(pol, {0.8, 0, 0.6});
  Mat ref(b.rows(), 1);
  for (int i = 0; i < b.rows(); i++)
    ref(i, 0) = len(at(m.v, f[i].a) - at(m.v, f[i].b)) / (3 * 376.730313668) *
                dot(at(m.v, f[i].p[1]) - at(m.v, f[i].p[0]), pol);
  CHECK_LE(max_diff(b, ref) / max_abs(ref), 1e-5);
}

TEST(rwg_rejects_an_edge_with_3_triangles) {
  const Mesh m{{0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, -1, 0}, {0, 1, 2, 0, 1, 3, 0, 1, 4}};
  CHECK_THROWS(RwgKernel(m, 1, 1), std::invalid_argument);
}

TEST(rwg_reports_a_peakmom_error) {
  Mesh m = plate(1, 1, 1, 1);
  Mat z(1, 1);
  const RwgKernel bad_k(m, 0, 1);  // the EFIE needs k != 0
  CHECK_THROWS(bad_k.block({0}, {0}, z), std::runtime_error);
  const auto base = mem::current();
  {
    const auto memory = bad_k.with_memory();  // it keeps no failed pair: 2 triangles have 3 pairs
    for (int i = 0; i < 4; i++) CHECK_THROWS(memory->block({0}, {0}, z), std::runtime_error);
  }
  CHECK(mem::current() == base);
  for (int c = 0; c < 3; c++) m.v[9 + c] = m.v[3 + c];                      // triangle without area
  CHECK_THROWS(RwgKernel(m, 1, 0).block({0}, {0}, z), std::runtime_error);
  // A bad triangle far from the other DoF: also no block of far pairs.
  const double inf = std::numeric_limits<double>::infinity();
  for (int bad = 0; bad < 3; bad++) {
    Mesh p = plate(1, 1, 1, 1);
    for (int i = 0; i < 12; i++) p.v.push_back(p.v[i] + (i % 3 == 2 ? 20 : 0));
    for (int i = 0; i < 6; i++) p.t.push_back(p.t[i] + 4);
    RwgKernel(p, 0.5, 0.5).block({0}, {1}, z);
    for (int c = 0; c < 3; c++) p.v[21 + c] = bad == 0 ? p.v[15 + c] : 0.5 * (p.v[12 + c] + p.v[15 + c]) + 1e-13;
    if (bad == 2) p.v[21] = inf;
    const RwgKernel a(p, 0.5, 0.5);
    CHECK_THROWS(a.block({0}, {1}, z), std::runtime_error);
    CHECK_THROWS(a.block({1}, {0}, z), std::runtime_error);
  }
}

TEST(efie_is_symmetric) {
  for (const Mesh& m : {icosphere(2, {1, 0.6, 0.35}), plate(5, 5, 1, 1)})
    for (const cplx k : {cplx(2, 0.1), cplx(2)}) {
      const Mat z = full(RwgKernel(m, k, 1));
      Mat t = z.adjoint();
      for (std::int64_t i = 0; i < t.size(); i++) t.data()[i] = std::conj(t.data()[i]);
      CHECK_LE(max_diff(z, t) / max_abs(z), 1e-6);  // PEAKMOM contract
    }
}

TEST(loop_currents_have_no_charge) {
  // Sum of the functions around a vertex, scaled to a divergence-free current: for small k the
  // scalar potential (1 / k) cancels only if all functions have the orientation + to -.
  const Mesh m = icosphere(2, {1, 1, 1});
  const RwgKernel a(m, 1e-3, 1);
  const auto f = functions(m);
  const auto e = directed_edges(m);
  const Mat z = full(a);
  for (int v : {0, 5, 20}) {
    Mat x(a.size(), 1);
    for (int i = 0; i < a.size(); i++) {
      if (f[i].a != v && f[i].b != v) continue;
      const int w = f[i].a + f[i].b - v, *t = &m.t[3 * f[i].t[0]];
      bool left = false;  // + triangle on the left of the edge v -> w
      for (int c = 0; c < 3; c++) left |= t[c] == v && t[(c + 1) % 3] == w;
      x(i, 0) = (left ? 1 : -1) / len(at(m.v, v) - at(m.v, w));
    }
    CHECK_LE(max_abs(mul(z, x)) / (max_abs(z) * max_abs(x)), 1e-5);
  }
}

TEST(block_entries_do_not_depend_on_the_request) {
  const RwgKernel a(icosphere(4, {1, 0.6, 0.35}), 4, 0.5);  // near pairs and the 3 rules for far pairs
  const Mat z = full(a);
  const std::vector<int> r = {17, 3, 99, 3, 50, 477}, c = {64, 0, 17, 118, 301, 222, 415, 9, 350, 77, 263};
  for (int n : {1, 4, 11}) {
    const std::vector<int> cn(c.begin(), c.begin() + n);
    Mat b(6, n);
    b(2, 0) = 7;  // old content must vanish
    a.block(r, cn, b);
    for (int i = 0; i < 6; i++)
      for (int j = 0; j < n; j++) CHECK(b(i, j) == z(r[i], c[j]));
  }
}

namespace {
// Random triangle with the centroid near o, size h, height / longest edge about 1 / thin.
std::array<double, 9> random_triangle(std::mt19937& g, const V3& o, double h, double thin) {
  std::uniform_real_distribution<double> u(-1, 1);
  const auto dir = [&] {
    V3 d;
    do d = {u(g), u(g), u(g)};
    while (len(d) > 1 || len(d) < 0.1);
    return 1 / len(d) * d;
  };
  const V3 e = dir(), f = cross(e, dir()), top = 0.3 * u(g) * h * e + h / (thin * len(f)) * f;
  const V3 v[3] = {o - 0.5 * h * e, o + 0.5 * h * e, o + top};
  std::array<double, 9> t;
  for (int i = 0; i < 9; i++) t[i] = v[i / 3][i % 3];
  return t;
}
struct FarError {
  double l = 0, nk = 0;  // largest error / largest entry of the block
  int pairs = 0;
};
// Rule q (0: the rule of each pair) against order 32 of PEAKMOM, triangles of size 1 at the centroid distance dist.
std::map<int, FarError> far_errors(double k, double dist, double thin, int q) {
  std::mt19937 g(11);
  std::map<int, FarError> out;
  for (int s = 0; s < 12; s++) {
    const auto vt = random_triangle(g, {3, 2, 1}, 1, thin);
    const TestTri t = test_tri(vt.data());
    std::array<std::array<double, 9>, kLanes> vs;
    SourceTris src;
    for (int i = 0; i < kLanes; i++) {
      const V3 d = {std::cos(1.7 * i + s), std::sin(1.7 * i + s), std::cos(2.3 * i)};
      vs[i] = random_triangle(g, V3{3, 2, 1} + dist / len(d) * d, 0.9, thin);
      set_lane(src, i, test_tri(vs[i].data()));
    }
    auto points = far_rule(t, src, k);
    if (q) points.fill(q);
    for (int p : {7, 12, 16}) {
      FarBlock z[2];
      for (int op : {0, 1}) far_pairs(t, src, k, 1 - op, p, z[op]);
      for (int i = 0; i < kLanes; i++) {
        if (points[i] != p) continue;
        cplx r[2][9];
        double i4[9], top[2] = {}, err[2] = {};
        CHECK(peakmom_eval_tested_pair(vt.data(), vs[i].data(), k, 0, PEAKMOM_RWG, PEAKMOM_RWG, 1, 3, 3, nullptr,
                                       nullptr, nullptr, nullptr, nullptr, nullptr, PEAKMOM_OP_L | PEAKMOM_OP_NK, 32,
                                       r[0], nullptr, nullptr, r[1], nullptr, i4) == PEAKMOM_OK);
        for (int op : {0, 1})
          for (int e = 0; e < 9; e++) {
            top[op] = std::max(top[op], std::abs(r[op][e]));
            err[op] = std::max(err[op], std::abs(cplx(z[op].re[e][i], z[op].im[e][i]) - r[op][e]));
          }
        FarError& f = out[p];
        f.l = std::max(f.l, err[0] / top[0]), f.nk = std::max(f.nk, err[1] / top[1]), f.pairs++;
      }
    }
  }
  return out;
}
}  // namespace

TEST(far_pairs_have_the_accuracy_of_peakmom) {
  for (double thin : {1.2, 5.0}) {
    const auto a = far_errors(0.9, 4.6, thin, 0), b = far_errors(1.8, 4.6, thin, 0), c = far_errors(1.8, 3.0, thin, 0);
    CHECK(a.at(7).pairs > 50);
    if (wide_lanes()) CHECK(b.at(12).pairs > 50 && c.at(16).pairs > 50);
    for (const auto& e : {a, b, c})
      for (const auto& [q, f] : e) {
        CHECK_LE(f.l, 1e-6);
        CHECK_LE(f.nk, 1e-5);
      }
  }
  for (double dist : {15.0, 1e3, 1e5}) {  // phase k R up to 9e4
    const FarError f = far_errors(0.9, dist, 1.2, 0).at(7);
    CHECK_LE(f.l, 1e-6);
    CHECK_LE(f.nk, 1e-5);
  }
  // Small k d, large distance: each rule has only its rounding error left.
  for (int q : {7, 12, 16}) {
    const FarError f = far_errors(0.02, 60, 1.2, q).at(q);
    CHECK_LE(f.l, 1e-9);
    CHECK_LE(f.nk, 1e-9);
  }
}

TEST(far_rule_leaves_all_other_pairs_to_peakmom) {
  const double v[9] = {1, 0, 0, 0, 1, 0, 0, 0, 0};  // diameter sqrt(2), radius sqrt(5) / 3 (vertices 0 and 1)
  const TestTri t = test_tri(v);
  const double d = std::sqrt(2.0), rad = std::sqrt(5.0) / 3, nan = std::nan("");
  const auto at_gap = [&](double gap, double k) {
    double w[9];
    for (int i = 0; i < 9; i++) w[i] = v[i] + (i % 3 == 2 ? gap * d + 2 * rad : 0);
    SourceTris s;
    for (int i = 0; i < kLanes; i++) set_lane(s, i, test_tri(i == 5 ? w : v));
    const auto p = far_rule(t, s, k / d);
    for (int i = 0; i < kLanes; i++) CHECK(i == 5 || p[i] == 0);  // the same triangle
    return p[5];
  };
  const int q12 = wide_lanes() ? 12 : 0, q16 = wide_lanes() ? 16 : 0;
  CHECK(at_gap(1.49, 0.5) == 0 && at_gap(1.51, 0.5) == q16 && at_gap(2.99, 1.9) == q16);
  CHECK(at_gap(3.01, 0.99) == 7 && at_gap(3.01, 1.01) == q12 && at_gap(50, 1.99) == q12);
  CHECK(at_gap(50, 2.01) == 0 && at_gap(nan, 0.5) == 0 && at_gap(50, nan) == 0);
  // 2 sizes: the larger diameter and both radii count.
  for (double h : {0.2, 5.0})
    for (bool swap : {false, true})
      for (double gap : {2.99, 3.01}) {
        double w[9];
        const double big = std::max(1.0, h) * d;
        for (int i = 0; i < 9; i++) w[i] = h * v[i] + (i % 3 == 2 ? gap * big + (1 + h) * rad : 0);
        for (int c = 0; c < 2; c++)  // the same centroid in the plane
          for (int i = c; i < 9; i += 3) w[i] += (1 - h) / 3;
        SourceTris s;
        for (int i = 0; i < kLanes; i++) set_lane(s, i, test_tri(swap ? v : w));
        const TestTri u = test_tri(swap ? w : v);
        const int far = far_rule(u, s, 0.99 / big)[0], coarse = far_rule(u, s, 1.01 / big)[0];
        CHECK(far == (gap < 3 ? q16 : 7) && coarse == (gap < 3 ? q16 : q12));
      }
}

TEST(blocks_of_far_pairs_against_peakmom_alone) {
  // The smallest imaginary part of k sends each pair to PEAKMOM and does not change the integrals.
  const Mesh m = icosphere(4, {1, 0.6, 0.35});
  std::vector<int> rows(20);
  for (int i = 0; i < 20; i++) rows[i] = 24 * i;
  const auto part = [&](cplx k, double alpha, int order) {
    Mat z(20, 480);
    RwgKernel(m, k, alpha, order).block(rows, range(480), z);
    return z;
  };
  const auto check = [&](double k, double alpha, int order, double tol) {
    const Mat z = part(k, alpha, order), r = part(cplx(k, 1e-300), alpha, order);
    int other = 0;
    for (std::int64_t i = 0; i < z.size(); i++) other += z.data()[i] != r.data()[i];
    CHECK_LE(max_diff(z, r), tol * max_abs(r));
    return double(other) / double(z.size());
  };
  for (double alpha : {1.0, 0.0, 0.3}) {
    CHECK(check(2, alpha, 0, 1e-8) > 0.25);  // the blocks are in use
    check(4, alpha, 0, 1e-8);
    check(5.5, alpha, 0, 1e-8);
    check(12, alpha, 0, 1e-8);
    check(4, alpha, 5, 1e-14);  // an order of the user: PEAKMOM only
    const Mat z = part(4, alpha, 0);
    CHECK_LE(1e-6 * max_abs(z), max_diff(part(4, alpha, 5), z));  // and in use
  }
  CHECK_LE(max_diff(part(1e-200, 0, 0), part(0, 0, 0)), 1e-15);  // static MFIE
}

namespace {
// Call of PEAKMOM: the vertices of the test and of the source triangle.
using Call = std::array<std::array<double, 9>, 2>;
bool common_vertex(const Call& c) {
  for (int a = 0; a < 9; a += 3)
    for (int b = 0; b < 9; b += 3)
      if (std::equal(&c[0][a], &c[0][a] + 3, &c[1][b])) return true;
  return false;
}
std::vector<Call> calls;  // for triangles with a common vertex
std::mutex calls_mutex;
std::atomic<int> wave_calls{0};     // of the plane-wave moments
std::atomic<int> inside{0};         // threads in PEAKMOM
std::atomic<bool> met{false};       // 2 threads were in PEAKMOM at the same time
std::atomic<double> wait_until{0};  // until this time a call waits for a second thread
struct Inside {
  Inside() {
    inside++;
    do {
      if (inside > 1) met = true;
    } while (!met && MPI_Wtime() < wait_until);
  }
  ~Inside() { inside--; }
};
std::vector<Call> touching_calls(const std::function<void()>& f) {
  calls.clear();
  f();
  return calls;
}
// Ordered pairs of triangles with a common vertex.
int touching_pairs(const Mesh& m) {
  const int nt = int(m.t.size() / 3);
  int n = 0;
  for (int t = 0; t < nt; t++)
    for (int s = 0; s < nt; s++)
      n += std::find_first_of(&m.t[3 * t], &m.t[3 * t] + 3, &m.t[3 * s], &m.t[3 * s] + 3) != &m.t[3 * t] + 3;
  return n;
}
// n triangles about 1 vertex: each pair has a common vertex.
Mesh fan(int n) {
  Mesh m;
  m.v = {0, 0, 0};
  for (int i = 0; i < n; i++) {
    for (double x : {std::cos(2 * pi * i / n), std::sin(2 * pi * i / n), 0.0}) m.v.push_back(x);
    for (int t : {0, 1 + i, 1 + (i + 1) % n}) m.t.push_back(t);
  }
  return m;
}
// All entries of a, from blocks of 3 x 3 random index sets on 4 threads.
Mat in_parts(const Kernel& a) {
  std::vector<int> p(a.size());
  std::iota(p.begin(), p.end(), 0);
  std::shuffle(p.begin(), p.end(), std::mt19937(5));
  std::vector<int> part[3];
  for (int i = 0; i < a.size(); i++) part[i % 3].push_back(p[i]);
  Mat z(a.size(), a.size());
#pragma omp parallel for num_threads(4) schedule(dynamic, 1)
  for (int q = 0; q < 9; q++) {
    const auto &r = part[q / 3], &c = part[q % 3];
    Mat b(int(r.size()), int(c.size()));
    a.block(r, c, b);
    for (int j = 0; j < b.cols(); j++)
      for (int i = 0; i < b.rows(); i++) z(r[i], c[j]) = b(i, j);
  }
  return z;
}
}  // namespace
// These 2 take the place of the functions of the PEAKMOM library in this program, and call them.
extern "C" int peakmom_eval_tested_pair(const double* vt, const double* vs, double kr, double ki, int ft, int fs, int p,
                                        int nt, int ns, const double* a, const double* b, const double* c,
                                        const double* d, const double* e, const double* f, int ops, int order,
                                        peakmom_complex* zl, peakmom_complex* znl, peakmom_complex* zk,
                                        peakmom_complex* znk, double* i4k, double* i4nk) {
  static const auto library = reinterpret_cast<decltype(&peakmom_eval_tested_pair)>(dlsym(RTLD_NEXT, __func__));
  Call call;
  std::copy_n(vt, 9, call[0].begin()), std::copy_n(vs, 9, call[1].begin());
  if (common_vertex(call)) {
    const std::lock_guard<std::mutex> lock(calls_mutex);
    calls.push_back(call);
  }
  const Inside here;
  return library(vt, vs, kr, ki, ft, fs, p, nt, ns, a, b, c, d, e, f, ops, order, zl, znl, zk, znk, i4k, i4nk);
}
extern "C" int peakmom_eval_pw_moments(const double* v, double kr, double ki, int p, int nd, const double* dirs,
                                       int order, peakmom_complex* mom) {
  static const auto library = reinterpret_cast<decltype(&peakmom_eval_pw_moments)>(dlsym(RTLD_NEXT, __func__));
  wave_calls++;
  const Inside here;
  return library(v, kr, ki, p, nd, dirs, order, mom);
}

// The E and the H part use the same calls.  Equal bits for 1 and 3 threads.
TEST(waves_call_peakmom_once_for_each_triangle) {
  const Mesh m = icosphere(6, {1, 0.6, 0.35});
  const RwgKernel a(m, cplx(2, 0.5), 0.3);
  const V3 pol = {0.48, 0.6, -0.64}, dir = {0.8, 0, 0.6};
  Mat b[2];
  cplx far[2];
  const auto check = [&](bool threads, const std::function<void()>& wave) {
    wave_calls = 0, met = false, wait_until = threads ? MPI_Wtime() + 5 : 0;
    wave();
    CHECK(wave_calls == int(m.t.size() / 3) && met == threads);
  };
  const int before = omp_get_max_threads();
  for (int q : {0, 1}) {
    omp_set_num_threads(q ? 3 : 1);
    check(q, [&] { b[q] = a.plane_wave(pol, dir); });
    check(q, [&] { far[q] = a.far_moment(b[0], pol, dir); });
  }
  omp_set_num_threads(before);
  CHECK(max_diff(b[0], b[1]) == 0 && far[0] == far[1]);
}

TEST(memory_computes_each_touching_pair_once) {
  const Mesh m = icosphere(2, {1, 0.6, 0.35});
  const int pairs = touching_pairs(m), nt = int(m.t.size() / 3);
  for (const double alpha : {0.0, 0.5, 1.0}) {
    const RwgKernel a(m, 3, alpha);
    const Mat z = full(a);
    const auto base = mem::current();
    {
      const auto memory = a.with_memory();
      CHECK(memory->size() == a.size() && memory->points() == a.points());
      Mat y[2];
      auto seen = touching_calls([&] { for (Mat& v : y) v = in_parts(*memory); });
      CHECK(max_diff(y[0], z) == 0 && max_diff(y[1], z) == 0);
      // The EFIE operator is symmetric: 1 call for (t, s) and (s, t).
      const int once = alpha == 1 ? (pairs + nt) / 2 : pairs;
      CHECK(int(seen.size()) == once);
      std::sort(seen.begin(), seen.end());
      CHECK(std::unique(seen.begin(), seen.end()) == seen.end());
      // 9 values, the key and 2 pointers.
      CHECK(mem::current() - base == once * 168LL + 2 * z.size() * std::int64_t(sizeof(cplx)));
      CHECK(int(touching_calls([&] { in_parts(a); }).size()) > 2 * once);  // without memory
    }
    CHECK(mem::current() == base);
  }
}

TEST(memory_does_not_block_other_pairs) {
  const RwgKernel a(fan(12), 1, 0.5);
  const auto memory = a.with_memory();
  met = false;
  wait_until = MPI_Wtime() + 5;
  in_parts(*memory);
  CHECK(met);
}

// Triangle numbers above 2^16.
TEST(memory_on_a_large_mesh) {
  const RwgKernel a(plate(200, 200, 1, 1), 1, 0.5);
  std::vector<int> d(40);
  std::iota(d.begin(), d.end(), a.size() - 40);
  Mat y(40, 40), z(40, 40);
  const auto memory = a.with_memory();
  for (int twice = 0; twice < 2; twice++) memory->block(d, d, y);
  a.block(d, d, z);
  CHECK(max_diff(y, z) == 0);
}

// 1600 pairs: the memory keeps 32 per triangle.
TEST(memory_has_a_limit) {
  const int n = 40;
  const RwgKernel a(fan(n), 1, 0);
  const Mat z = full(a);
  const auto base = mem::current();
  const auto memory = a.with_memory();
  for (int twice = 0; twice < 2; twice++) {
    Mat y;
    const int seen = int(touching_calls([&] { y = full(*memory); }).size());
    CHECK(seen == (twice ? n * n - 32 * n : n * n));
    CHECK(max_diff(y, z) == 0);
  }
  CHECK(mem::current() - base == 32 * n * 168);
}

TEST(pec_sphere_against_the_mie_series) {
  const double k = 1.2;
  const V3 pol = {1, 0, 0}, dir = {0, 0, 1}, back = {0, 0, -1};
  cplx fwd = 0, bwd = 0;
  for (int n = 1; n < 12; n++) {
    const auto j = [&](int q) { return std::sph_bessel(q, k); };
    const auto h = [&](int q) { return cplx(std::sph_bessel(q, k), std::sph_neumann(q, k)); };
    const cplx a = (k * j(n - 1) - n * j(n)) / (k * h(n - 1) - double(n) * h(n)), b = j(n) / h(n);
    fwd += (2 * n + 1.0) * (a + b), bwd += (n % 2 ? -1 : 1) * (2 * n + 1.0) * (a - b);
  }
  const double ext = 2 * pi / (k * k) * fwd.real(), radar = pi / (k * k) * std::norm(bwd);
  for (double alpha : {1.0, 0.0, 0.5}) {
    const RwgKernel a(icosphere(3, {1, 1, 1}), k, alpha);
    const Mat x = solve(full(a), a.plane_wave(pol, dir));
    // Far field F: E = F exp(i k r) / r.
    const cplx c = cplx(0, k * 376.730313668 / (4 * pi));
    const cplx f = c * a.far_moment(x, pol, dir), g = c * a.far_moment(x, pol, back);
    CHECK_LE(std::abs(4 * pi / k * f.imag() / ext - 1), 0.06);  // optical theorem
    CHECK_LE(std::abs(4 * pi * std::norm(g) / radar - 1), 0.06);
  }
}
#endif
