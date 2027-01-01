// RWG functions with PEAKMOM: matrix entries, waves, far field, far pairs, memory of touching pairs.
#include <dlfcn.h>
#include <omp.h>
#include <peakmom.h>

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
#include "far_pairs.hpp"
#include "geometry.hpp"
#include "kernel_rwg.hpp"

using namespace geometry;
using std::numbers::pi;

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
struct Rwg {
  int a, b;                 // edge vertices
  std::array<int, 2> t, p;  // triangles (+, -) and their opposite vertices
};
std::vector<Rwg> functions(const Mesh& m) {
  const RwgKernel a(m, 1e-9, 1);
  std::vector<Rwg> f;
  for (int i = 0; i < a.size(); i++) {
    const Edge e = a.edge(i);
    const auto opposite = [&](int t) { return m.t[3 * t] + m.t[3 * t + 1] + m.t[3 * t + 2] - e.a - e.b; };
    f.push_back({e.a, e.b, {e.plus, e.minus}, {opposite(e.plus), opposite(e.minus)}});
  }
  return f;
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
// 1 call for both operators: z^L and z^nK + i4 / 2 of 2 triangles.
std::array<std::array<cplx, 9>, 2> direct(const double* vt, const double* vs, cplx k, int order) {
  std::array<std::array<cplx, 9>, 2> z;
  double i4[9];
  CHECK(peakmom_rwg_pair(vt, vs, k.real(), k.imag(), PEAKMOM_OP_L | PEAKMOM_OP_NK, order, z[0].data(), nullptr, nullptr,
                         z[1].data(), nullptr, i4) == PEAKMOM_OK);
  for (int e = 0; e < 9; e++) z[1][e] += 0.5 * i4[e];
  return z;
}
// The same from conforming parts.  A triangle with a vertex x of the other one inside an edge is cut from x to the
// opposite vertex.  On the part q of p: r - p_f = sum_i c_i (r - q_i), c: barycentric coordinates of p_f in q.
using Corners = std::array<V3, 3>;
std::array<std::array<cplx, 9>, 2> by_parts(const Corners& t, const Corners& s, cplx k, int order) {
  const auto inside = [](V3 a, V3 b, V3 x) {
    return dot(x - a, x - b) < 0 && len(cross(x - a, b - a)) < 1e-12 * dot(b - a, b - a);
  };
  for (const bool cut_t : {true, false}) {
    const Corners &p = cut_t ? t : s, &other = cut_t ? s : t;
    for (int e = 0; e < 3; e++)
      for (const V3& x : other) {
        const V3 a = p[(e + 1) % 3], b = p[(e + 2) % 3];
        if (!inside(a, b, x)) continue;
        std::array<std::array<cplx, 9>, 2> z{};
        for (const Corners& q : {Corners{p[e], a, x}, Corners{p[e], x, b}}) {
          const auto y = cut_t ? by_parts(q, s, k, order) : by_parts(t, q, k, order);
          const V3 n = cross(q[1] - q[0], q[2] - q[0]);
          const double part = len(n) / len(cross(p[1] - p[0], p[2] - p[0]));
          for (int f = 0; f < 3; f++)
            for (int i = 0; i < 3; i++) {
              const V3 u = q[(i + 1) % 3], v = q[(i + 2) % 3];
              const double c = dot(n, cross(u - p[f], v - p[f])) / dot(n, n);
              const double w = c * part * len(p[(f + 1) % 3] - p[(f + 2) % 3]) / len(u - v);
              for (int op : {0, 1})
                for (int g = 0; g < 3; g++)
                  z[op][cut_t ? f + 3 * g : g + 3 * f] += w * y[op][cut_t ? i + 3 * g : g + 3 * i];
            }
        }
        return z;
      }
  }
  return direct(t[0].data(), s[0].data(), k, order);
}
// Matrices of the EFIE and of the MFIE from the functions of the mesh and direct calls for each pair of triangles.
std::array<Mat, 2> direct(const Mesh& m, cplx k, int order) {
  const auto f = functions(m);
  const int n = int(f.size()), nt = int(m.t.size() / 3);
  struct Use {
    int dof, a;
    double sign;
  };
  std::vector<std::vector<Use>> uses(nt);
  std::vector<Corners> v(nt);
  for (int t = 0; t < nt; t++)
    for (int a = 0; a < 3; a++) v[t][a] = at(m.v, m.t[3 * t + a]);
  for (int i = 0; i < n; i++)
    for (int h : {0, 1}) {
      const int *t = &m.t[3 * f[i].t[h]], a = int(std::find(t, t + 3, f[i].p[h]) - t);
      uses[f[i].t[h]].push_back({i, a, h ? -1.0 : 1.0});
    }
  std::array<Mat, 2> z = {Mat(n, n), Mat(n, n)};
  for (int t = 0; t < nt; t++)
    for (int s = 0; s < nt; s++) {
      const auto p = by_parts(v[t], v[s], k, order);
      for (const Use& a : uses[t])
        for (const Use& b : uses[s])
          for (int op : {0, 1}) z[op](a.dof, b.dof) += a.sign * b.sign * p[op][a.a + 3 * b.a];
    }
  return z;
}
// 1 mesh of a and b.  A point of both has 1 number.
Mesh joined(Mesh a, const Mesh& b) {
  std::vector<int> number;
  for (int i = 0; i < int(b.v.size() / 3); i++) {
    const int n = int(a.v.size() / 3);
    int j = 0;
    while (j < n && at(a.v, j) != at(b.v, i)) j++;
    if (j == n)
      for (double x : at(b.v, i)) a.v.push_back(x);
    number.push_back(j);
  }
  for (int v : b.t) a.t.push_back(number[v]);
  return a;
}
Mesh mapped(Mesh m, const std::function<V3(V3)>& f) {
  for (int i = 0; i < int(m.v.size() / 3); i++) {
    const V3 y = f(at(m.v, i));
    std::copy(y.begin(), y.end(), &m.v[3 * i]);
  }
  return m;
}
Mesh turned(const Mesh& m) {  // by 0.7 rad and moved: no face parallel to the axes, coordinates with rounding
  const V3 u = {0.48, 0.6, -0.64};
  return mapped(m, [&](V3 x) {
    return std::cos(0.7) * x + std::sin(0.7) * cross(u, x) + (1 - std::cos(0.7)) * dot(u, x) * u + V3{5, 5, 5};
  });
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
    efie.block(rows, ref::range(0, 120), z[0]);
    mfie.block(rows, ref::range(0, 120), z[1]);
    cfie.block(rows, ref::range(0, 120), z[2]);
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 120; j++) {
        const auto e = reference(m, f[rows[i]], f[j], k, r);
        ref[0](i, j) = e[0], ref[1](i, j) = e[1], ref[2](i, j) = 0.3 * e[0] + 0.7 * e[1];
      }
    for (int q = 0; q < 3; q++) CHECK_LE(max_diff(z[q], ref[q]) / max_abs(ref[q]), 1e-5);
  }
}

// A shift c of the mesh multiplies the plane wave by exp(i k d.c) and the far field by exp(-i k d.c).
TEST(waves_with_loss_follow_a_shift_of_the_mesh) {
  const cplx k(2, 0.5);
  const V3 pol = {0, 1, 0}, dir = {0.6, 0, 0.8}, c = {0.7, -0.4, 0.5};
  const Mesh m = icosphere(2, {1, 0.6, 0.35});
  const cplx phase = std::exp(cplx(0, dot(dir, c)) * k);
  const RwgKernel a(m, k, 0.3), b(mapped(m, [&](V3 x) { return x + c; }), k, 0.3);
  Mat x = a.plane_wave(pol, dir);
  const cplx far = a.far_field(x, pol, dir);
  CHECK_LE(std::abs(b.far_field(x, pol, dir) * phase - far) / std::abs(far), 1e-13);
  for (int i = 0; i < x.rows(); i++) x(i, 0) *= phase;
  CHECK_LE(max_diff(b.plane_wave(pol, dir), x) / max_abs(x), 1e-13);
}

// Loss: all results are analytic in k, d/d(Re k) = d/d(i Im k).  So the tests with real k also prove those with loss.
TEST(results_are_analytic_in_k) {
  const V3 pol = {0.48, 0.6, -0.64}, dir = {0.8, 0, 0.6};
  const Mesh m = icosphere(2, {1, 0.6, 0.35});
  const cplx k(2, 0.5);
  for (double alpha : {1.0, 0.0}) {
    const std::vector<std::function<Mat(const RwgKernel&)>> results = {
        [](const RwgKernel& a) {
          Mat z(3, a.size());
          a.block({0, 41, 87}, ref::range(0, a.size()), z);
          return z;
        },
        [&](const RwgKernel& a) { return a.plane_wave(pol, dir); },
        [&](const RwgKernel& a) {
          Mat x(a.size(), 1), f(1, 1);
          for (int n = 0; n < a.size(); n++) x(n, 0) = 1 + n % 3;
          f(0, 0) = a.far_field(x, pol, dir);
          return f;
        }};
    for (const auto& f : results) {
      const auto slope = [&](cplx step) {  // central difference
        Mat p = f(RwgKernel(m, k + step, alpha)), q = f(RwgKernel(m, k - step, alpha));
        for (std::int64_t e = 0; e < p.size(); e++) p.data()[e] = (p.data()[e] - q.data()[e]) / (2.0 * step);
        return p;
      };
      const Mat re = slope(1e-3);
      CHECK_LE(max_diff(slope(cplx(0, 1e-3)), re), 1e-5 * max_abs(re));
    }
  }
}

// A DoF gets its number when the search finds the second triangle of its edge.
TEST(edges_against_a_search_in_the_mesh) {
  Mesh mixed = box(2);  // orientation
  for (int t : {0, 5, 30}) std::swap(mixed.t[3 * t], mixed.t[3 * t + 1]);
  for (const Mesh& m : {plate(4, 3, 1, 1), icosphere(3, {1, 0.6, 0.35}), mixed}) {
    const RwgKernel a(m, 1, 1);
    const auto x = a.points();
    std::map<std::pair<int, int>, std::array<int, 3>> first;  // edge -> vertices and triangle
    int dof = 0;
    for (int t = 0; t < int(m.t.size() / 3); t++)
      for (int c = 0; c < 3; c++) {
        const int u = m.t[3 * t + (c + 1) % 3], v = m.t[3 * t + (c + 2) % 3];
        const auto [it, fresh] = first.try_emplace(std::minmax(u, v), std::array<int, 3>{u, v, t});
        if (fresh) continue;
        const auto [p, q, plus] = it->second;
        const Edge e = a.edge(dof);
        CHECK(e.a == p && e.b == q && e.plus == plus && e.minus == t);
        CHECK(at(x, dof++) == 0.5 * (at(m.v, p) + at(m.v, q)));
      }
    CHECK(dof == a.size());
  }
  CHECK(RwgKernel(plate(4, 3, 1, 1), 1, 1).size() == (3 * 24 - 14) / 2);  // interior edges only
}

// k -> 0: int_T f dS = +- l / 2 (centroid - p), p: vertex opposite the edge.  Rows of the EFIE and of the MFIE.  The
// matrix has only products of 2 signs.
TEST(long_wave_gives_the_sign_of_each_rwg_function) {
  const Mesh m = icosphere(3, {1, 0.6, 0.35});
  const V3 pol = {0.48, 0.6, -0.64}, dir = {0.8, 0, 0.6};
  const auto f = functions(m);
  for (double alpha : {1.0, 0.0}) {
    const Mat b = RwgKernel(m, 1e-6, alpha).plane_wave(pol, dir);
    Mat ref(b.rows(), 1);
    for (int i = 0; i < b.rows(); i++)
      for (int side : {0, 1}) {
        V3 v[3];
        for (int c = 0; c < 3; c++) v[c] = at(m.v, m.t[3 * f[i].t[side] + c]);
        const V3 n = cross(v[1] - v[0], v[2] - v[0]), c = 1. / 3 * (v[0] + v[1] + v[2]);
        const V3 g = len(at(m.v, f[i].a) - at(m.v, f[i].b)) / 2 * (c - at(m.v, f[i].p[side]));
        const double row = alpha == 1 ? dot(g, pol) : -dot(1 / len(n) * cross(n, g), cross(dir, pol));
        ref(i, 0) += (side ? -1 : 1) * row / 376.730313668;
      }
    CHECK_LE(max_diff(b, ref) / max_abs(ref), 1e-5);
  }
}

// F.pol = i k zeta^2 / (4 pi) sum_n x_n b_n, b: rows of the EFIE for the wave that comes from the direction of F.
TEST(far_field_against_the_rows_of_a_plane_wave) {
  const cplx k(2, 0.5);
  const V3 pol = {0.48, 0.6, -0.64}, dir = {0.8, 0, 0.6};
  const Mesh m = icosphere(3, {1, 0.6, 0.35});
  const Mat b = RwgKernel(m, k, 1).plane_wave(pol, -1.0 * dir);
  Mat x(b.rows(), 1);
  cplx ref = 0;
  for (int i = 0; i < x.rows(); i++) {
    x(i, 0) = cplx(1 + i % 3, i % 5);
    ref += cplx(0, kZeta0 * kZeta0 / (4 * pi)) * k * x(i, 0) * b(i, 0);
  }
  for (double alpha : {1.0, 0.0, 0.5})
    CHECK_LE(std::abs(RwgKernel(m, k, alpha).far_field(x, pol, dir) - ref), 1e-12 * std::abs(ref));
}

namespace {
Mesh changed(Mesh m, const std::function<void(Mesh&)>& change) {
  change(m);
  return m;
}
void flip(Mesh& m, int t) { std::swap(m.t[3 * t], m.t[3 * t + 1]); }
template <class Error = std::invalid_argument>
void stops(const std::string& text, const std::function<void()>& f) {
  std::string what = "no error";
  try {
    f();
  } catch (const Error& e) {
    what = e.what();
  }
  if (what.find(text) == std::string::npos) check::fail(__FILE__, __LINE__, "\"" + text + "\" not in \"" + what + "\"");
}
}  // namespace

// Each fault has its own message, with the number of a triangle or of vertices.
TEST(rwg_rejects_wrong_input) {
  const double inf = std::numeric_limits<double>::infinity(), nan = std::nan("");
  const auto bad = [](const std::string& text, const Mesh& m, std::vector<double> alphas = {0, 0.5, 1}, cplx k = 1) {
    for (double alpha : alphas) stops(text, [&] { RwgKernel(m, k, alpha); });
  };
  const Mesh good = icosphere(2, {1, 0.6, 0.35}), open = plate(3, 3, 1, 1);
  const int nv = 42;
  CHECK(int(good.v.size()) == 3 * nv);
  bad("not in [0, 1]", good, {-0.1, 1.1, nan});
  for (cplx k : {cplx(inf), cplx(nan), cplx(1, inf), cplx(1, nan)}) bad("k is not finite", good, {0, 0.5, 1}, k);
  for (cplx k : {cplx(1, -1e-9), cplx(-1, -1)}) bad("loss needs Im k > 0", good, {0, 0.5, 1}, k);
  bad("k is 0", good, {1e-300, 0.5, 1}, 0);
  for (int order : {-2, 33})
    for (double alpha : {0.0, 0.5, 1.0})
      stops("order " + std::to_string(order) + " is not in -1 to 32", [&] { RwgKernel(good, 1, alpha, order); });
  bad("needs 3 coordinates", changed(good, [](Mesh& m) { m.v.pop_back(); }));
  bad("a triangle 3 vertices", changed(good, [](Mesh& m) { m.t.pop_back(); }));
  bad("triangle 7 has the vertex -1", changed(good, [](Mesh& m) { m.t[22] = -1; }));
  bad("triangle 7 has the vertex 42", changed(good, [&](Mesh& m) { m.t[22] = nv; }));

  // Vertex b of triangle 7 comes to its vertex a.
  const auto moved = [&](const std::function<double(double, double)>& f) {
    return changed(good, [&](Mesh& m) {
      for (int c = 0; c < 3; c++) m.v[3 * m.t[22] + c] = f(m.v[3 * m.t[21] + c], c);
    });
  };
  bad("triangle 7 has no area", changed(good, [](Mesh& m) { m.t[22] = m.t[21]; }));
  bad("has no area", moved([](double a, double) { return a; }));
  bad("has no area", moved([](double a, double c) { return a + 1e-13 * c; }));
  for (double x : {inf, nan}) bad("not finite", moved([&](double a, double c) { return c == 1 ? x : a; }));

  // Seam: half of the triangles have their own vertices.  STL: all.  Points without a triangle can be equal.
  bad(" are 1 point", changed(good, [&](Mesh& m) {
        for (int i = 0; i < 3 * nv; i++) m.v.push_back(m.v[i]);
        for (int i = 120; i < 240; i++) m.t[i] += nv;
      }));
  bad("vertices 0 and 3 are 1 point", changed(open, [&](Mesh& m) {
        m.v.clear();
        for (int i = 0; i < int(m.t.size()); i++)
          for (double x : at(open.v, std::exchange(m.t[i], i))) m.v.push_back(x);
      }));
  CHECK(RwgKernel(changed(good, [](Mesh& m) { m.v.insert(m.v.end(), 6, 0.0); }), 1, 0.5).size() == 120);

  // Longest edge of the cube: sqrt(2) m.
  for (cplx k : {cplx(4.4), cplx(-4.4), cplx(0, 4.4)}) CHECK(RwgKernel(box(1), k, 0.5).size() == 18);
  for (cplx k : {cplx(4.5), cplx(-4.5), cplx(3.3, 3.3)})
    bad("triangle 0 has an edge of 1.0", box(1), {0, 0.5, 1}, k);
  bad("triangle 80 has an edge of 1.59", joined(good, {{0, 0, 5, 10, 0, 5, 0, 1, 5}, {0, 1, 2}}));
  bad("is the mesh in metres?", changed(good, [](Mesh& m) { for (double& x : m.v) x *= 1000; }));

  bad("edge of the vertices 22 and 23 has more than 2 triangles, one is 29", changed(good, [&](Mesh& m) {
        m.v.insert(m.v.end(), {0, 0, 3});
        m.t.insert(m.t.end(), {22, 23, nv});
      }));
  bad("no edge has 2 triangles", {});
  bad("no edge has 2 triangles", {{0, 0, 0, 1, 0, 0, 0, 1, 0}, {0, 1, 2}}, {1});
  bad("triangle 0 has no neighbour at the edge of the vertices 0 and 1: open surface (needs alpha 1), or a gap", open,
      {0, 0.5});
  bad("triangle 2 has no neighbour at the edge of the vertices 2 and 4",
      changed(good, [](Mesh& m) { m.t.erase(m.t.begin() + 21, m.t.begin() + 24); }), {0, 0.5});
  bad("triangles 2 and 7 have a common edge, but opposite normals",
      changed(good, [](Mesh& m) { flip(m, 7); }), {0, 0.5});
}

// No current crosses a seam of double vertices, and for alpha 1 an open edge is legal.  So the vertices must show it.
TEST(rwg_rejects_2_vertices_for_1_point) {
  const Mesh good = icosphere(2, {1, 0.6, 0.35});
  const int nv = 42, corner = good.t[22];
  const std::vector<double> alphas = {0, 0.5, 1};
  // The corners first to end - 1 of the triangles get their own vertices.
  const auto seam = [](Mesh m, int first, int end, const std::function<V3(V3)>& place) {
    const Mesh copy = mapped(m, place);
    m.v.insert(m.v.end(), copy.v.begin(), copy.v.end());
    for (int i = first; i < end; i++) m.t[i] += nv;
    return m;
  };
  for (int p : {-80, 0, 80})  // half of the body with other rounding, also far from the origin
    for (const V3& c : {V3{0, 0, 0}, V3{1e4, -1e4, 1e4}}) {
      const Mesh m = mapped(good, [&](V3 x) { return std::ldexp(1, p) * (x + c); });
      const Mesh two = seam(m, 120, 240, [](V3 x) { return (1 + 0x1p-52) * x; });
      for (double alpha : alphas) stops(" are 1 point", [&] { RwgKernel(two, std::ldexp(1, -p), alpha); });
    }
  // Limit: 1e-6 of the shortest edge.
  double edge = 1;
  for (const auto& [a, b] : directed_edges(good)) edge = std::min(edge, len(at(good.v, a) - at(good.v, b)));
  const std::string text = "vertices " + std::to_string(corner) + " and " + std::to_string(corner + nv) + " are 1 ";
  for (const V3& d : {V3{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}, {0.48, 0.6, -0.64}}) {
    const auto moved = [&](double by) { return seam(good, 22, 23, [&](V3 x) { return x + by * edge * d; }); };
    for (double alpha : alphas) stops(text, [&] { RwgKernel(moved(0.99e-6), 1, alpha); });
    CHECK(RwgKernel(moved(1.01e-6), 1, 1).size() == 118);
    stops("a gap in a closed body", [&] { RwgKernel(moved(1.01e-6), 1, 0.5); });
    // Far vertices just before the 2 near ones in the order of x, y or z.
    const V3 e = {d[1], d[2], d[0]}, f = {d[2], d[0], d[1]}, before = at(good.v, corner) - 0.5e-6 * edge * d;
    Mesh m = moved(0.99e-6);
    for (const V3& x : {before + 3 * e, before + 3 * f, before + 3 * (e + f)})
      m.v.insert(m.v.end(), x.begin(), x.end());
    m.t.insert(m.t.end(), {2 * nv, 2 * nv + 1, 2 * nv + 2});
    stops(text, [&] { RwgKernel(m, 1, 1); });
  }
  for (const V3& d : {V3{1.001, 0, 0}, {0, 1.001, 0}, {0, 0, 1.001}})  // 2 cubes with a gap
    CHECK(RwgKernel(joined(box(1), mapped(box(1), [&](V3 x) { return x + d; })), 1, 0.5).size() == 36);
  // Shortest edge 1e-3 at each place of a triangle: 2 plates with a gap of 1e-8 are legal.
  const Mesh plates = joined(plate(1, 1, 1, 1), mapped(plate(1, 1, 1, 1), [](V3 x) { return x + V3{0, 0, 1e-8}; }));
  for (const std::vector<int>& t : {std::vector{0, 1, 2}, {1, 2, 0}, {2, 0, 1}})
    CHECK(RwgKernel(joined({{0, 0, 5, 1e-3, 0, 5, 0, 1, 5}, t}, plates), 1, 1).size() == 2);
}

// A strip along an axis: rows of 20001 vertices with 2 equal coordinates.  A search of near vertices that compares all
// pairs with 1 or 2 equal coordinates needs 100 times longer.
TEST(input_check_of_a_plane_mesh_is_fast) {
  const Mesh m = plate(20000, 8, 1, 4e-4);
  const auto seconds = [&](const std::function<V3(V3)>& place) {
    Mesh c = mapped(m, place);
    const double t = MPI_Wtime();
    CHECK(RwgKernel(std::move(c), 1, 1).size() == 459992);
    return MPI_Wtime() - t;
  };
  const double turned = seconds([](V3 x) {
    return V3{0.36 * x[0] + 0.48 * x[1], 0.6 * x[1] - 0.8 * x[0], 0.48 * x[0] + 0.64 * x[1]};
  });
  for (int c : {0, 1, 2})
    CHECK_LE(seconds([&](V3 x) { return V3{x[c], x[(c + 1) % 3], x[(c + 2) % 3]}; }), 20 * turned);
}

// Some cones from a point of a bent body to its triangles have a negative volume, the full body has not.
TEST(bent_body_with_triangles_in_any_order) {
  const Mesh m = mapped(icosphere(3, {1, 0.3, 0.3}), [](V3 x) { return V3{x[0], x[1], x[2] + 2 * x[0] * x[0]}; });
  const int n = int(m.t.size()) / 3;
  Mesh mixed = m;
  for (int t = 0; t < n; t++)
    for (int c = 0; c < 3; c++) mixed.t[3 * t + c] = m.t[3 * (7 * t % n) + c];
  CHECK(RwgKernel(mixed, 1, 0.5).plane_wave({1, 0, 0}, {0, 0, 1}).rows() == n * 3 / 2);
}

// EFIE: the normals have no effect.  MFIE, CFIE: normals into the region of the field, so inward for a cavity.
TEST(rwg_accepts_each_legal_orientation) {
  const V3 pol = {0.48, 0.6, -0.64}, dir = {0.8, 0, 0.6};
  const Mesh good = icosphere(2, {1, 0.6, 0.35}), small = icosphere(1, {0.1, 0.1, 0.1});
  const auto form = [&](const Mesh& m) {  // b^T Z b: no effect of the order and the signs of the DoFs
    const RwgKernel a(m, 2, 1);
    const Mat b = a.plane_wave(pol, dir), y = mul(full(a), b);
    cplx s = 0;
    for (int i = 0; i < a.size(); i++) s += b(i, 0) * y(i, 0);
    return s;
  };
  const cplx mixed = form(changed(good, [](Mesh& m) { for (int t : {0, 7, 8, 41}) flip(m, t); }));
  CHECK_LE(std::abs(mixed - form(good)), 1e-6 * std::abs(mixed));

  Mesh two = joined(good, mapped(small, [](V3 x) { return x + V3{1e6, 2e6, 3e6}; }));  // 80 and 20 triangles
  CHECK(RwgKernel(two, 1, 0.5).plane_wave(pol, dir).rows() == 150);
  for (int t = 80; t < 100; t++) flip(two, t);
  for (double alpha : {0.0, 0.5}) {
    const RwgKernel inward(two, 1, alpha);
    Mat z(1, 1);
    inward.block({149}, {149}, z);
    stops("the body of triangle 80 has inward normals", [&] { inward.plane_wave(pol, dir); });
  }
  CHECK(RwgKernel(two, 1, 1).plane_wave(pol, dir).rows() == 150);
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

// A(rows, cols) and A(back_rows, back_cols) in 1 call: the values of 2 calls, and bits that do not depend on the other
// block, on the memory or on the DoFs beside an entry.
TEST(both_directions_in_one_call) {
  const Mesh ball = icosphere(4, {1, 0.6, 0.35});  // touching and near pairs, the 3 rules for far pairs
  const Mesh cubes = joined(box(1), mapped(box(3), [](V3 x) { return x + V3{1, 1, 0}; }));  // cells of 2 sizes
  const auto some = [](int first, int step, int count) {
    std::vector<int> v(count);
    for (int i = 0; i < count; i++) v[i] = first + step * i;
    return v;
  };
  Mat none;
  for (const Mesh* m : {&ball, &cubes})
    for (const cplx k : {cplx(4), cplx(4, 0.5)})
      for (double alpha : {0.0, 0.3, 1.0}) {
        const RwgKernel a(*m, k, alpha);
        const int step = a.size() / 60;
        // The lists of the 2 blocks share a part of their DoFs.
        const auto rows = some(0, step, 40), cols = some(5, step, 45), back_rows = some(5, step, 50),
                   back_cols = some(step, step, 42);
        const auto pair = [&](const Kernel& q) {
          std::array<Mat, 2> z = {Mat(40, 45), Mat(50, 42)};
          for (Mat& x : z) x(1, 2) = 7;  // old content must vanish
          q.both({rows, cols, z[0]}, {back_rows, back_cols, z[1]});
          return z;
        };
        const auto z = pair(a), kept = pair(*a.with_memory());
        CHECK(max_diff(kept[0], z[0]) == 0 && max_diff(kept[1], z[1]) == 0);
        Mat there(40, 45), back(50, 42), alone(50, 42), part(7, 9);
        a.block(rows, cols, there);
        a.block(back_rows, back_cols, back);
        CHECK(max_diff(there, z[0]) == 0);
        CHECK_LE(max_diff(back, z[1]), 1e-12 * max_abs(back));
        a.both({{}, {}, none}, {back_rows, back_cols, alone});
        CHECK(max_diff(alone, z[1]) == 0);
        const std::vector<int> r(back_rows.begin() + 11, back_rows.begin() + 18),
            c(back_cols.begin() + 20, back_cols.begin() + 29);
        a.both({{}, {}, none}, {r, c, part});
        CHECK(max_diff(part, z[1].block(11, 20, 7, 9)) == 0);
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
    const Triangle t = triangle(vt.data());
    std::array<std::array<double, 9>, kLanes> vs;
    Triangles src;
    for (int i = 0; i < kLanes; i++) {
      const V3 d = {std::cos(1.7 * i + s), std::sin(1.7 * i + s), std::cos(2.3 * i)};
      vs[i] = random_triangle(g, V3{3, 2, 1} + dist / len(d) * d, 0.9, thin);
      set_lane(src, i, triangle(vs[i].data()));
    }
    auto points = far_rule(t, src, k);
    if (q) points.fill(q);
    for (int p : {7, 12, 16}) {
      FarBlock z[2];
      for (int op : {0, 1}) far_block(t, src, k, 1 - op, p, z[op]);
      for (int i = 0; i < kLanes; i++) {
        if (points[i] != p) continue;
        const auto r = direct(vt.data(), vs[i].data(), k, 32);  // i4 = 0
        double top[2] = {}, err[2] = {};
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
    CHECK_LE(f.l, 1e-12);
    CHECK_LE(f.nk, 2e-11);
  }
}

TEST(far_rule_leaves_all_other_pairs_to_peakmom) {
#ifdef __AVX__
  CHECK(wide_lanes());
#endif
  const double v[9] = {1, 0, 0, 0, 1, 0, 0, 0, 0};  // diameter sqrt(2), radius sqrt(5) / 3 (vertices 0 and 1)
  const Triangle t = triangle(v);
  const double d = std::sqrt(2.0), rad = std::sqrt(5.0) / 3, nan = std::nan("");
  const auto at_gap = [&](double gap, double k) {
    double w[9];
    for (int i = 0; i < 9; i++) w[i] = v[i] + (i % 3 == 2 ? gap * d + 2 * rad : 0);
    Triangles s;
    for (int i = 0; i < kLanes; i++) set_lane(s, i, triangle(i == 5 ? w : v));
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
        Triangles s;
        for (int i = 0; i < kLanes; i++) set_lane(s, i, triangle(swap ? v : w));
        const Triangle u = triangle(swap ? w : v);
        const int far = far_rule(u, s, 0.99 / big)[0], coarse = far_rule(u, s, 1.01 / big)[0];
        CHECK(far == (gap < 3 ? q16 : 7) && coarse == (gap < 3 ? q16 : q12));
      }
}

// Rule 12 in place of 16 gives an error below the limits of the comparisons with PEAKMOM.
TEST(far_pairs_have_the_bits_of_their_rule) {
  const Mesh m = icosphere(4, {1, 0.6, 0.35});
  std::vector<Triangle> tri;
  for (std::size_t t = 0; t < m.t.size(); t += 3) {
    double v[9];
    for (int i = 0; i < 9; i++) v[i] = m.v[3 * m.t[t + i / 3] + i % 3];
    tri.push_back(triangle(v));
  }
  const int nt = int(tri.size());
  std::map<int, int> pairs;
  int wrong = 0;
  for (double k : {2.0, 4.0})
    for (int t = 0; t < nt; t += 24)
      for (int first = 0; first < nt; first += kLanes) {
        Triangles src;
        for (int i = 0; i < kLanes; i++) set_lane(src, i, tri[first + i]);
        const auto points = far_rule(tri[t], src, k);
        const int n = 1 + first / kLanes % kLanes;
        Both z[kLanes];
        const auto done = far_pairs(tri[t], src, n, k, 0.3, true, z);
        for (int i = 0; i < kLanes; i++) {
          wrong += done[i] != (i < n && points[i] != 0);
          if (!done[i]) continue;
          FarBlock f, g, h;
          far_block(tri[t], src, k, 0.3, points[i], f);
          far_block(tri[t], src, k, 0.3, points[i], h, &g);
          for (int e = 0; e < 9; e++) {
            wrong += z[i].there[e] != cplx(f.re[e][i], f.im[e][i]) || z[i].there[e] != cplx(h.re[e][i], h.im[e][i]);
            wrong += z[i].back[e] != cplx(g.re[e][i], g.im[e][i]);
          }
          pairs[points[i]]++;
        }
      }
  CHECK(wrong == 0);
  CHECK(pairs[7] > 50);  // 907, 507 and 1954 pairs
  if (wide_lanes()) CHECK(pairs[12] > 50 && pairs[16] > 50);
}

// 1 / R starts from a float: PEAKMOM must do the far pairs whose R^2 is not in the range of float.
TEST(entries_follow_the_size_of_the_mesh) {
  std::vector<int> rows(20);
  for (int i = 0; i < 20; i++) rows[i] = 24 * i;
  const auto part = [&](int p) {  // lengths times 2^p, wave number times 2^-p: entries times 4^p
    Mesh m = icosphere(4, {1, 0.6, 0.35});
    for (double& x : m.v) x = std::ldexp(x, p);
    Mat z(20, 480);
    RwgKernel(m, std::ldexp(3.0, -p), 0.5).block(rows, ref::range(0, 480), z);
    for (std::int64_t i = 0; i < z.size(); i++) z.data()[i] *= std::ldexp(1.0, -2 * p);
    return z;
  };
  const Mat unit = part(0);
  for (int p : {-80, -72, -60, 60, 65, 80})
    CHECK_LE(max_diff(part(p), unit), 1e-8 * max_abs(unit));
}

TEST(blocks_of_far_pairs_against_peakmom_alone) {
  // The smallest imaginary part of k sends each pair to PEAKMOM and does not change the integrals.
  const Mesh m = icosphere(4, {1, 0.6, 0.35});
  std::vector<int> rows(20);
  for (int i = 0; i < 20; i++) rows[i] = 24 * i;
  const auto part = [&](cplx k, double alpha, int order) {
    Mat z(20, 480);
    RwgKernel(m, k, alpha, order).block(rows, ref::range(0, 480), z);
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
    for (int order : {-1, 32}) CHECK_LE(max_diff(part(4, alpha, order), z), 1e-3 * max_abs(z));  // least, largest
  }
  CHECK_LE(max_diff(part(1e-200, 0, 0), part(0, 0, 0)), 1e-15);  // static MFIE
}

namespace {
struct Call {  // of PEAKMOM
  std::array<std::array<double, 9>, 2> v;  // vertices of the test and of the source triangle
  int ops;
  auto operator<=>(const Call&) const = default;
};
bool common_vertex(const Call& c) {
  for (int a = 0; a < 9; a += 3)
    for (int b = 0; b < 9; b += 3)
      if (std::equal(&c.v[0][a], &c.v[0][a] + 3, &c.v[1][b])) return true;
  return false;
}
std::vector<Call> calls;  // for triangles with a common vertex
std::mutex calls_mutex;
std::atomic<int> operators{0};      // PEAKMOM_OP_ bits of the pairs
std::atomic<int> wave_calls{0};     // of the plane-wave moments
std::atomic<int> pair_status{0}, wave_status{0};  // not 0: these calls end with this error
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
// Closed double cone of 2 n triangles: n have the vertex at the top, n that at the bottom.  No pair is in 1 plane.
Mesh double_cone(int n) {
  Mesh m;
  m.v = {0, 0, 1, 0, 0, -1};
  for (int i = 0; i < n; i++) {
    const int p = 2 + i, q = 2 + (i + 1) % n;
    m.v.insert(m.v.end(), {std::cos(2 * pi * i / n), std::sin(2 * pi * i / n), 0});
    m.t.insert(m.t.end(), {0, p, q, 1, q, p});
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
// These 2 take the place of the functions of the PEAKMOM library in this program, and call them.  peakmom_rwg_pair
// calls the first one.
extern "C" int peakmom_eval_tested_pair(const double* vt, const double* vs, double kr, double ki, int ft, int fs, int p,
                                        int nt, int ns, const double* a, const double* b, const double* c,
                                        const double* d, const double* e, const double* f, int ops, int order,
                                        peakmom_complex* zl, peakmom_complex* znl, peakmom_complex* zk,
                                        peakmom_complex* znk, double* i4k, double* i4nk) {
  static const auto library = reinterpret_cast<decltype(&peakmom_eval_tested_pair)>(dlsym(RTLD_NEXT, __func__));
  Call call;
  std::copy_n(vt, 9, call.v[0].begin()), std::copy_n(vs, 9, call.v[1].begin()), call.ops = ops;
  if (common_vertex(call)) {
    const std::lock_guard<std::mutex> lock(calls_mutex);
    calls.push_back(call);
  }
  operators |= ops;
  const Inside here;
  if (pair_status) return pair_status;
  return library(vt, vs, kr, ki, ft, fs, p, nt, ns, a, b, c, d, e, f, ops, order, zl, znl, zk, znk, i4k, i4nk);
}
extern "C" int peakmom_eval_pw_moments(const double* v, double kr, double ki, int p, int nd, const double* dirs,
                                       int order, peakmom_complex* mom) {
  static const auto library = reinterpret_cast<decltype(&peakmom_eval_pw_moments)>(dlsym(RTLD_NEXT, __func__));
  wave_calls++;
  const Inside here;
  return wave_status ? int(wave_status) : library(v, kr, ki, p, nd, dirs, order, mom);
}

// The E and the H part use the same calls.  Equal bits for 1 and 3 threads; 1 run does not always show a data race.
TEST(waves_call_peakmom_once_for_each_triangle) {
  const Mesh m = icosphere(23, {1, 0.6, 0.35});  // the last task of each loop is not full
  const RwgKernel a(m, cplx(2, 0.5), 0.3);
  const V3 pol = {0.48, 0.6, -0.64}, dir = {0.8, 0, 0.6};
  const auto check = [&](bool threads, const std::function<void()>& wave) {
    wave_calls = 0, met = false, wait_until = threads ? MPI_Wtime() + 5 : 0;
    wave();
    CHECK(wave_calls == int(m.t.size() / 3) && met == threads);
  };
  const int before = omp_get_max_threads();
  Mat b, first_b;
  cplx far, first_far;
  for (int run = 0; run < 6; run++) {
    omp_set_num_threads(run ? 3 : 1);
    check(run, [&] { b = a.plane_wave(pol, dir); });
    if (run == 0) first_b = b;
    check(run, [&] { far = a.far_field(first_b, pol, dir); });
    if (run == 0) first_far = far;
    CHECK(max_diff(b, first_b) == 0 && far == first_far);
  }
  omp_set_num_threads(before);
}

// The EFIE needs only the L integrals, the MFIE only the n x K integrals.
TEST(entries_ask_only_for_their_operators) {
  for (const auto& [alpha, want] : {std::pair(1.0, int(PEAKMOM_OP_L)), {0.0, PEAKMOM_OP_K | PEAKMOM_OP_NK}}) {
    const RwgKernel a(icosphere(2, {1, 1, 1}), 2, alpha);
    operators = 0;
    full(a);
    CHECK(operators == want);
  }
}

TEST(rwg_reports_a_peakmom_error) {
  Mat z(1, 1);
  pair_status = PEAKMOM_DEGENERATE;
  for (const auto& [alpha, order] : {std::pair(1.0, 0), {0.5, 0}, {0.0, 0}, {0.0, 32}, {1.0, 32}}) {
    const RwgKernel a(box(1), 1, alpha, order);
    const auto base = mem::current();
    {
      const auto memory = a.with_memory();  // it keeps no failed pair: 2 triangles have 3 pairs
      for (int i = 0; i < 4; i++) CHECK_THROWS(memory->block({0}, {0}, z), std::runtime_error);
      CHECK_THROWS(a.block({0}, {17}, z), std::runtime_error);
    }
    CHECK(mem::current() == base);
  }
  pair_status = PEAKMOM_OK;
  const RwgKernel a(box(1), 1, 0.5);
  wave_status = PEAKMOM_DEGENERATE;
  CHECK_THROWS(a.plane_wave({1, 0, 0}, {0, 0, 1}), std::runtime_error);
  CHECK_THROWS(a.far_field(Mat(18, 1), {1, 0, 0}, {0, 0, 1}), std::runtime_error);
  const int t = a.edge(17).plus;  // the first of the 2 triangles in the list
  CHECK(t > 1);
  stops<std::runtime_error>("peakmom: status 4, triangles " + std::to_string(t) + " and " + std::to_string(t),
                            [&] { a.plane_wave({1, 0, 0}, {0, 0, 1}, {17}); });
  wave_status = PEAKMOM_OK;
}

// Loss: also PEAKMOM for a pair of 2 bodies.
TEST(peakmom_error_names_the_triangles) {
  const RwgKernel a(joined(box(1), mapped(box(1), [](V3 x) { return x + V3{3, 0, 0}; })), cplx(1, 1), 0.5);
  const int t = a.edge(5).plus, s = a.edge(30).plus;
  CHECK(t < 12 && s >= 12);
  Mat z(1, 1);
  pair_status = PEAKMOM_NONFINITE;
  stops<std::runtime_error>("peakmom: status 3, triangles " + std::to_string(t) + " and " + std::to_string(s),
                            [&] { a.block({5}, {30}, z); });
  pair_status = PEAKMOM_OK;
}

TEST(waves_skip_a_triangle_without_a_function) {
  const Mesh m = plate(3, 3, 1, 1);
  const V3 pol = {0.48, 0.6, -0.64}, dir = {0.8, 0, 0.6};
  const RwgKernel a(m, 2, 1), c(changed(m, [](Mesh& more) {
    more.v.insert(more.v.end(), {0, 0, 3, 1, 0, 3, 0, 1, 3});
    more.t.insert(more.t.end(), {16, 17, 18});
  }), 2, 1);
  const Mat b = a.plane_wave(pol, dir);
  wave_calls = 0;
  CHECK(max_diff(c.plane_wave(pol, dir), b) == 0 && wave_calls == 18);
  CHECK(c.far_field(b, pol, dir) == a.far_field(b, pol, dir) && wave_calls == 2 * 18 + 18);
}

// Rows of 4 processes, 1 of them without a row.
TEST(waves_of_some_rows) {
  const RwgKernel a(icosphere(6, {1, 0.6, 0.35}), cplx(2, 0.5), 0.3);
  const V3 pol = {0.48, 0.6, -0.64}, dir = {0.8, 0, 0.6};
  const Mat b = a.plane_wave(pol, dir);
  const cplx far = a.far_field(b, pol, dir);
  std::vector<int> all = ref::range(0, a.size());
  std::shuffle(all.begin(), all.end(), std::mt19937(5));
  cplx sum = 0;
  for (const auto& [first, last] : {std::pair(0, 1), {1, 1}, {1, 400}, {400, a.size()}}) {
    const std::vector<int> dofs(all.begin() + first, all.begin() + last);
    std::set<int> triangles;
    for (int i : dofs) triangles.insert({a.edge(i).plus, a.edge(i).minus});
    wave_calls = 0;
    const Mat y = a.plane_wave(pol, dir, dofs);
    CHECK(wave_calls == int(triangles.size()) && y.rows() == last - first && y.cols() == 1);
    for (int i = 0; i < y.rows(); i++) CHECK(y(i, 0) == b(dofs[i], 0));
    sum += a.far_field(y, pol, dir, dofs);
    CHECK(wave_calls == 2 * int(triangles.size()));
  }
  CHECK_LE(std::abs(sum - far), 1e-13 * std::abs(far));
}

TEST(waves_reject_wrong_input) {
  const RwgKernel a(box(1), 1, 0.5);
  const V3 pol = {1, 0, 0}, dir = {0, 0, 1};
  const Mat x = a.plane_wave(pol, dir);
  stops("x has 17 rows and 1 columns, not 18 and 1", [&] { a.far_field(Mat(17, 1), pol, dir); });
  stops("x has 18 rows and 2 columns, not 18 and 1", [&] { a.far_field(Mat(18, 2), pol, dir); });
  stops("x has 18 rows and 1 columns, not 2 and 1", [&] { a.far_field(x, pol, dir, {3, 4}); });
  for (const V3& d : {V3{0, 0, 1 + 1e-9}, {0, 0, 0}, {0, 0, std::nan("")}}) {
    stops("not a unit vector", [&] { a.far_field(x, pol, d); });
    stops(std::isnan(d[2]) ? "not normal" : "not a unit vector", [&] { a.plane_wave(pol, d); });
  }
  for (const V3& p : {V3{0, 0, 1}, {1, 0, 1e-9}, {std::nan(""), 0, 0}})
    stops("polarisation is not normal", [&] { a.plane_wave(p, dir); });
  a.plane_wave({-0.6e6 * (1 + 1e-15), 0, 0.8e6}, {0.8, 0, 0.6});  // legal: the limit is relative to |pol|
  for (int i : {-1, 18}) {
    stops("DoF " + std::to_string(i) + " of 18", [&] { a.plane_wave(pol, dir, {0, i}); });
    stops("DoF " + std::to_string(i) + " of 18", [&] { a.far_field(Mat(2, 1), pol, dir, {0, i}); });
  }
  // The far field has no component in the direction dir.
  const cplx far = a.far_field(x, pol, dir);
  CHECK_LE(std::abs(a.far_field(x, {1, 0, 5}, dir) - far), 1e-13 * std::abs(far));
  CHECK_LE(std::abs(a.far_field(x, dir, dir)), 1e-15);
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
      const int once = (pairs + nt) / 2, kept = alpha == 1 ? once : pairs;  // 1 call for (t, s) and (s, t)
      CHECK(int(seen.size()) == once);
      std::sort(seen.begin(), seen.end());
      CHECK(std::unique(seen.begin(), seen.end()) == seen.end());
      // 9 values, the key and 2 pointers.
      CHECK(mem::current() - base == kept * 168LL + 2 * z.size() * std::int64_t(sizeof(cplx)));
      CHECK(int(touching_calls([&] { in_parts(a); }).size()) > 2 * once);  // without memory
    }
    CHECK(mem::current() == base);
  }
}

// Triangles in 1 plane, parallel to the axes or not: no operator K, and no call for the MFIE.
TEST(triangles_in_one_plane_need_no_operator_k) {
  const Mesh m = box(2);
  // Calls: 1 for (t, s) and (s, t).  8 triangles on a face.
  const int calls = (touching_pairs(m) + 48) / 2, flat = 6 * (touching_pairs(plate(2, 2, 1, 1)) - 8) / 2;
  for (const Mesh& c : {m, turned(m)})
    for (double alpha : {0.0, 0.5}) {
      const RwgKernel a(c, 3, alpha);
      const auto memory = a.with_memory();
      const auto seen = touching_calls([&] { full(*memory); });
      int with_k = 0;
      for (const Call& q : seen) with_k += (q.ops & PEAKMOM_OP_NK) != 0;
      CHECK(with_k == calls - flat && int(seen.size()) == (alpha == 0 ? with_k : calls));
    }
}

// DoF 0: the 2 triangles on top of a pyramid.  The part of the operator K is the difference to the flat top.
TEST(small_fold_keeps_the_operator_k) {
  const auto mesh = [](double fold) {
    return Mesh{{0, 0, 0, 1, 0, 0, 0.3, 0.8, 0, 0.6, -0.7 * std::cos(fold), 0.7 * std::sin(fold), 0.4, 0, -1},
                {0, 1, 2, 1, 0, 3, 2, 1, 4, 0, 2, 4, 3, 0, 4, 1, 3, 4}};
  };
  const auto entries = [&](double fold) {  // MFIE from the kernel, and with both operators in each call
    return std::array<cplx, 2>{full(RwgKernel(mesh(fold), 2, 0))(0, 0), direct(mesh(fold), 2, 0)[1](0, 0)};
  };
  const auto flat = entries(0);
  CHECK_LE(std::abs(flat[0] - flat[1]), 1e-13 * std::abs(flat[1]));
  for (double fold : {1e-8, 1e-6, 1e-3, 1.0}) {
    const auto z = entries(fold);
    const cplx k = z[0] - flat[0], ref = z[1] - flat[1];
    CHECK_LE(std::abs(k - ref), 1e-6 * std::abs(ref));
    CHECK_LE(0.03 * fold, std::abs(ref));
  }
}

// Cells of 2 sizes with a common line: PEAKMOM has no rule for a vertex inside an edge of another triangle.  Mesh sizes
// w in m, k w = 2: its status for such a pair changes with w.
TEST(plates_with_different_cells_and_a_common_line) {
  for (bool fold : {false, true})
    for (double w : {1.0, 4.0, 100.0}) {
      const auto place = [&](V3 x) { return fold ? V3{0.5, x[1], x[0]} : V3{0.5 + x[0], x[1], 0}; };
      const Mesh m = mapped(joined(plate(1, 2, 0.5, 1), mapped(plate(1, 6, 0.25, 1), place)),
                            [&](V3 x) { return w * x; });
      const Mat z = full(RwgKernel(m, 2 / w, 1)), r = direct(m, 2 / w, 32)[0];
      CHECK(z.rows() == 3 + 11);
      CHECK_LE(max_diff(z, r) / max_abs(r), 1e-6);
    }
}

// The same with operator K: closed bodies, 1 edge of a cube is 3 edges of the other cube.
TEST(cubes_with_different_cells_and_a_common_edge) {
  for (double w : {1.0, 4.0, 100.0}) {
    const Mesh m = mapped(joined(box(1), mapped(box(3), [](V3 x) { return x + V3{1, 1, 0}; })),
                          [&](V3 x) { return w * x; });
    const auto r = direct(m, 2 / w, 0);
    for (int op : {0, 1}) {
      const Mat z = full(RwgKernel(m, 2 / w, 1 - op));
      CHECK(z.rows() == 18 + 162);
      CHECK_LE(max_diff(z, r[op]) / max_abs(r[op]), 1e-6);
    }
  }
}

// 2 tetrahedra, a corner or a full edge of the second inside an edge of the first.  PEAKMOM alone: no error status, but
// wrong by 5e-3 (EFIE) and 1e-2 (MFIE) for the corner.  The turned bodies: off this edge by the rounding.
TEST(contact_inside_an_edge_of_another_body) {
  const double k = 6;
  const std::vector<double> corner = {0.2, 0, 0, 0.3, -0.8, 0.5, -0.5, -0.6, 0.3, 0.1, -0.9, 0.3},
                            edge = {0.4, 0, 0, 0.5, 0, 0, 0.1, -0.3, 0.6, 0.6, -0.8, 0.5};
  for (const auto& second : {corner, edge}) {
    Mesh m = {{0, 0, 0, 1, 0, 0, 0.5, 0.6, 0, 0.8, 0.5, 0.4},
              {0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3, 4, 6, 5, 4, 5, 7, 5, 6, 7, 6, 4, 7}};
    m.v.insert(m.v.end(), second.begin(), second.end());
    const auto r = direct(m, k, 0);
    for (const Mesh& c : {m, turned(m)})
      for (int op : {0, 1}) {
        const Mat z = full(RwgKernel(c, k, 1 - op));
        double diff = 0, top = 0;  // of the entries between the bodies
        for (int j = 6; j < 12; j++)
          for (int i = 0; i < 6; i++) {
            diff = std::max({diff, std::abs(z(i, j) - r[op](i, j)), std::abs(z(j, i) - r[op](j, i))});
            top = std::max(top, std::abs(r[op](i, j)));
          }
        CHECK_LE(diff, 1e-6 * top);
      }
  }
}

// The centroid of a triangle of 1 cube is in the plane of a face of the other cube, its vertices are not.
TEST(crossed_planes_keep_the_operator_k) {
  const Mesh m = joined(box(1), mapped(box(1), [](V3 x) { return x + V3{1.5, 0.2, 1. / 3}; }));
  const Mat z = full(RwgKernel(m, 2, 0)), r = direct(m, 2, 0)[1];
  double top = 0;  // of the entries between the cubes
  for (int j = 18; j < 36; j++)
    for (int i = 0; i < 18; i++) top = std::max(top, std::abs(r(i, j)));
  CHECK_LE(max_diff(z, r), 1e-6 * top);
}

// Bottom of the unit cube and of a small cube: only the smaller edge shows that they are not in 1 plane.
TEST(small_tilt_of_a_small_triangle_keeps_the_operator_k) {
  const Mesh m = joined(box(1), mapped(box(1), [](V3 x) {
    return V3{1.2 + 1e-4 * x[0], 0.3 + 1e-4 * x[1], 1e-4 * x[2] + 3e-12 * x[0]};
  }));
  const RwgKernel a(m, 2, 0);
  const auto x = a.points();
  int i = 0;  // the diagonal of the bottom
  while (at(x, i) != V3{0.5, 0.5, 0}) i++;
  const cplx z = full(a)(i, 18 + i), r = direct(m, 2, 0)[1](i, 18 + i);
  CHECK_LE(std::abs(z - r), 1e-3 * std::abs(r));
}

// Height of a triangle 1e-3 to 1e-9 of its edge.
TEST(cfie_of_a_body_with_a_very_thin_triangle) {
  for (double h : {1e-3, 1e-6, 1e-9}) {
    const Mesh m = turned({{0, 0, 0, 1, 0, 0, 0.4, -h, 0, 0.3, 0.8, -0.5, 0.6, 0.7, 0.6},
                           {0, 2, 1, 0, 3, 2, 2, 3, 1, 0, 1, 4, 0, 4, 3, 1, 3, 4}});
    const auto r = direct(m, 2, 0);
    for (int op : {0, 1}) {
      const Mat z = full(RwgKernel(m, 2, 1 - op));
      CHECK(z.rows() == 9);
      CHECK_LE(max_diff(z, r[op]), 1e-6 * max_abs(r[op]));
    }
  }
}

TEST(memory_does_not_block_other_pairs) {
  const RwgKernel a(double_cone(12), 1, 0.5);
  const auto memory = a.with_memory();
  met = false;
  wait_until = MPI_Wtime() + 5;
  in_parts(*memory);
  CHECK(met);
}

// Triangle numbers above 2^16.
TEST(memory_on_a_large_mesh) {
  const RwgKernel a(icosphere(60, {1, 0.6, 0.35}), 1, 0.5);
  std::vector<int> d(40);
  std::iota(d.begin(), d.end(), a.size() - 40);
  Mat y(40, 40), z(40, 40);
  const auto memory = a.with_memory();
  for (int twice = 0; twice < 2; twice++) memory->block(d, d, y);
  a.block(d, d, z);
  CHECK(max_diff(y, z) == 0);
}

// The memory keeps 32 pairs per triangle.
TEST(memory_has_a_limit) {
  const Mesh m = double_cone(40);
  const int pairs = touching_pairs(m), kept = 32 * 80;
  CHECK(pairs > kept + 800);
  const RwgKernel a(m, 1, 0);
  const Mat z = full(a);
  const auto base = mem::current();
  const auto memory = a.with_memory();
  std::int64_t calls[2];
  for (auto& n : calls) {
    Mat y;
    n = std::int64_t(touching_calls([&] { y = full(*memory); }).size());
    CHECK(max_diff(y, z) == 0);
  }
  const auto stored = (mem::current() - base) / 168;
  CHECK(stored == kept || stored == kept + 1);  // the last call can add (t, s) and (s, t)
  CHECK(calls[1] == pairs - stored);
  const auto same = 2 * (calls[0] - calls[1]) - stored;  // pairs (t, t) in the memory: 1 call for 1 pair
  CHECK(same > 0 && same <= 80);
}

// Right angles and flat faces: order 32, both operators.
TEST(cube_against_direct_calls_of_peakmom) {
  const Mesh m = box(2);
  const double k = 3;  // not a resonance: the first one of the cube is sqrt(2) pi
  const auto ref = direct(m, k, 32);
  const V3 pol = {0.48, 0.6, -0.64}, dir = {0.8, 0, 0.6};
  for (double alpha : {1.0, 0.0, 0.5}) {
    const RwgKernel a(m, k, alpha);
    Mat r(a.size(), a.size());
    for (std::int64_t i = 0; i < r.size(); i++) r.data()[i] = alpha * ref[0].data()[i] + (1 - alpha) * ref[1].data()[i];
    const Mat z = full(a), b = a.plane_wave(pol, dir), x = solve(r, b);
    CHECK_LE(max_diff(z, r) / max_abs(r), 1e-6);
    CHECK_LE(max_diff(solve(z, b), x) / max_abs(x), 1e-6);
  }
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
    const cplx f = a.far_field(x, pol, dir), g = a.far_field(x, pol, back);
    CHECK_LE(std::abs(4 * pi / k * f.imag() / ext - 1), 0.06);  // optical theorem
    CHECK_LE(std::abs(4 * pi * std::norm(g) / radar - 1), 0.06);
  }
}
