#include "far_pairs.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

namespace ph2 {

namespace {
struct Vec {
  Lanes x, y, z;
};
Vec vec(const double* v) { return {v[0], v[1], v[2]}; }
Vec vec(const Lanes* v) { return {v[0], v[1], v[2]}; }
Vec operator+(const Vec& a, const Vec& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec operator-(const Vec& a, const Vec& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec operator*(const Lanes& s, const Vec& a) { return {s * a.x, s * a.y, s * a.z}; }
void add(Vec& s, const Lanes& w, const Vec& a) { s.x += w * a.x, s.y += w * a.y, s.z += w * a.z; }
Lanes dot(const Vec& a, const Vec& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec cross(const Vec& a, const Vec& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

// 1 / sqrt(x) for x in the range of float: from the float value 1 step of third order.
Lanes inv_sqrt(const Lanes& x) {
  using std::experimental::static_simd_cast;
  using Floats = std::experimental::fixed_size_simd<float, kLanes>;
  const Lanes y = static_simd_cast<Lanes>(1.0f / sqrt(static_simd_cast<Floats>(x))), e = 1.0 - x * y * y;
  return y + y * e * (0.5 + 0.375 * e);
}

// 0 <= x < 1e6: x = q pi/2 + r, |r| <= pi/4; pi/2 in 3 parts, polynomials of fdlibm.
void sincos(const Lanes& x, Lanes& s, Lanes& c) {
  const Lanes n = round(x * (2 / std::numbers::pi)), q = n - 4.0 * floor(0.25 * n);
  const Lanes r =
      ((x - n * 1.57079632673412561417e+00) - n * 6.07710050630396597660e-11) - n * 2.02226624879595063154e-21;
  const Lanes z = r * r;
  const Lanes sr = r + r * z * (-1.66666666666666324348e-01 + z * (8.33333333332248946124e-03 +
                   z * (-1.98412698298579493134e-04 + z * (2.75573137070700676789e-06 +
                   z * (-2.50507602534068634195e-08 + z * 1.58969099521155010221e-10)))));
  const Lanes cr = 1.0 - 0.5 * z + z * z * (4.16666666666666019037e-02 + z * (-1.38888888888741095749e-03 +
                   z * (2.48015872894767294178e-05 + z * (-2.75573143513906633035e-07 +
                   z * (2.08757232129817482790e-09 - z * 1.13596475577881948265e-11)))));
  s = sr, c = cr;
  where(q == 1.0 || q == 3.0, s) = cr;
  where(q == 1.0 || q == 3.0, c) = sr;
  where(q >= 2.0, s) = -s;
  where(q == 1.0 || q == 2.0, c) = -c;
}

// Symmetric triangle rules: 3 barycentric coordinates and the weight; the weights have the sum 1.
constexpr int kMaxPoints = 16;
using Rule = std::vector<std::array<double, 4>>;
void orbit3(Rule& r, double w, double b) {
  const double a = 1 - 2 * b;
  r.insert(r.end(), {{a, b, b, w}, {b, a, b, w}, {b, b, a, w}});
}
void orbit6(Rule& r, double w, double a, double b, double c) {
  r.insert(r.end(), {{a, b, c, w}, {b, c, a, w}, {c, a, b, w}, {a, c, b, w}, {c, b, a, w}, {b, a, c, w}});
}
const Rule& rule(int points) {
  static const std::array<Rule, 3> all = [] {
    std::array<Rule, 3> r;
    const double s = std::sqrt(15.0);
    r[0].push_back({1. / 3, 1. / 3, 1. / 3, 9. / 40});  // degree 5
    orbit3(r[0], (155 - s) / 1200, (6 - s) / 21);
    orbit3(r[0], (155 + s) / 1200, (6 + s) / 21);
    orbit3(r[1], 0.116786275726379, 0.249286745170910);  // degree 6
    orbit3(r[1], 0.050844906370207, 0.063089014491502);
    orbit6(r[1], 0.082851075618374, 0.053145049844817, 0.310352451033784, 0.636502499121399);
    r[2].push_back({1. / 3, 1. / 3, 1. / 3, 0.144315607677787});  // degree 8
    orbit3(r[2], 0.095091634267285, 0.459292588292723);
    orbit3(r[2], 0.103217370534718, 0.170569307751760);
    orbit3(r[2], 0.032458497623198, 0.050547228317031);
    orbit6(r[2], 0.027230314174435, 0.008394777409958, 0.263112829634638, 0.728492392955404);
    return r;
  }();
  return all[points == 7 ? 0 : points == 12 ? 1 : 2];
}
}  // namespace

Triangle triangle(const double* v) {
  Triangle t;
  double e[3][3];
  t.diam = t.rad = 0;
  for (int c = 0; c < 3; c++) t.c[c] = (v[c] + v[3 + c] + v[6 + c]) / 3;
  for (int a = 0; a < 3; a++) {
    const double *p = v + 3 * ((a + 1) % 3), *q = v + 3 * ((a + 2) % 3);
    for (int c = 0; c < 3; c++) t.p[a][c] = v[3 * a + c] - t.c[c], e[a][c] = q[c] - p[c];
    t.len[a] = std::hypot(e[a][0], e[a][1], e[a][2]);
    t.diam = std::max(t.diam, t.len[a]), t.rad = std::max(t.rad, std::hypot(t.p[a][0], t.p[a][1], t.p[a][2]));
  }
  for (int c = 0; c < 3; c++) t.n[c] = e[0][(c + 1) % 3] * e[1][(c + 2) % 3] - e[0][(c + 2) % 3] * e[1][(c + 1) % 3];
  const double a2 = std::hypot(t.n[0], t.n[1], t.n[2]);
  for (double& x : t.n) x /= a2;
  if (!(a2 > 1e-10 * t.diam * t.diam)) t.c[0] = std::nan("");
  return t;
}

void set_lane(Triangles& s, int lane, const Triangle& t) {
  for (int c = 0; c < 3; c++) {
    s.c[c][lane] = t.c[c], s.n[c][lane] = t.n[c], s.len[c][lane] = t.len[c];
    for (int a = 0; a < 3; a++) s.p[a][c][lane] = t.p[a][c];
  }
  s.diam[lane] = t.diam, s.rad[lane] = t.rad;
}

bool wide_lanes() { return std::experimental::native_simd<double>::size() >= 4; }

std::array<int, kLanes> far_rule(const Triangle& t, const Triangles& s, double k) {
  const Vec e = vec(t.c) - vec(s.c);
  const Lanes d = max(Lanes(t.diam), s.diam), r = sqrt(dot(e, e)), gap = (r - t.rad - s.rad) / d, kd = k * d;
  std::array<int, kLanes> out;
  for (int i = 0; i < kLanes; i++) {
    // False for NaN.  With this gap R is 0.5 r to 1.5 r, and R^2 is in the range of float.
    const bool far = gap[i] >= 1.5 && kd[i] <= 2 && r[i] > 1e-18 && r[i] < 1e18;
    out[i] = !far ? 0 : gap[i] < 3 ? 16 : kd[i] > 1 ? 12 : 7;
    if (out[i] != 7 && !wide_lanes()) out[i] = 0;
  }
  return out;
}

void far_block(const Triangle& t, const Triangles& s, double k, double alpha, int points, FarBlock& out,
               FarBlock* back) {
  const Rule& ru = rule(points);
  const bool mfie = alpha != 1;  // else the sums of h stay 0
  const bool turned = mfie && back;  // the moments of eq:farback
  const Vec d = vec(t.c) - vec(s.c), n = vec(t.n), ns = vec(s.n), sp[3] = {vec(s.p[0]), vec(s.p[1]), vec(s.p[2])};
  Vec y[kMaxPoints];
  Lanes ri[kMaxPoints], ph[kMaxPoints], sn[kMaxPoints], cs[kMaxPoints], yy[kMaxPoints];  // 1 / R, k R; |y|^2
  for (int j = 0; j < points; j++) {
    y[j] = ru[j][0] * sp[0] + ru[j][1] * sp[1] + ru[j][2] * sp[2];
    yy[j] = dot(y[j], y[j]);
  }
  // Moments over both triangles of g and of h = (ikR - 1) g / R^2, grad g = h (x - y); [0]: real, [1]: imaginary part.
  const Lanes o(0.0);
  const Vec v0 = {o, o, o};
  Lanes a0[2] = {o, o}, a3[2] = {o, o}, b0[2] = {o, o};
  Vec a1[2] = {v0, v0}, a2[2] = {v0, v0}, b1[2] = {v0, v0}, b2[2] = {v0, v0}, b3[2] = {v0, v0};
  Lanes c0[2] = {o, o}, c2[2] = {o, o}, c3[2] = {o, o};
  Vec c1[2] = {v0, v0};
  for (int i = 0; i < points; i++) {
    const Vec x = ru[i][0] * vec(t.p[0]) + ru[i][1] * vec(t.p[1]) + ru[i][2] * vec(t.p[2]), z = d + x, nx = cross(n, x);
    Lanes g[2] = {o, o}, h[2] = {o, o}, hyy[2] = {o, o};
    Vec gy[2] = {v0, v0}, hy[2] = {v0, v0};
    // Short loops: only then the square roots and the sines of several points overlap in the processor.
    for (int j = 0; j < points; j++) {
      const Vec e = z - y[j];
      const Lanes r2 = dot(e, e);
      ri[j] = inv_sqrt(r2), ph[j] = k * (r2 * ri[j]);
    }
    for (int j = 0; j < points; j++) sincos(ph[j], sn[j], cs[j]);
    for (int j = 0; j < points; j++) {
      const Lanes w = ru[j][3] * ri[j], gr = w * cs[j], gi = w * sn[j];
      g[0] += gr, g[1] += gi, add(gy[0], gr, y[j]), add(gy[1], gi, y[j]);
      if (!mfie) continue;
      const Lanes v = ri[j] * ri[j], hr = -v * (gr + ph[j] * gi), hi = v * (ph[j] * gr - gi);
      h[0] += hr, h[1] += hi, add(hy[0], hr, y[j]), add(hy[1], hi, y[j]);
      if (turned) hyy[0] += hr * yy[j], hyy[1] += hi * yy[j];
    }
    const Lanes w(ru[i][3]), wz = w * dot(ns, z);
    for (int q = 0; q < 2; q++) {
      a0[q] += w * g[q], add(a1[q], w, gy[q]), add(a2[q], w * g[q], x), a3[q] += w * dot(x, gy[q]);
      if (!mfie) continue;
      const Vec p = cross(z, hy[q]), e = h[q] * z - hy[q];
      b0[q] += w * dot(nx, p), add(b1[q], w, p), add(b2[q], w, cross(e, nx)), add(b3[q], w, e);
      if (!turned) continue;
      c0[q] += wz * hyy[q], add(c1[q], wz, hy[q]), c2[q] += wz * h[q], c3[q] += w * (dot(hy[q], z) - hyy[q]);
    }
  }
  for (int a = 0; a < 3; a++) {
    const Vec pa = vec(t.p[a]), na = cross(n, pa), da = d + pa;
    const Lanes height = dot(ns, da);  // of the vertex a above the plane of the source triangle
    for (int b = 0; b < 3; b++) {
      const Lanes f = t.len[a] / (16 * std::numbers::pi) * s.len[b], pp = dot(pa, sp[b]) - 4 / (k * k);
      const Vec m = cross(na, sp[b]);
      Lanes l[2], nk[2];
      for (int q = 0; q < 2; q++) {
        l[q] = a3[q] - dot(pa, a1[q]) - dot(sp[b], a2[q]) + pp * a0[q];
        nk[q] = b0[q] - dot(na, b1[q]) + dot(sp[b], b2[q]) - dot(m, b3[q]);
      }
      out.re[a + 3 * b] = f * (alpha * k * l[1] + (1 - alpha) * nk[0]);  // L has the factor -ik
      out.im[a + 3 * b] = f * ((1 - alpha) * nk[1] - alpha * k * l[0]);
      if (!back) continue;
      if (turned)
        for (int q = 0; q < 2; q++)
          nk[q] = dot(da + sp[b], c1[q]) - c0[q] - dot(da, sp[b]) * c2[q] - height * (c3[q] - dot(sp[b], b3[q]));
      back->re[b + 3 * a] = f * (alpha * k * l[1] + (1 - alpha) * nk[0]);
      back->im[b + 3 * a] = f * ((1 - alpha) * nk[1] - alpha * k * l[0]);
    }
  }
}

std::array<bool, kLanes> far_pairs(const Triangle& t, const Triangles& s, int n, double k, double alpha, bool back,
                                   Both* z) {
  std::array<bool, kLanes> done{};
  const auto points = far_rule(t, s, k);
  for (int q : {7, 12, 16}) {
    if (std::count(points.begin(), points.begin() + n, q) == 0) continue;
    FarBlock f, g;
    far_block(t, s, k, alpha, q, f, back ? &g : nullptr);
    for (int i = 0; i < n; i++) {
      if (points[i] != q) continue;
      done[i] = true;
      for (int e = 0; e < 9; e++) z[i].there[e] = {f.re[e][i], f.im[e][i]};
      for (int e = 0; back && e < 9; e++) z[i].back[e] = {g.re[e][i], g.im[e][i]};
    }
  }
  return done;
}

}  // namespace ph2
