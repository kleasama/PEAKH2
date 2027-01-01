#include "kernel_rwg.hpp"

#include <peakmom.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <numbers>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>

#include "far_pairs.hpp"
#include "threads.hpp"

namespace ph2 {

namespace {
using V3 = std::array<double, 3>;
V3 operator-(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
V3 cross(const V3& a, const V3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double dot(const V3& a, const V3& b) {
  double s = 0;
  for (int c = 0; c < 3; c++) s += a[c] * b[c];
  return s;
}
double length(const V3& a) { return std::hypot(a[0], a[1], a[2]); }
void check(int st, int t, int s) {  // plane wave: t == s
  if (st == PEAKMOM_OK) return;
  throw std::runtime_error("peakmom: status " + std::to_string(st) + ", triangles " + std::to_string(t) + " and " +
                           std::to_string(s));
}
// All in 1 plane: grad g x f_b is normal to it, so <n x f_a, K f_b> = 0.
bool coplanar(const Triangle& t, const Triangle& s) {
  for (const auto& p : s.p) {
    double h = 0;
    for (int c = 0; c < 3; c++) h += t.n[c] * (s.c[c] + p[c] - t.c[c]);
    if (!(std::abs(h) <= 1e-10 * std::min(t.diam, s.diam))) return false;
  }
  return true;
}
struct Part {  // of a triangle: vertices; function a of the triangle = sum_i f[a][i] x function i of the part
  std::array<V3, 3> v, f;
};
// x is in the edge a b, not at its ends.  1e-10 of its length: for rounding.  Each triangle has a larger height.
bool inside(const V3& x, const V3& a, const V3& b) {
  return dot(x - a, x - b) < 0 && length(cross(x - a, b - a)) <= 1e-10 * dot(b - a, b - a);
}
// The part of p with the point x, inside the edge j o, in the place of j.  Its function o has the flux through the cut.
Part cut(const Part& p, const V3& x, int j, int o) {
  const V3 &pj = p.v[j], &po = p.v[o], &pe = p.v[3 - j - o];
  const double scale = 1 / (length(pj - po) * length(x - pe));
  const double wj = scale * length(x - pj) * length(pe - po), wo = scale * length(x - po) * length(pe - pj);
  Part q = p;
  q.v[j] = x;
  for (V3& f : q.f) f[o] = wo * f[o] - wj * f[j];
  return q;
}
// PEAKMOM has no rule for a vertex inside an edge of another triangle: 1 cut from each such vertex to the opposite one.
std::vector<Part> parts(const std::array<V3, 3>& v, const std::array<V3, 3>& other) {
  std::vector<Part> all = {{v, {V3{1, 0, 0}, V3{0, 1, 0}, V3{0, 0, 1}}}};
  for (const V3& x : other)
    for (int i = int(all.size()) - 1; i >= 0; i--)
      for (int e = 0; e < 3; e++) {
        const Part& p = all[i];
        const int j = (e + 1) % 3, o = (e + 2) % 3;
        if (!inside(x, p.v[j], p.v[o])) continue;
        const Part q = cut(p, x, o, j);
        all[i] = cut(p, x, j, o);
        all.push_back(q);
        break;
      }
  return all;
}
using Corners = std::array<V3, 3>;
Pair transpose(const Pair& z) { return {z[0], z[3], z[6], z[1], z[4], z[7], z[2], z[5], z[8]}; }
// alpha z^L + (1 - alpha) (z^nK + i4^nK / 2) of (t, s) with order `order`; nk false: without the second term.
Pair one_direction(const Corners& t, const Corners& s, cplx k, double alpha, bool nk, int order, int* status) {
  Pair zl = {}, znk = {};  // an output that is not in ops stays 0
  double i4[9] = {};
  const int ops = (alpha != 0 ? PEAKMOM_OP_L : 0) | (nk ? PEAKMOM_OP_NK : 0);
  *status = peakmom_rwg_pair(t[0].data(), s[0].data(), k.real(), k.imag(), ops, order, zl.data(), nullptr, nullptr,
                             znk.data(), nullptr, i4);
  for (int e = 0; e < 9; e++) zl[e] = alpha * zl[e] + (1 - alpha) * (znk[e] + 0.5 * i4[e]);
  return zl;
}
// The same of (t, s) and of (s, t), 1 PEAKMOM call.  z^L and i4^nK are symmetric.  K also: <n' x f_b, K f_a> =
// <f_a, K (n' x f_b)>, so the call has the 6 source functions f_b and n' x f_b.  (eq:turned)
Both both_directions(const Corners& t, const Corners& s, cplx k, double alpha, bool nk, int order, int* status) {
  if (!nk) {
    const Pair z = one_direction(t, s, k, alpha, nk, order, status);
    return {z, transpose(z)};
  }
  double f[6][3][3], div[6][3] = {}, div_turned[6][3] = {};  // at the vertices of s: function, div f, div (n' x f)
  V3 n = cross(s[1] - s[0], s[2] - s[0]);
  const double a2 = length(n);
  for (double& x : n) x /= a2;
  for (int b = 0; b < 3; b++) {
    const double w = length(s[(b + 1) % 3] - s[(b + 2) % 3]) / a2;
    for (int j = 0; j < 3; j++) {
      const V3 r = s[j] - s[b], q = cross(n, r);
      for (int c = 0; c < 3; c++) f[b][j][c] = w * r[c], f[3 + b][j][c] = w * q[c];
      div[b][j] = 2 * w, div_turned[3 + b][j] = -2 * w;
    }
  }
  cplx zl[18] = {}, zk[18], znk[18];  // [a + 3 b]
  double i4k[18], i4nk[18];
  const int ops = (alpha != 0 ? PEAKMOM_OP_L : 0) | PEAKMOM_OP_K | PEAKMOM_OP_NK;
  *status = peakmom_eval_tested_pair(t[0].data(), s[0].data(), k.real(), k.imag(), PEAKMOM_RWG, PEAKMOM_TABLES, 1, 3, 6,
                                     nullptr, nullptr, nullptr, f[0][0], div[0], div_turned[0], ops, order, zl, nullptr,
                                     zk, znk, i4k, i4nk);
  Both z = {};
  if (*status == PEAKMOM_INVALID_ARGUMENT) {  // height below 1e-7 edges: for PEAKMOM f is not in the plane of s
    z.there = one_direction(t, s, k, alpha, nk, order, status);
    if (*status == PEAKMOM_OK) z.back = one_direction(s, t, k, alpha, nk, order, status);
  } else if (*status == PEAKMOM_OK) {
    for (int b = 0; b < 3; b++)
      for (int a = 0; a < 3; a++) {
        const int e = a + 3 * b;
        z.there[e] = alpha * zl[e] + (1 - alpha) * (znk[e] + 0.5 * i4nk[e]);
        z.back[b + 3 * a] = alpha * zl[e] + (1 - alpha) * (zk[9 + e] + 0.5 * i4nk[e]);
      }
  }
  return z;
}
// f(0) to f(n - 1) on all threads, 256 in each task: 1 call of f needs only about 1 us.
template <class F>
void short_tasks(int n, const F& f) {
  constexpr int kTask = 256;
  pfor((n + kTask - 1) / kTask, [&](std::int64_t task) {
    const int first = int(task) * kTask;
    for (int i = first; i < std::min(n, first + kTask); i++) f(i);
  });
}
struct Use {  // of a triangle by a DoF: position in the DoF list, local function, sign
  int pos, loc;
  double sign;
};
struct Uses {  // of a triangle by 2 lists of DoFs
  int triangle;
  std::vector<Use> there, back;
};
// Each triangle 1 time, in ascending order: its integrals serve all its DoFs in the lists.
std::vector<Uses> triangle_uses(const std::vector<std::array<int, 2>>& half, const std::vector<int>& there,
                                const std::vector<int>& back) {
  std::map<int, Uses> u;
  for (auto [dofs, list] : {std::pair(&there, &Uses::there), std::pair(&back, &Uses::back)})
    for (int pos = 0; pos < int(dofs->size()); pos++)
      for (int side : {0, 1}) {
        const int h = half[(*dofs)[pos]][side];
        (u[h / 3].*list).push_back({pos, h % 3, side ? -1.0 : 1.0});
      }
  std::vector<Uses> v;
  for (auto& [t, uses] : u) uses.triangle = t, v.push_back(std::move(uses));
  return v;
}
std::vector<int> all(int n) {  // 0 to n - 1
  std::vector<int> v(n);
  std::iota(v.begin(), v.end(), 0);
  return v;
}
constexpr double kUnit = 1e-10;  // error of a unit vector and of a right angle; PEAKMOM: 1e-9
// Error with numbers: stop("triangle ", 5, " has no area").
template <class... T>
[[noreturn]] void stop(const T&... part) {
  std::ostringstream s;
  s << "RwgKernel: ";
  (s << ... << part);
  throw std::invalid_argument(s.str());
}
V3 vertex(const Mesh& m, int v) {
  const double* x = &m.v[3 * std::size_t(v)];
  return {x[0], x[1], x[2]};
}
Corners corners(const Mesh& m, int t) {
  const int* v = &m.t[3 * std::size_t(t)];
  return {vertex(m, v[0]), vertex(m, v[1]), vertex(m, v[2])};
}
// Stops if 2 vertices are nearer than `limit`.  Then all steps between them in the order of x are <= limit: only chains
// of such steps need a search in the order of y, then of z, then of all pairs.  So a mesh in 1 plane is as fast.
using Place = std::pair<double, int>;  // coordinate, vertex
void check_distances(const Mesh& m, Place* first, Place* last, double limit, int axis = 0) {
  if (axis == 3) {
    for (const Place* p = first; p != last; p++)
      for (const Place* q = first; q != p; q++) {
        const auto [a, b] = std::minmax(p->second, q->second);
        const double d = length(vertex(m, a) - vertex(m, b));
        if (d <= limit)
          stop("vertices ", a, " and ", b, " are 1 point: use 1 number for it (distance ", d, ", limit ", limit,
               ": 1e-6 of the shortest edge)");
      }
    return;
  }
  for (Place* p = first; p != last; p++) p->first = vertex(m, p->second)[axis];
  std::sort(first, last);
  for (Place *p = first, *end; p != last; p = end) {
    for (end = p + 1; end != last && end->first - end[-1].first <= limit;) end++;
    if (end - p > 1) check_distances(m, p, end, limit, axis + 1);
  }
}
// All rules of the constructor, except those of the edges.
void check_input(const Mesh& m, cplx k, double alpha, int order) {
  if (!(alpha >= 0 && alpha <= 1)) stop("alpha ", alpha, " is not in [0, 1]");
  if (!std::isfinite(k.real()) || !std::isfinite(k.imag())) stop("k is not finite");
  if (k.imag() < 0) stop("Im k is ", k.imag(), ": loss needs Im k > 0 with the time factor exp(-i omega t)");
  if (k == 0.0 && alpha > 0) stop("k is 0: only for alpha 0, the EFIE has the factor 1 / k");
  if (order < PEAKMOM_FAST || order > 32) stop("order ", order, " is not in ", int(PEAKMOM_FAST), " to 32");
  if (m.v.size() % 3 || m.t.size() % 3) stop("a vertex needs 3 coordinates, a triangle 3 vertices");
  if (m.t.size() > INT_MAX) stop("more than 2^31 / 3 triangles");
  const std::size_t nv = m.v.size() / 3;
  std::vector<Place> vertices;  // of the triangles
  std::vector<char> known(nv);
  for (std::size_t i = 0; i < m.t.size(); i++) {
    const int v = m.t[i];
    if (v < 0 || std::size_t(v) >= nv)
      stop("triangle ", i / 3, " has the vertex ", v, ", but the mesh has ", nv, " vertices and the first number is 0");
    if (!std::exchange(known[v], 1)) vertices.push_back({0, v});
  }
  double shortest = std::numeric_limits<double>::infinity();  // edge
  for (int t = 0; t < int(m.t.size() / 3); t++) {
    const Triangle q = triangle(corners(m, t)[0].data());
    if (std::isnan(q.c[0])) stop("triangle ", t, " has no area, or a coordinate that is not finite");
    const double waves = std::abs(k) * q.diam / (2 * std::numbers::pi);
    if (!(waves <= 1)) stop("triangle ", t, " has an edge of ", waves, " wavelengths, limit 1: is the mesh in metres?");
    shortest = std::min({shortest, q.len[0], q.len[1], q.len[2]});
  }
  check_distances(m, vertices.data(), vertices.data() + vertices.size(), 1e-6 * shortest);
}
// The half functions + and - of each edge with 2 triangles.  h = 3 t + a: triangle t, edge opposite its vertex a.
// The triangle with the lower number has the +.  DoF order: ascending h of the -.
// closed: each edge needs 2 triangles with the same orientation.
std::vector<std::array<int, 2>> half_functions(const std::vector<int>& triangles, bool closed) {
  const int n = int(triangles.size());
  std::vector<std::array<int, 3>> edges(n);  // 2 vertices in ascending order, h
  const auto corner = [&](int h, int j) { return triangles[h - h % 3 + (h + j) % 3]; };
  for (int h = 0; h < n; h++) {
    const auto [a, b] = std::minmax({corner(h, 1), corner(h, 2)});
    edges[h] = {a, b, h};
  }
  std::sort(edges.begin(), edges.end());
  std::vector<int> plus(n, -1);  // [h]: the + of the edge with the - h
  for (int i = 0, end; i < n; i = end) {
    const auto [a, b, h] = edges[i];
    for (end = i + 1; end < n && edges[end][0] == a && edges[end][1] == b;) end++;
    if (end - i > 2) stop("the edge of the vertices ", a, " and ", b, " has more than 2 triangles, one is ", h / 3);
    if (end - i == 2) {
      const int g = edges[i + 1][2];
      if (closed && corner(h, 1) == corner(g, 1))
        stop("triangles ", h / 3, " and ", g / 3, " have a common edge, but opposite normals");
      plus[g] = h;
    } else if (closed) {
      stop("triangle ", h / 3, " has no neighbour at the edge of the vertices ", a, " and ", b,
           ": open surface (needs alpha 1), or a gap in a closed body (double vertices, missing triangle)");
    }
  }
  std::vector<std::array<int, 2>> half;
  half.reserve(n / 2);
  for (int h = 0; h < n; h++)
    if (plus[h] >= 0) half.push_back({plus[h], h});
  if (half.empty()) stop("no edge has 2 triangles");
  return half;
}
// The first triangle of a body with inward normals (negative volume); -1: none.  Closed bodies only.
int inward_triangle(const Mesh& m, const std::vector<std::array<int, 2>>& half) {
  std::vector<int> body = all(int(m.t.size() / 3));  // [t]: t, or a triangle of the same body with a lower number
  const auto first = [&](int t) {
    while (body[t] != t) t = body[t] = body[body[t]];
    return t;
  };
  for (const auto& [plus, minus] : half) {
    const auto [a, b] = std::minmax({first(plus / 3), first(minus / 3)});
    body[b] = a;
  }
  std::vector<double> volume(body.size());
  for (int t = 0; t < int(body.size()); t++) {
    const int b = first(t);
    const V3 o = corners(m, b)[0];  // a point of the body: far from 0 the volume keeps its digits
    const auto v = corners(m, t);
    volume[b] += dot(v[0] - o, cross(v[1] - o, v[2] - o));
  }
  const auto inward = std::find_if(volume.begin(), volume.end(), [](double x) { return x < 0; });
  return inward == volume.end() ? -1 : int(inward - volume.begin());
}
}  // namespace

RwgKernel::RwgKernel(Mesh m, cplx k, double alpha, int order)
    : m_(std::move(m)), k_(k), alpha_(alpha), order_(order) {
  check_input(m_, k_, alpha_, order_);
  half_ = half_functions(m_.t, alpha_ != 1);
  if (alpha_ != 1) inward_ = inward_triangle(m_, half_);
}

Edge RwgKernel::edge(int dof) const {
  const auto [plus, minus] = half_[dof];
  const int* v = &m_.t[plus - plus % 3];
  return {v[(plus + 1) % 3], v[(plus + 2) % 3], plus / 3, minus / 3};
}

std::vector<double> RwgKernel::points() const {
  std::vector<double> x;
  x.reserve(3 * half_.size());
  for (int i = 0; i < size(); i++) {
    const Edge e = edge(i);
    const V3 a = vertex(m_, e.a), b = vertex(m_, e.b);
    for (int c = 0; c < 3; c++) x.push_back(0.5 * (a[c] + b[c]));
  }
  return x;
}

bool RwgKernel::common_vertex(int t, int s) const {
  const int *a = &m_.t[3 * std::size_t(t)], *b = &m_.t[3 * std::size_t(s)];
  return std::find_first_of(a, a + 3, b, b + 3) != a + 3;
}

Both RwgKernel::pair(int t, int s) const {
  const auto vt = corners(m_, t), vs = corners(m_, s);
  const bool nk = alpha_ != 1 && (t == s || !coplanar(triangle(vt[0].data()), triangle(vs[0].data())));
  Both z = {};
  if (alpha_ == 0 && !nk) return z;
  for (const Part& a : parts(vt, vs))
    for (const Part& b : parts(vs, vt)) {
      int status = PEAKMOM_OK;
      const Both y = both_directions(a.v, b.v, k_, alpha_, nk, order_, &status);
      check(status, t, s);
      for (int j = 0; j < 3; j++)
        for (int i = 0; i < 3; i++)
          for (int g = 0; g < 3; g++)
            for (int f = 0; f < 3; f++) {
              const double w = a.f[f][i] * b.f[g][j];
              z.there[f + 3 * g] += w * y.there[i + 3 * j], z.back[g + 3 * f] += w * y.back[j + 3 * i];
            }
    }
  return z;
}

// Keeps up to kMost pairs per triangle of the mesh (a regular mesh has 13).  The PEAKMOM call runs under the lock of
// its shard: a second thread that needs the pair waits for it.  (alg:nearpairs)
struct RwgKernel::Memory : Kernel {
  explicit Memory(const RwgKernel& k) : a(k) {}
  ~Memory() override { mem::account(-kBytes * stored); }
  int size() const override { return a.size(); }
  std::vector<double> points() const override { return a.points(); }
  void block(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out) const override {
    Mat none;
    a.fill({rows, cols, out}, {{}, {}, none}, this);
  }
  void both(const Request& there, const Request& back) const override { a.fill(there, back, this); }
  Both pair(int t, int s) const {  // t <= s
    const auto key = [](int x, int y) { return std::uint64_t(x) << 32 | std::uint64_t(y); };
    const bool symmetric = a.alpha_ == 1 || t == s;  // (s, t) is the transpose: not in the memory
    Shard& q = shards[key(t, s) * 0x9E3779B97F4A7C15u >> 54];
    {
      const std::lock_guard<std::mutex> lock(q.mutex);
      const auto it = q.pairs.find(key(t, s));
      if (it != q.pairs.end()) return {it->second, symmetric ? transpose(it->second) : q.pairs.at(key(s, t))};
      if (stored < kMost * std::int64_t(a.m_.t.size() / 3)) {
        const Both p = a.pair(t, s);
        if (!symmetric) q.pairs.emplace(key(s, t), p.back);
        q.pairs.emplace(key(t, s), p.there);
        const int added = symmetric ? 1 : 2;
        stored += added;
        mem::account(added * kBytes);
        return p;
      }
    }
    return a.pair(t, s);
  }
  using Pairs = std::unordered_map<std::uint64_t, Pair>;
  struct Shard {
    std::mutex mutex;
    Pairs pairs;
  };
  static constexpr std::int64_t kMost = 32, kBytes = sizeof(Pairs::value_type) + 2 * sizeof(void*);
  const RwgKernel& a;
  mutable std::array<Shard, 1024> shards;
  mutable std::atomic<std::int64_t> stored{0};
};

std::unique_ptr<Kernel> RwgKernel::with_memory() const { return std::make_unique<Memory>(*this); }

void RwgKernel::block(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out) const {
  Mat none;
  fill({rows, cols, out}, {{}, {}, none}, nullptr);
}
void RwgKernel::both(const Request& there, const Request& back) const { fill(there, back, nullptr); }

// A pair that far_pairs leaves: 1 set of integrals for (t, s) and (s, t).  The memory has only pairs with a common
// vertex.  (alg:nearpairs)
Both RwgKernel::near_pair(int t, int s, const Memory* memory) const {
  if (t > s) {
    const Both p = near_pair(s, t, memory);
    return {p.back, p.there};
  }
  return memory && common_vertex(t, s) ? memory->pair(t, s) : pair(t, s);
}

// kLanes source triangles at a time: far pairs together, 1 PEAKMOM call for each other pair.  Test and source: roles
// in `there`; in `back` they are exchanged.  (alg:farpairs)
void RwgKernel::fill(const Request& there, const Request& back, const Memory* memory) const {
  const auto ut = triangle_uses(half_, there.rows, back.cols), us = triangle_uses(half_, there.cols, back.rows);
  const int nt = int(ut.size()), ns = int(us.size());
  std::vector<Triangle> test;
  for (const auto& u : ut) test.push_back(triangle(corners(m_, u.triangle)[0].data()));
  const bool simd = order_ == 0 && k_.imag() == 0 && k_.real() > 1e-150;  // 1 / k^2 must be finite
  std::vector<Both> z(kLanes * std::size_t(nt));  // [kLanes r + i]: test triangle r, lane i
  for (const Request* q : {&there, &back})
    for (int j = 0; j < q->out.cols(); j++) std::fill_n(q->out.col(j), q->out.rows(), cplx(0));
  for (int first = 0; first < ns; first += kLanes) {
    const int n = std::min(kLanes, ns - first);
    const Uses* source = &us[first];
    Triangles src;  // the last triangle fills the free lanes
    for (int i = 0; i < kLanes; i++)
      set_lane(src, i, triangle(corners(m_, source[std::min(i, n - 1)].triangle)[0].data()));
    for (int r = 0; r < nt; r++) {
      const auto in_there = [&](const Uses& s) { return !ut[r].there.empty() && !s.there.empty(); };
      const auto in_back = [&](const Uses& s) { return !ut[r].back.empty() && !s.back.empty(); };
      const bool any_back = std::any_of(source, source + n, in_back);
      if (!any_back && std::none_of(source, source + n, in_there)) continue;
      Both* zr = &z[kLanes * std::size_t(r)];
      const auto done =
          simd ? far_pairs(test[r], src, n, k_.real(), alpha_, any_back, zr) : std::array<bool, kLanes>{};
      for (int i = 0; i < n; i++)
        if (!done[i] && (in_there(source[i]) || in_back(source[i])))
          zr[i] = near_pair(ut[r].triangle, source[i].triangle, memory);
    }
    // Signed scatter, source triangle first: the order of the 4 terms of an entry does not depend on the block.
    for (int i = 0; i < n; i++)
      for (int r = 0; r < nt; r++) {
        const Both& p = z[kLanes * std::size_t(r) + i];
        for (const Use& b : source[i].there)
          for (const Use& a : ut[r].there) there.out(a.pos, b.pos) += a.sign * b.sign * p.there[a.loc + 3 * b.loc];
        for (const Use& b : source[i].back)
          for (const Use& a : ut[r].back) back.out(b.pos, a.pos) += a.sign * b.sign * p.back[b.loc + 3 * a.loc];
      }
  }
}

// Triangle t: mom[at[t]][j] = int_t b_j exp(i k d.r) dS, b_j: barycentric coordinate of the vertex j.
struct RwgKernel::Moments {
  std::vector<int> at;  // -1: not a triangle of the DoFs
  std::vector<std::array<cplx, 3>> mom;
};

RwgKernel::Moments RwgKernel::moments(const V3& d, const std::vector<int>& dofs) const {
  if (!(std::abs(length(d) - 1) <= kUnit)) stop("the direction is not a unit vector: |dir| - 1 = ", length(d) - 1);
  Moments m{std::vector<int>(m_.t.size() / 3, -1), {}};
  std::vector<int> triangles;
  for (int i : dofs) {
    if (i < 0 || i >= size()) stop("DoF ", i, " of ", size());
    for (int h : half_[i])
      if (int& at = m.at[h / 3]; at < 0) {
        at = int(triangles.size());
        triangles.push_back(h / 3);
      }
  }
  m.mom.resize(triangles.size());
  short_tasks(int(triangles.size()), [&](int i) {
    const int t = triangles[i];
    const auto v = corners(m_, t);
    check(peakmom_eval_pw_moments(v[0].data(), k_.real(), k_.imag(), 1, 1, d.data(), 0, m.mom[i].data()), t, t);
  });
  return m;
}

// int_S f_i . u exp(i k d.r) dS with the moments for d, or with n x f_i in place of f_i (rot).
cplx RwgKernel::tested(int i, const Moments& m, const V3& u, bool rot) const {
  cplx sum = 0;
  for (int side : {0, 1}) {
    const int t = half_[i][side] / 3, a = half_[i][side] % 3;
    const auto v = corners(m_, t);
    const V3 n = cross(v[1] - v[0], v[2] - v[0]);
    const double a2 = length(n), len = length(v[(a + 1) % 3] - v[(a + 2) % 3]);
    for (int j = 0; j < 3; j++) {
      V3 f = v[j] - v[a];
      for (double& x : f) x *= len / a2;
      if (rot) {
        f = cross(n, f);
        for (double& x : f) x /= a2;
      }
      sum += (side ? -1.0 : 1.0) * dot(f, u) * m.mom[m.at[t]][j];
    }
  }
  return sum;
}

Mat RwgKernel::plane_wave(const V3& pol, const V3& dir) const { return plane_wave(pol, dir, all(size())); }

Mat RwgKernel::plane_wave(const V3& pol, const V3& dir, const std::vector<int>& dofs) const {
  if (inward_ >= 0)
    stop("the body of triangle ", inward_, " has inward normals, but the source of a plane wave is outside");
  if (!(std::abs(dot(pol, dir)) <= kUnit * length(pol))) stop("the polarisation is not normal to the direction");
  // EFIE: <f, E> / zeta.  MFIE: <f, n x H> = -<n x f, zeta H> / zeta, zeta H = dir x E.  (eq:planewave)
  const Moments mom = moments(dir, dofs);
  const V3 zeta_h = cross(dir, pol);
  Mat b(int(dofs.size()), 1);
  short_tasks(b.rows(), [&](int i) {
    const cplx e = tested(dofs[i], mom, pol, false), m = tested(dofs[i], mom, zeta_h, true);
    b(i, 0) = (alpha_ * e - (1 - alpha_) * m) / kZeta0;
  });
  return b;
}

cplx RwgKernel::far_field(const Mat& x, const V3& pol, const V3& dir) const {
  return far_field(x, pol, dir, all(size()));
}

// F.pol = i k zeta / (4 pi) sum_n x_n int f_n . u exp(-i k dir.r) dS, u: part of pol normal to dir.
cplx RwgKernel::far_field(const Mat& x, const V3& pol, const V3& dir, const std::vector<int>& dofs) const {
  if (std::size_t(x.rows()) != dofs.size() || x.cols() != 1)
    stop("far_field: x has ", x.rows(), " rows and ", x.cols(), " columns, not ", dofs.size(), " and 1");
  const Moments mom = moments({-dir[0], -dir[1], -dir[2]}, dofs);
  V3 u = pol;
  for (int c = 0; c < 3; c++) u[c] -= dot(pol, dir) * dir[c];
  std::vector<cplx> f(dofs.size());
  short_tasks(x.rows(), [&](int i) { f[i] = tested(dofs[i], mom, u, false); });
  cplx sum = 0;
  for (int i = 0; i < x.rows(); i++) sum += x(i, 0) * f[i];
  return cplx(0, kZeta0 / (4 * std::numbers::pi)) * k_ * sum;
}

}  // namespace ph2
