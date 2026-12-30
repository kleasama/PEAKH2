#include <peakmom.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

#include "far_pairs.hpp"
#include "kernel.hpp"

namespace ph2 {

namespace {
void check(int st) {
  if (st != PEAKMOM_OK) throw std::runtime_error("peakmom: status " + std::to_string(st));
}
struct Use {  // of a triangle by a DoF: position in the DoF list, local function, sign
  int pos, loc;
  double sign;
};
using Uses = std::vector<std::pair<int, std::vector<Use>>>;  // by triangle number
// Each triangle 1 time: its integrals serve all its DoFs in the list.
Uses triangle_uses(const std::vector<int>& half, const std::vector<int>& dofs) {
  std::map<int, std::vector<Use>> u;
  for (int pos = 0; pos < int(dofs.size()); pos++)
    for (int side : {0, 1}) {
      const int h = half[2 * std::size_t(dofs[pos]) + side];
      u[h / 3].push_back({pos, h % 3, side ? -1.0 : 1.0});
    }
  return Uses(u.begin(), u.end());
}
// The half functions + and - of each interior edge.  h = 3 t + a: triangle t, edge opposite its vertex a.
// The triangle with the lower number has the +.  DoF order: ascending h of the -.
std::vector<int> half_functions(const std::vector<int>& triangles) {
  const int n = int(triangles.size() / 3) * 3;
  std::vector<std::array<int, 3>> edges(n);  // 2 vertices in ascending order, h
  for (int h = 0; h < n; h++) {
    const int* v = &triangles[h - h % 3];
    const auto [a, b] = std::minmax(v[(h + 1) % 3], v[(h + 2) % 3]);
    edges[h] = {a, b, h};
  }
  std::sort(edges.begin(), edges.end());
  const auto equal = [&](int i, int j) { return edges[i][0] == edges[j][0] && edges[i][1] == edges[j][1]; };
  std::vector<int> plus(n, -1);  // [h]: the + of the edge with the - h
  for (int i = 1; i < n; i++) {
    if (!equal(i - 1, i)) continue;
    if (i > 1 && equal(i - 2, i)) throw std::invalid_argument("RwgKernel: edge with more than 2 triangles");
    plus[edges[i][2]] = edges[i - 1][2];
  }
  std::vector<int> half;
  half.reserve(n);
  for (int h = 0; h < n; h++)
    if (plus[h] >= 0) half.insert(half.end(), {plus[h], h});
  return half;
}
}  // namespace

RwgKernel::RwgKernel(Mesh m, cplx k, double alpha, int order)
    : m_(std::move(m)), k_(k), alpha_(alpha), order_(order), half_(half_functions(m_.t)) {}

std::array<double, 9> RwgKernel::corners(int t) const {
  std::array<double, 9> v;
  for (int a = 0; a < 3; a++) std::copy_n(&m_.v[3 * std::size_t(m_.t[3 * std::size_t(t) + a])], 3, &v[3 * a]);
  return v;
}

std::vector<double> RwgKernel::points() const {
  std::vector<double> x;
  x.reserve(3 * std::size_t(size()));
  for (int i = 0; i < size(); i++) {
    const int h = half_[2 * std::size_t(i)];
    const auto v = corners(h / 3);
    for (int c = 0; c < 3; c++) x.push_back(0.5 * (v[3 * ((h + 1) % 3) + c] + v[3 * ((h + 2) % 3) + c]));
  }
  return x;
}

bool RwgKernel::common_vertex(int t, int s) const {
  const int *a = &m_.t[3 * std::size_t(t)], *b = &m_.t[3 * std::size_t(s)];
  return std::find_first_of(a, a + 3, b, b + 3) != a + 3;
}

RwgKernel::Pair RwgKernel::pair(int t, int s) const {
  const bool l = alpha_ != 0, nk = alpha_ != 1;
  const int ops = (l ? PEAKMOM_OP_L : 0) | (nk ? PEAKMOM_OP_NK : 0);
  Pair zl = {}, znk = {}, z;
  double i4[9] = {};
  check(peakmom_eval_tested_pair(corners(t).data(), corners(s).data(), k_.real(), k_.imag(), PEAKMOM_RWG,
                                 PEAKMOM_RWG, 1, 3, 3, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, ops,
                                 order_, l ? zl.data() : nullptr, nullptr, nullptr, nk ? znk.data() : nullptr,
                                 nullptr, nk ? i4 : nullptr));
  for (int e = 0; e < 9; e++) z[e] = alpha_ * zl[e] + (1 - alpha_) * (znk[e] + 0.5 * i4[e]);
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
    a.fill(rows, cols, out, this);
  }
  Pair pair(int t, int s) const {
    const std::uint64_t key = std::uint64_t(t) << 32 | std::uint64_t(s);
    Shard& q = shards[key * 0x9E3779B97F4A7C15u >> 54];
    {
      const std::lock_guard<std::mutex> lock(q.mutex);
      const auto it = q.pairs.find(key);
      if (it != q.pairs.end()) return it->second;
      if (stored < kMost * std::int64_t(a.m_.t.size() / 3)) {
        const Pair p = a.pair(t, s);
        q.pairs.emplace(key, p);
        stored++;
        mem::account(kBytes);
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
  fill(rows, cols, out, nullptr);
}

// A pair that far_lanes leaves.  The memory has only pairs with a common vertex: the others are cheap.  (alg:nearpairs)
RwgKernel::Pair RwgKernel::near_pair(int t, int s, const Memory* memory) const {
  if (!common_vertex(t, s)) return pair(t, s);
  if (alpha_ == 1 && t > s) {  // z^L(t, s) = z^L(s, t)^T: 1 call for both
    const Pair p = near_pair(s, t, memory);
    return {p[0], p[3], p[6], p[1], p[4], p[7], p[2], p[5], p[8]};
  }
  return memory ? memory->pair(t, s) : pair(t, s);
}

// kLanes source triangles at a time: far pairs together, 1 PEAKMOM call for each other pair.  (alg:farpairs)
void RwgKernel::fill(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out, const Memory* memory) const {
  const Uses ur = triangle_uses(half_, rows), uc = triangle_uses(half_, cols);
  const int nr = int(ur.size()), nc = int(uc.size());
  const auto geometry = [&](int t) { return test_tri(corners(t).data()); };
  std::vector<TestTri> test;
  for (const auto& u : ur) test.push_back(geometry(u.first));
  const bool simd = order_ == 0 && k_.imag() == 0 && k_.real() > 1e-150;  // 1 / k^2 must be finite
  std::vector<Pair> z(kLanes * std::size_t(nr));  // [kLanes r + i]: test triangle r, lane i
  for (int j = 0; j < out.cols(); j++) std::fill_n(out.col(j), out.rows(), cplx(0));
  for (int first = 0; first < nc; first += kLanes) {
    const int n = std::min(kLanes, nc - first);
    SourceTris src;  // the last triangle fills the free lanes
    for (int i = 0; i < kLanes; i++) set_lane(src, i, geometry(uc[first + std::min(i, n - 1)].first));
    for (int r = 0; r < nr; r++) {
      Pair* zr = &z[kLanes * std::size_t(r)];
      const auto done = simd ? far_lanes(test[r], src, n, k_.real(), alpha_, zr) : std::array<bool, kLanes>{};
      for (int i = 0; i < n; i++)
        if (!done[i]) zr[i] = near_pair(ur[r].first, uc[first + i].first, memory);
    }
    // Signed scatter, source triangle first: the order of the 4 terms of an entry does not depend on the block.
    for (int i = 0; i < n; i++)
      for (int r = 0; r < nr; r++)
        for (const Use& b : uc[first + i].second)
          for (const Use& a : ur[r].second)
            out(a.pos, b.pos) += a.sign * b.sign * z[kLanes * std::size_t(r) + i][a.loc + 3 * b.loc];
  }
}

// int_S f_n . u exp(i k d.r) dS, or with n x f_n in place of f_n (rot).
std::vector<cplx> RwgKernel::moments(const std::array<double, 3>& u, const std::array<double, 3>& d, bool rot) const {
  std::vector<cplx> out(size());
  for (std::size_t q = 0; q < half_.size(); q++) {
    const int loc = half_[q] % 3;
    const auto v = corners(half_[q] / 3);
    double e1[3], e2[3], n[3];
    for (int c = 0; c < 3; c++) e1[c] = v[3 + c] - v[c], e2[c] = v[6 + c] - v[c];
    for (int c = 0; c < 3; c++) n[c] = e1[(c + 1) % 3] * e2[(c + 2) % 3] - e1[(c + 2) % 3] * e2[(c + 1) % 3];
    const double a2 = std::hypot(n[0], n[1], n[2]);
    const double *p = &v[3 * ((loc + 1) % 3)], *r = &v[3 * ((loc + 2) % 3)];
    const double len = std::hypot(p[0] - r[0], p[1] - r[1], p[2] - r[2]);
    cplx mom[3];
    check(peakmom_eval_pw_moments(v.data(), k_.real(), k_.imag(), 1, 1, d.data(), 0, mom));
    for (int j = 0; j < 3; j++) {
      double f[3];
      for (int c = 0; c < 3; c++) f[c] = len / a2 * (v[3 * j + c] - v[3 * loc + c]);
      double s = 0;
      for (int c = 0; c < 3; c++) {
        const double g = rot ? (n[(c + 1) % 3] * f[(c + 2) % 3] - n[(c + 2) % 3] * f[(c + 1) % 3]) / a2 : f[c];
        s += g * u[c];
      }
      out[q / 2] += (q % 2 ? -1.0 : 1.0) * s * mom[j];
    }
  }
  return out;
}

Mat RwgKernel::plane_wave(const std::array<double, 3>& pol, const std::array<double, 3>& dir) const {
  // EFIE: <f, E> / zeta.  MFIE: <f, n x H> = -<n x f, zeta H> / zeta, zeta H = dir x E.  (eq:planewave)
  constexpr double zeta = 376.730313668;
  const std::array<double, 3> h = {dir[1] * pol[2] - dir[2] * pol[1], dir[2] * pol[0] - dir[0] * pol[2],
                                   dir[0] * pol[1] - dir[1] * pol[0]};
  const auto e = moments(pol, dir, false), m = moments(h, dir, true);
  Mat b(size(), 1);
  for (int i = 0; i < size(); i++) b(i, 0) = (alpha_ * e[i] - (1 - alpha_) * m[i]) / zeta;
  return b;
}

cplx RwgKernel::far_moment(const Mat& x, const std::array<double, 3>& pol, const std::array<double, 3>& dir) const {
  const auto f = moments(pol, {-dir[0], -dir[1], -dir[2]}, false);
  cplx s = 0;
  for (int i = 0; i < size(); i++) s += x(i, 0) * f[i];
  return s;
}

}  // namespace ph2
