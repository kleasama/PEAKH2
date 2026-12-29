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
struct Use {  // of a triangle: position in the DoF list, local index, sign
  int pos, loc;
  double sign;
};
}  // namespace

RwgKernel::RwgKernel(Mesh m, cplx k, double alpha, int order)
    : m_(std::move(m)), k_(k), alpha_(alpha), order_(order) {
  const int nt = int(m_.t.size() / 3);
  tv_.resize(9 * std::size_t(nt));
  for (int t = 0; t < nt; t++)
    for (int a = 0; a < 3; a++)
      for (int c = 0; c < 3; c++) tv_[9 * std::size_t(t) + 3 * a + c] = m_.v[3 * std::size_t(m_.t[3 * std::size_t(t) + a]) + c];
  // The DoF of an interior edge: + on the first triangle, - on the second.
  std::map<std::pair<int, int>, Half> open;
  for (int t = 0; t < nt; t++)
    for (int a = 0; a < 3; a++) {
      const int u = m_.t[3 * std::size_t(t) + (a + 1) % 3], v = m_.t[3 * std::size_t(t) + (a + 2) % 3];
      const auto e = std::minmax(u, v);
      const auto it = open.find(e);
      if (it == open.end()) {
        open.emplace(e, Half{t, a, 1.0});
      } else {
        if (it->second.tri < 0) throw std::invalid_argument("RwgKernel: edge with more than 2 triangles");
        half_.push_back(it->second);
        half_.push_back({t, a, -1.0});
        it->second.tri = -1;
      }
    }
}

std::vector<double> RwgKernel::points() const {
  std::vector<double> x;
  x.reserve(3 * std::size_t(size()));
  for (int i = 0; i < size(); i++) {
    const Half& h = half_[2 * std::size_t(i)];
    const double* v = &tv_[9 * std::size_t(h.tri)];
    for (int c = 0; c < 3; c++) x.push_back(0.5 * (v[3 * ((h.loc + 1) % 3) + c] + v[3 * ((h.loc + 2) % 3) + c]));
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
  check(peakmom_eval_tested_pair(&tv_[9 * std::size_t(t)], &tv_[9 * std::size_t(s)], k_.real(), k_.imag(), PEAKMOM_RWG,
                                 PEAKMOM_RWG, 1, 3, 3, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, ops, order_,
                                 l ? zl.data() : nullptr, nullptr, nullptr, nk ? znk.data() : nullptr, nullptr,
                                 nk ? i4 : nullptr));
  for (int e = 0; e < 9; e++) z[e] = alpha_ * zl[e] + (1 - alpha_) * (znk[e] + 0.5 * i4[e]);
  return z;
}

// Keeps up to kMost pairs per triangle of the mesh (a regular mesh has 13).  The PEAKMOM call runs under the lock of its
// shard: a second thread that needs the pair waits for it.  (alg:nearpairs)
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
      if (stored < kMost * std::int64_t(a.tv_.size() / 9)) {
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

void RwgKernel::fill(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out, const Memory* memory) const {
  using Uses = std::vector<std::pair<int, std::vector<Use>>>;  // by triangle number
  const auto uses = [&](const std::vector<int>& d) {
    std::map<int, std::vector<Use>> u;
    for (std::size_t p = 0; p < d.size(); p++)
      for (int s = 0; s < 2; s++) {
        const Half& h = half_[2 * std::size_t(d[p]) + s];
        u[h.tri].push_back({int(p), h.loc, h.sign});
      }
    return Uses(u.begin(), u.end());
  };
  const Uses ur = uses(rows), uc = uses(cols);
  const int nr = int(ur.size()), nc = int(uc.size());
  for (int j = 0; j < out.cols(); j++) std::fill_n(out.col(j), out.rows(), cplx(0));
  const auto tri = [&](int t) { return &tv_[9 * std::size_t(t)]; };
  const bool use_far = order_ == 0 && k_.imag() == 0 && k_.real() > 1e-150;  // 1 / k^2 must be finite
  std::vector<TestTri> tr;
  for (const auto& u : ur) tr.push_back(test_tri(tri(u.first)));
  std::vector<Pair> z(kLanes * std::size_t(nr));
  // kLanes source triangles at a time: far pairs together, 1 PEAKMOM call for each other pair.  (alg:farpairs)
  for (int c0 = 0; c0 < nc; c0 += kLanes) {
    const int n = std::min(kLanes, nc - c0);
    SourceTris src;
    for (int i = 0; i < kLanes; i++) set_lane(src, i, test_tri(tri(uc[c0 + std::min(i, n - 1)].first)));
    for (int r = 0; r < nr; r++) {
      Pair* zr = &z[kLanes * std::size_t(r)];
      const auto points = use_far ? far_rule(tr[r], src, k_.real()) : std::array<int, kLanes>{};
      for (int q : {7, 12, 16}) {
        if (std::count(points.begin(), points.begin() + n, q) == 0) continue;
        FarBlock f;
        far_pairs(tr[r], src, k_.real(), alpha_, q, f);
        for (int i = 0; i < n; i++)
          if (points[i] == q)
            for (int e = 0; e < 9; e++) zr[i][e] = {f.re[e][i], f.im[e][i]};
      }
      for (int i = 0; i < n; i++) {
        if (points[i]) continue;
        const int t = ur[r].first, s = uc[c0 + i].first;
        const bool touch = common_vertex(t, s), swap = touch && alpha_ == 1 && t > s;  // z^L(t, s) = z^L(s, t)^T
        const Pair p = touch && memory ? memory->pair(swap ? s : t, swap ? t : s) : pair(swap ? s : t, swap ? t : s);
        for (int e = 0; e < 9; e++) zr[i][swap ? e / 3 + 3 * (e % 3) : e] = p[e];
      }
    }
    // Signed scatter, source triangle first: the order of the 4 terms of an entry does not depend on the block.
    for (int i = 0; i < n; i++)
      for (int r = 0; r < nr; r++)
        for (const Use& b : uc[c0 + i].second)
          for (const Use& a : ur[r].second)
            out(a.pos, b.pos) += a.sign * b.sign * z[kLanes * std::size_t(r) + i][a.loc + 3 * b.loc];
  }
}

// int_S f_n . u exp(i k d.r) dS, or with n x f_n in place of f_n (rot).
std::vector<cplx> RwgKernel::moments(const std::array<double, 3>& u, const std::array<double, 3>& d, bool rot) const {
  std::vector<cplx> out(size());
  for (std::size_t q = 0; q < half_.size(); q++) {
    const Half& h = half_[q];
    const double* v = &tv_[9 * std::size_t(h.tri)];
    double e1[3], e2[3], n[3];
    for (int c = 0; c < 3; c++) e1[c] = v[3 + c] - v[c], e2[c] = v[6 + c] - v[c];
    for (int c = 0; c < 3; c++) n[c] = e1[(c + 1) % 3] * e2[(c + 2) % 3] - e1[(c + 2) % 3] * e2[(c + 1) % 3];
    const double a2 = std::hypot(n[0], n[1], n[2]);
    const double *p = v + 3 * ((h.loc + 1) % 3), *r = v + 3 * ((h.loc + 2) % 3);
    const double len = std::hypot(p[0] - r[0], p[1] - r[1], p[2] - r[2]);
    cplx mom[3];
    check(peakmom_eval_pw_moments(v, k_.real(), k_.imag(), 1, 1, d.data(), 0, mom));
    for (int j = 0; j < 3; j++) {
      double f[3];
      for (int c = 0; c < 3; c++) f[c] = len / a2 * (v[3 * j + c] - v[3 * h.loc + c]);
      double s = 0;
      for (int c = 0; c < 3; c++) {
        const double g = rot ? (n[(c + 1) % 3] * f[(c + 2) % 3] - n[(c + 2) % 3] * f[(c + 1) % 3]) / a2 : f[c];
        s += g * u[c];
      }
      out[q / 2] += h.sign * s * mom[j];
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
