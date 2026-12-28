#include <peakmom.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <utility>

#include "kernel.hpp"

namespace ph2 {

namespace {
void check(int st) {
  if (st != PEAKMOM_OK) throw std::runtime_error("peakmom: status " + std::to_string(st));
}
// Unique triangles of a DoF list: each triangle with its (position, local index, sign) uses.
struct Use {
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

void RwgKernel::block(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out) const {
  const auto uses = [&](const std::vector<int>& d) {
    std::vector<std::pair<int, Use>> u;
    for (std::size_t p = 0; p < d.size(); p++)
      for (int s = 0; s < 2; s++) {
        const Half& h = half_[2 * std::size_t(d[p]) + s];
        u.push_back({h.tri, {int(p), h.loc, h.sign}});
      }
    std::sort(u.begin(), u.end(), [](const auto& a, const auto& b) {
      return a.first != b.first ? a.first < b.first : a.second.pos < b.second.pos;
    });
    return u;
  };
  const auto ur = uses(rows), uc = uses(cols);
  for (int j = 0; j < out.cols(); j++) std::fill_n(out.col(j), out.rows(), cplx(0));
  const bool l = alpha_ != 0, nk = alpha_ != 1;
  const int ops = (l ? PEAKMOM_OP_L : 0) | (nk ? PEAKMOM_OP_NK : 0);
  // 1 call per triangle pair, then a signed scatter.  (eq:entry)
  for (std::size_t c0 = 0, c1; c0 < uc.size(); c0 = c1) {
    for (c1 = c0; c1 < uc.size() && uc[c1].first == uc[c0].first; c1++) {}
    for (std::size_t r0 = 0, r1; r0 < ur.size(); r0 = r1) {
      for (r1 = r0; r1 < ur.size() && ur[r1].first == ur[r0].first; r1++) {}
      cplx zl[9] = {}, znk[9] = {};
      double i4[9] = {};
      check(peakmom_eval_tested_pair(&tv_[9 * std::size_t(ur[r0].first)], &tv_[9 * std::size_t(uc[c0].first)],
                                     k_.real(), k_.imag(), PEAKMOM_RWG, PEAKMOM_RWG, 1, 3, 3, nullptr, nullptr,
                                     nullptr, nullptr, nullptr, nullptr, ops, order_, l ? zl : nullptr, nullptr,
                                     nullptr, nk ? znk : nullptr, nullptr, nk ? i4 : nullptr));
      for (std::size_t c = c0; c < c1; c++)
        for (std::size_t r = r0; r < r1; r++) {
          const Use &a = ur[r].second, &b = uc[c].second;
          const int e = a.loc + 3 * b.loc;
          out(a.pos, b.pos) += a.sign * b.sign * (alpha_ * zl[e] + (1 - alpha_) * (znk[e] + 0.5 * i4[e]));
        }
    }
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
