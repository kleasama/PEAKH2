// Far field of a PEC sphere: Mie series, and the relative error of a solution.
#pragma once
#include <array>
#include <cmath>
#include <numbers>
#include <utility>

#include "kernel.hpp"

#ifdef PEAKH2_WITH_PEAKMOM
namespace bench {
using ph2::cplx;

// Far-field amplitudes {S1, S2}(cos t) of a PEC sphere with size parameter z, time factor exp(-i w t).
// a_n = psi_n'/xi_n', b_n = psi_n/xi_n;  psi_n = z j_n, xi_n = z h_n^(1) (Bohren, Huffman: m -> infinity).
inline std::array<cplx, 2> mie(double z, double c) {
  const auto psi = [&](int n) { return z * std::sph_bessel(n, z); };
  const auto xi = [&](int n) { return cplx(psi(n), z * std::sph_neumann(n, z)); };
  cplx s1 = 0, s2 = 0;
  double p0 = 0, p1 = 1;  // pi_(n-1), pi_n
  for (int n = 1; n < z + 15; n++) {
    const cplx a = (psi(n - 1) - n / z * psi(n)) / (xi(n - 1) - n / z * xi(n)), b = psi(n) / xi(n);
    const double t = n * c * p1 - (n + 1) * p0, w = (2 * n + 1.0) / (n * (n + 1.0));
    s1 += w * (a * p1 + b * t);
    s2 += w * (a * t + b * p1);
    p0 = std::exchange(p1, ((2 * n + 1) * c * p1 - (n + 1) * p0) / n);
  }
  return {s1, s2};
}

// Relative error of the complex far field on the 2 principal cuts, 13 angles each.
// a: unit sphere, wave number k > 0; x: solution in DoF order for the plane wave E = x exp(i k z).
inline double mie_error(const ph2::RwgKernel& a, const ph2::Mat& x, double k) {
  const cplx f(0, k * 376.730313668 / (4 * std::numbers::pi));  // i k eta / (4 pi)
  double e = 0, s = 0;
  for (int i = 0; i <= 12; i++) {
    const double t = std::numbers::pi * i / 12, ct = std::cos(t), st = std::sin(t);
    const auto [s1, s2] = mie(k, ct);
    const cplx et = cplx(0, 1 / k) * s2, ep = cplx(0, -1 / k) * s1;  // E_theta at phi = 0, E_phi at phi = 90 deg
    e += std::norm(f * a.far_moment(x, {ct, 0, -st}, {st, 0, ct}) - et);
    e += std::norm(f * a.far_moment(x, {-1, 0, 0}, {0, st, ct}) - ep);
    s += std::norm(et) + std::norm(ep);
  }
  return std::sqrt(e / s);
}
}  // namespace bench
#endif
