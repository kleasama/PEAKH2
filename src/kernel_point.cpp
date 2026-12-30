#include "kernel_point.hpp"

#include <cmath>
#include <numbers>
#include <utility>

namespace ph2 {
using std::numbers::pi;

PointCloud ellipsoid(int n, std::array<double, 3> s) {
  PointCloud c;
  c.x.resize(3 * std::size_t(n));
  c.n.resize(3 * std::size_t(n));
  c.w = 4 * pi / n;
  const double ga = pi * (3 - std::sqrt(5.0));
  for (int i = 0; i < n; i++) {
    const double z = 1 - (2 * i + 1.0) / n, r = std::sqrt(1 - z * z);
    const double u[3] = {r * std::cos(ga * i), r * std::sin(ga * i), z};
    double q = 0;
    for (int a = 0; a < 3; a++) q += u[a] * u[a] / (s[a] * s[a]);
    for (int a = 0; a < 3; a++) {
      c.x[3 * std::size_t(i) + a] = s[a] * u[a];
      c.n[3 * std::size_t(i) + a] = u[a] / (s[a] * std::sqrt(q));
    }
  }
  return c;
}

PointCloud two_plates(int n, double gap) {
  const int m = int(std::lround(std::sqrt(n / 2.0)));
  PointCloud c;
  c.w = 1.0 / (double(m) * m);
  for (int s = 0; s < 2; s++)
    for (int i = 0; i < m * m; i++) {
      c.x.insert(c.x.end(), {(i % m + 0.5) / m, (i / m + 0.5) / m, s * gap});
      c.n.insert(c.n.end(), {0.0, 0.0, s ? 1.0 : -1.0});
    }
  return c;
}

PointKernel::PointKernel(PointCloud c, double k, bool first_kind) : c_(std::move(c)), k_(k), first_(first_kind) {
  diag_ = first_ ? c_.w / (4 * pi * 0.3 * std::sqrt(c_.w)) : 0.5;
}

void PointKernel::block(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out) const {
  for (std::size_t b = 0; b < cols.size(); b++) {
    const double *y = &c_.x[3 * std::size_t(cols[b])], *n = &c_.n[3 * std::size_t(cols[b])];
    cplx* o = out.col(int(b));
    for (std::size_t a = 0; a < rows.size(); a++) {
      if (rows[a] == cols[b]) {
        o[a] = diag_;
        continue;
      }
      const double* x = &c_.x[3 * std::size_t(rows[a])];
      const double d[3] = {y[0] - x[0], y[1] - x[1], y[2] - x[2]};
      const double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      const cplx g = std::polar(c_.w / (4 * pi * r), k_ * r);
      const double dn = (d[0] * n[0] + d[1] * n[1] + d[2] * n[2]) / r;
      o[a] = first_ ? g : g * (cplx(-1 / r, k_) * dn - cplx(0, k_));
    }
  }
}

}  // namespace ph2
