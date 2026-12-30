// Synthetic Nystrom matrices on point clouds, for tests and scaling runs.
#pragma once
#include <array>
#include <vector>

#include "kernel.hpp"

namespace ph2 {

struct PointCloud {
  std::vector<double> x, n;  // 3 x size: points, unit normals
  double w = 1;              // quadrature weight
};
PointCloud ellipsoid(int n, std::array<double, 3> semi_axes);  // Fibonacci lattice
PointCloud two_plates(int n, double gap);                      // unit plates at z = 0 and z = gap

// Second kind: A_ii = 1/2, A_ij = w (dG/dn_j - i k G): complex, non-symmetric if the axes differ.  (eq:second)
// First kind: A_ij = w G, A_ii = w / (4 pi 0.3 h): ill-conditioned.  (eq:first)
class PointKernel : public Kernel {
 public:
  PointKernel(PointCloud c, double k, bool first_kind = false);
  int size() const override { return int(c_.x.size() / 3); }
  std::vector<double> points() const override { return c_.x; }
  void block(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out) const override;

 private:
  PointCloud c_;
  double k_;
  bool first_;
  double diag_;
};

}  // namespace ph2
