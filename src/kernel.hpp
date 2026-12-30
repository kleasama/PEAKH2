// Matrix entry providers.  Any process and any thread can compute any entry.
#pragma once
#include <array>
#include <memory>
#include <vector>

#include "dense.hpp"

namespace ph2 {

class Kernel {
 public:
  virtual ~Kernel() = default;
  virtual int size() const = 0;
  virtual std::vector<double> points() const = 0;  // 3 x size, one point per DoF
  // out(a, b) = A(rows[a], cols[b]); DoF numbers.  Must be reentrant.
  virtual void block(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out) const = 0;
  // The same entries, bit for bit, with a memory for costly integrals; null: no such kernel.  *this must outlive it.
  virtual std::unique_ptr<Kernel> with_memory() const { return nullptr; }
};

// Synthetic Nystrom matrices on an ellipsoid (Fibonacci lattice) with semi-axes s.
// Second kind: A_ii = 1/2, A_ij = w (dG/dn_j - i k G): complex, non-symmetric if the axes differ.  (eq:second)
// First kind: A_ij = w G, A_ii = w / (4 pi 0.3 h): ill-conditioned.  (eq:first)
struct PointCloud {
  std::vector<double> x, n;  // 3 x size: points, unit normals
  double w = 1;              // quadrature weight
};
PointCloud ellipsoid(int n, std::array<double, 3> s);
PointCloud two_plates(int n, double gap);  // unit plates at z = 0 and z = gap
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

struct Mesh {
  std::vector<double> v;  // 3 x vertices, in m; neighbour triangles share them
  std::vector<int> t;     // 3 x triangles, outward normal by the right-hand rule
};
Mesh icosphere(int divisions, std::array<double, 3> semi_axes);  // 20 divisions^2 triangles
Mesh plate(int nx, int ny, double lx, double ly);                // z = 0, normal +z
Mesh box(int divisions);                                         // unit cube, 12 divisions^2 triangles

#ifdef PEAKH2_WITH_PEAKMOM
// PEC surface integral equation on RWG functions, entries from PEAKMOM.  zeta: wave impedance.
// alpha 1: EFIE / zeta; 0: MFIE; between: CFIE / zeta = alpha EFIE / zeta + (1 - alpha) MFIE.  (eq:system, eq:entry)
// order 0: PEAKMOM default orders, for real k > 0 with far pairs in blocks (alg:farpairs).
// Another order: PEAKMOM only, with this order.
// final: with_memory() cannot see another block().
class RwgKernel final : public Kernel {
 public:
  RwgKernel(Mesh m, cplx k, double alpha, int order = 0);
  int size() const override { return int(half_.size()); }
  std::vector<double> points() const override;
  void block(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out) const override;
  std::unique_ptr<Kernel> with_memory() const override;  // keeps the pairs with a common vertex (alg:nearpairs)
  // Tested plane wave E = pol exp(i k dir.r) with the same combination (n x 1).
  Mat plane_wave(const std::array<double, 3>& pol, const std::array<double, 3>& dir) const;
  // Far-field moment sum_n x_n int f_n . pol exp(-i k dir.r) dS.  (eq:farmoment)
  cplx far_moment(const Mat& x, const std::array<double, 3>& pol, const std::array<double, 3>& dir) const;

 private:
  using Pair = std::array<cplx, 9>;  // [a + 3 b]: local functions a, b of a test and a source triangle
  using Moments = std::vector<std::array<cplx, 3>>;
  struct Memory;
  std::array<std::array<double, 3>, 3> corners(int t) const;
  bool common_vertex(int t, int s) const;
  Pair pair(int t, int s) const;  // 1 PEAKMOM call; MFIE, 2 triangles in 1 plane: 0, no call
  Pair near_pair(int t, int s, const Memory* memory) const;
  void fill(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out, const Memory* memory) const;
  Moments moments(const std::array<double, 3>& d) const;  // 1 PEAKMOM call for each triangle of a DoF
  cplx tested(int i, const Moments& mom, const std::array<double, 3>& u, bool rot) const;
  Mesh m_;
  cplx k_;
  double alpha_;
  int order_;
  std::vector<std::array<int, 2>> half_;  // DoF, + and -: 3 x triangle + local index of the vertex opposite the edge
};
#endif

}  // namespace ph2
