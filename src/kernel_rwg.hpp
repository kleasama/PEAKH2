// RWG functions on a triangle mesh.  The library has this kernel only with PEAKH2_PEAKMOM=ON.
#pragma once
#include <array>
#include <memory>
#include <vector>

#include "kernel.hpp"
#include "mesh.hpp"

namespace ph2 {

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

}  // namespace ph2
