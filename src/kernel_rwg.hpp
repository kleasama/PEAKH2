// RWG functions on a triangle mesh.  The library has this kernel only with PEAKH2_PEAKMOM=ON.
// Limits of PEAKMOM that no check finds:
// - Triangles that overlap or cross: wrong entries.
// - A vertex inside the face of another triangle (a corner or an edge on a plate): errors of up to 5e-3 in the 3 x 3
//   block of this pair.  Inside an edge (cells of 2 sizes with a common line) it is legal.
// - A thread with a stack below 1 MB (OMP_STACKSIZE): the process can end without a message.
#pragma once
#include <array>
#include <memory>
#include <vector>

#include "far_pairs.hpp"
#include "kernel.hpp"
#include "mesh.hpp"

namespace ph2 {

// Edge between 2 triangles of a mesh.
struct Edge {
  int a, b;         // vertices, in the order of the triangle plus
  int plus, minus;  // triangles, plus has the lower number.  A current > 0 flows from plus to minus.
};

constexpr double kZeta0 = 376.730313668;  // wave impedance of vacuum (ohm)

// PEC surface integral equation on RWG functions, entries from PEAKMOM.  zeta: wave impedance.
// alpha 1: EFIE / zeta; 0: MFIE; between: CFIE / zeta = alpha EFIE / zeta + (1 - alpha) MFIE.  (eq:system, eq:entry)
// order 0: PEAKMOM default orders, for real k > 0 with far pairs in blocks (alg:farpairs).
// Another order: PEAKMOM only, with this order; -1: its fast preset.
// final: with_memory() cannot see another block().
class RwgKernel final : public Kernel {
 public:
  // Mesh: 1 number for each point: 2 vertices nearer than 1e-6 of the shortest edge are an error; edges of at most
  // 1 wavelength, with 1 or 2 triangles.  For alpha < 1 also: closed, all normals into the region of the field
  // (outwards; inwards for a cavity).  Im k >= 0, above 0 for loss.  k = 0: only for alpha 0.  order: -1 to 32.  Else
  // std::invalid_argument; for a mesh with the numbers of triangles or vertices.
  RwgKernel(Mesh m, cplx k, double alpha, int order = 0);
  int size() const override { return int(half_.size()); }
  std::vector<double> points() const override;
  // DoFs in ascending order of the triangle minus, then of its vertex opposite the edge.  (eq:rwg)
  Edge edge(int dof) const;
  void block(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out) const override;
  void both(const Request& there, const Request& back) const override;  // 1 set of integrals for (T, T') and (T', T)
  std::unique_ptr<Kernel> with_memory() const override;  // keeps the pairs with a common vertex (alg:nearpairs)
  // Tested plane wave E = pol exp(i k dir.r) with the same combination; unit vector dir, pol normal to it.  The source
  // is outside: an error for alpha < 1 and a body with inward normals.  dofs: only these rows.  (eq:planewave)
  Mat plane_wave(const std::array<double, 3>& pol, const std::array<double, 3>& dir) const;
  Mat plane_wave(const std::array<double, 3>& pol, const std::array<double, 3>& dir,
                 const std::vector<int>& dofs) const;
  // Component F.pol of the field E = F exp(i k r) / r of the current x (1 column) far away in the direction dir.
  // Radar cross section: 4 pi |F|^2 for a plane wave of 1 V/m.  dofs: x has only these rows, and the sum over the
  // processes is the field.  (eq:farmoment, eq:rcs)
  cplx far_field(const Mat& x, const std::array<double, 3>& pol, const std::array<double, 3>& dir) const;
  cplx far_field(const Mat& x, const std::array<double, 3>& pol, const std::array<double, 3>& dir,
                 const std::vector<int>& dofs) const;

 private:
  struct Memory;
  struct Moments;
  bool common_vertex(int t, int s) const;
  // 1 PEAKMOM call, more for a vertex inside an edge of the other triangle; MFIE, 2 triangles in 1 plane: 0, no call.
  Both pair(int t, int s) const;
  Both near_pair(int t, int s, const Memory* memory) const;
  void fill(const Request& there, const Request& back, const Memory* memory) const;
  Moments moments(const std::array<double, 3>& d, const std::vector<int>& dofs) const;
  cplx tested(int i, const Moments& mom, const std::array<double, 3>& u, bool rot) const;
  Mesh m_;
  cplx k_;
  double alpha_;
  int order_;
  std::vector<std::array<int, 2>> half_;  // DoF, + and -: 3 x triangle + local index of the vertex opposite the edge
  int inward_ = -1;                       // first triangle of a body with inward normals (alpha < 1); -1: none
};

}  // namespace ph2
