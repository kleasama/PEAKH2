#pragma once
// Far RWG triangle pairs with real k: 1 test triangle against kLanes source triangles.  (alg:farpairs)
#include <array>
#include <experimental/simd>

namespace ph2 {

constexpr int kLanes = 8;
using Lanes = std::experimental::fixed_size_simd<double, kLanes>;

struct TestTri {
  double c[3], n[3], p[3][3], len[3];  // centroid, unit normal, vertices - c, length of the edge opposite each vertex
  double diam, rad;                    // longest edge, largest |p|
};
struct SourceTris {
  Lanes c[3], p[3][3], len[3], diam, rad;
};
TestTri test_tri(const double* v);  // 3 x 3 vertices
void set_lane(SourceTris& s, int lane, const TestTri& t);

// Points for each triangle and pair (7, 12 or 16); 0: PEAKMOM must do this pair.  (tab:farrule)
std::array<int, kLanes> far_rule(const TestTri& t, const SourceTris& s, double k);

// Block [a + 3 b] of alpha <f_a, L f_b> + (1 - alpha) <n x f_a, K f_b>, k > 0.  A lane does not change the others.
struct FarBlock {
  Lanes re[9], im[9];
};
void far_pairs(const TestTri& t, const SourceTris& s, double k, double alpha, int points, FarBlock& z);

}  // namespace ph2
