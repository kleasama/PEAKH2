#pragma once
// Far RWG triangle pairs with real k: 1 test triangle against kLanes source triangles.  (alg:farpairs)
#include <array>
#include <complex>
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
TestTri test_tri(const double* v);  // 3 x 3 vertices; not finite or without area: c is NaN, so far_rule gives 0
void set_lane(SourceTris& s, int lane, const TestTri& t);

// Points for each triangle and pair (7, 12 or 16); 0: PEAKMOM must do this pair.  (tab:farrule)
std::array<int, kLanes> far_rule(const TestTri& t, const SourceTris& s, double k);
bool wide_lanes();  // 4 or more doubles in 1 register; else the rules 12 and 16 are slower than PEAKMOM and not in use

// Block [a + 3 b] of alpha <f_a, L f_b> + (1 - alpha) <n x f_a, K f_b>, k > 0.  A lane does not change the others.
struct FarBlock {
  Lanes re[9], im[9];
};
void far_pairs(const TestTri& t, const SourceTris& s, double k, double alpha, int points, FarBlock& z);
// The far pairs of the lanes 0 to n - 1, each with its rule: z[i] = block of lane i.  Returns the lanes that are done.
std::array<bool, kLanes> far_lanes(const TestTri& t, const SourceTris& s, int n, double k, double alpha,
                                   std::array<std::complex<double>, 9>* z);

}  // namespace ph2
