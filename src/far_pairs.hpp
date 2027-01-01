#pragma once
// Far RWG triangle pairs with real k: 1 test triangle against kLanes source triangles.  (alg:farpairs)
// Also the pairs with the roles exchanged ("back"): the values of g and grad g are the same.
#include <array>
#include <complex>
#include <experimental/simd>

namespace ph2 {

constexpr int kLanes = 8;
using Lanes = std::experimental::fixed_size_simd<double, kLanes>;

struct Triangle {
  double c[3], n[3], p[3][3], len[3];  // centroid, unit normal, vertices - c, length of the edge opposite each vertex
  double diam, rad;                    // longest edge, largest |p|
};
struct Triangles {  // 1 source triangle for each lane
  Lanes c[3], n[3], p[3][3], len[3], diam, rad;
};
using Pair = std::array<std::complex<double>, 9>;  // [a + 3 b]: functions a, b of a test and a source triangle
struct Both {
  Pair there, back;  // of (t, s); of (s, t): b of s is the test function, entry [b + 3 a]
};
Triangle triangle(const double* v);  // 3 x 3 vertices; not finite or without area: c is NaN, so far_rule gives 0
void set_lane(Triangles& s, int lane, const Triangle& t);
// The far pairs of the lanes 0 to n - 1, each with its own rule: z[i].there[a + 3 b] =
// alpha <f_a, L f_b> + (1 - alpha) <n x f_a, K f_b>, k > 0; with `back` also z[i].back, without a change of the bits
// of `there`.  Returns the lanes that are done; PEAKMOM does the others.
std::array<bool, kLanes> far_pairs(const Triangle& t, const Triangles& s, int n, double k, double alpha, bool back,
                                   Both* z);

// The parts of far_pairs, for the tests.
// Points for each triangle and pair (7, 12 or 16); 0: PEAKMOM must do this pair.  (tab:farrule)
std::array<int, kLanes> far_rule(const Triangle& t, const Triangles& s, double k);
bool wide_lanes();  // 4 or more doubles in 1 register; else the rules 12 and 16 are slower than PEAKMOM and not in use
struct FarBlock {
  Lanes re[9], im[9];
};
// The blocks of all lanes with 1 rule; back: null or [b + 3 a].  A lane does not change the others.
void far_block(const Triangle& t, const Triangles& s, double k, double alpha, int points, FarBlock& out,
               FarBlock* back = nullptr);

}  // namespace ph2
