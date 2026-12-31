// Work on 1 pivot box at its home: basis extension, guarded LU, generators.  No MPI, no tree, no shared data.
#pragma once
#include "dense.hpp"

namespace ph2 {

struct Split {  // orthonormal basis of a box: skeleton part s = U, redundant part r = U_perp  (eq:split)
  Mat s, r;
  int added = 0;     // columns of s that hold the fill
  void move(int n);  // the first n columns of r go to s
};
// Complement of the basis u, sorted by fill energy; the directions above tau^2 go to the skeleton.
// gram: fill Gram of the box, empty without fill.  (sec:extension)
Split extend(Mat u, const Mat& gram, double tau);

// Factors of box B: n active, k skeleton, r = n - k redundant unknowns; P A_RR = L_R U_R, A_RR = U_perp^* A_BB V_perp.
// L_R, U_R and P have no copy of their own: they are in T^r and T^c.  (eq:records, eq:panels)
struct Pivot {
  Mat tr;                // r x n: T^r = L_R^-1 P U_perp^*
  Mat us;                // n x k: U, skeleton basis of the rows
  Mat gs;                // k x r: G_SB = U^* A_BB T^c
  Mat tc;                // n x r: T^c = V_perp U_R^-1
  Mat vs;                // n x k: V, skeleton basis of the columns
  Mat hs;                // r x k: H_BS = T^r A_BB V
  int added = 0;         // directions added for the fill, both sides
  bool guarded = false;  // weak directions of A_RR are in the skeleton
  double ratio = 1;      // smallest pivot of A_RR, relative; 1 without a redundant part  (eq:guard)
};
// Unitary change of box B, LU of A_RR, generators.  a: finite A_BB in, Schur complement of A_SS out.
// scale: s of the matrix; guard: smallest permitted ratio.  (alg:pivot)
Pivot eliminate_box(Mat& a, Split u, Split v, double scale, double guard);

}  // namespace ph2
