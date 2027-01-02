// Work on 1 pivot box at its home: basis extension, LU with a pivot guard, generators.  No MPI, no tree.
// The work is in double for each precision T of the record.  (sec:single)
#pragma once
#include "dense.hpp"

namespace ph2 {

struct Split {  // orthonormal basis of a box: skeleton part s = U, redundant part r = U_perp  (eq:split)
  Mat s, r;
  int added = 0;     // columns of s that hold the fill
  void move(int n);  // the first n columns of r go to s
};
// Complement of the basis u, sorted by fill energy; the directions above tau^2 go to the skeleton.
// fill: Gram of the fill of the box, empty without fill.  (sec:extension)
Split extend(Mat u, const Gram& fill, double tau);

// Factors of box B: n active, k skeleton, r = n - k redundant unknowns; P A_RR = L_R U_R, A_RR = U_perp^* A_BB V_perp.
// L_R, U_R and P have no copy of their own: they are in T^r and T^c.  (eq:records, eq:panels)
template <Precision T>
struct Pivot {
  Matrix<T> tr;          // r x n: T^r = L_R^-1 P U_perp^*
  Matrix<T> us;          // n x k: U, skeleton basis of the rows
  Matrix<T> gs;          // k x r: G_SB = U^* A_BB T^c
  Matrix<T> tc;          // n x r: T^c = V_perp U_R^-1
  Matrix<T> vs;          // n x k: V, skeleton basis of the columns
  Matrix<T> hs;          // r x k: H_BS = T^r A_BB V
  int added = 0;         // directions added for the fill, both sides
  bool weak = false;     // weak directions of A_RR are in the skeleton
  double ratio = 1;      // smallest pivot of A_RR, relative; 1 without a redundant part  (eq:guard)
};
// Unitary change of box B, LU of A_RR, generators.  a: finite A_BB in, Schur complement of A_SS out.
// scale: s of the matrix; guard: smallest permitted ratio.  (alg:pivot)
template <Precision T = double> Pivot<T> eliminate_box(Mat& a, Split u, Split v, double scale, double guard);

}  // namespace ph2
