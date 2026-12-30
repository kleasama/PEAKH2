// Work on 1 pivot box at its home: basis extension, guarded LU, generators.  No MPI, no tree, no shared data.
#pragma once
#include "dense.hpp"

namespace ph2 {

constexpr int kSplit = 64;  // a box with more rows than this is split into parallel tasks

struct Split {  // orthonormal basis of a box: skeleton part s = U, redundant part r = U_perp  (eq:split)
  Mat s, r;
  int added = 0;     // columns of s that hold the fill
  void move(int n);  // the first n columns of r go to s
};
// Complement of the basis u, sorted by fill energy; the directions above tau^2 go to the skeleton.
// gram: fill Gram of the box, empty without fill.  (sec:extension)
Split extend(Mat u, const Mat& gram, double tau);

struct Pivot {  // factors of 1 box  (eq:records)
  Mat tr, us, gs, tc, vs, hs;
  int added = 0;         // directions added for the fill, both sides
  bool guarded = false;  // weak directions of A_RR are in the skeleton
  double ratio = 1;      // smallest pivot of A_RR, relative; 1 without a redundant part  (eq:guard)
};
// Unitary change of box B, LU of A_RR, generators.  a: finite A_BB in, Schur complement of A_SS out.
// scale: s of the matrix; guard: smallest permitted ratio.  (alg:pivot)
Pivot eliminate_box(Mat& a, Split u, Split v, double scale, double guard);

}  // namespace ph2
