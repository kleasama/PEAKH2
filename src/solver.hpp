// Facade: build, factor, solve.
#pragma once
#include <memory>
#include <utility>

#include "rss.hpp"

namespace ph2 {

// The part of a vector on this process, 1 column for each right-hand side.  Row i belongs to DoF Solver::dofs()[i].
// Only for the solver that gave dofs() or scatter(): the points, the options and P set the rows and their order.
// A full vector is no Local: solve(full) and solve({full}) do not compile.  In double for each solver.
struct Local {
  Local() = default;
  explicit Local(Mat v) : m(std::move(v)) {}
  Mat m;
};

// T: precision of the blocks, the factors and the work on vectors.  Entries of the kernel, vectors of the user, Grams
// and pivot boxes are in double.  Solver<float>: about half of the memory; eps 3e-5 or more.  (sec:single)
// Solver s(a, opt) is a Solver<double>; a member or a parameter needs the type Solver<> or Solver<float>.
template <Precision T = double>
class Solver {
 public:
  // All processes call each function, with equal options, points and entries (no check of the entries).  The kernel
  // must live as long as the solver; the solver must end before MPI_Finalize.  Errors: tab:errors.  The constructor
  // sets OpenBLAS to 1 thread.
  Solver(const Kernel& a, const Options& opt, MPI_Comm comm = MPI_COMM_WORLD);
  Solver(Kernel&&, const Options&, MPI_Comm = MPI_COMM_WORLD) = delete;
  Solver(const Solver&) = delete;
  Solver& operator=(const Solver&) = delete;
  void build();    // H2 build and recompression; sets the counters of Stats to 0
  void factor();   // RS-S LU
  Local solve(const Local& b) const;
  Local apply(const Local& x) const;  // H2 product; after factor() only with keep_h2
  std::vector<int> dofs() const;      // DoF number of each local row; no messages
  // For small problems: the full vector in DoF order on all processes.
  Local scatter(const Mat& full) const;
  Mat gather(const Local& x) const;
  // |(A x - b)_I| / (|b| sqrt(m / N)) with a bit-reversed sample I of m <= `count` rows of the true matrix: the largest
  // value of the columns.  0 if the residual is 0, infinity if only b is 0.  The last digits depend on P.
  double sampled_residual(const Local& x, const Local& b, int count) const;
  // Estimate of s |(D A D)^-1|_2 from 3 solves with the factors.  The error of D^-1 x can be up to about
  // eps |D A D|_2 / s x this value; that of x is larger if the elements differ in size.  |D A D|_2 / s is 1 to 4 for
  // RWG functions and the second kind; for the first kind it grows with N.  No digit of x is safe if eps x this value
  // is 1 or more.  Much too low (measured: 26 x) if the rows and the columns need different scales.  The last digits
  // depend on P.  (eq:scale, eq:normD, eq:norm2)
  double condition_estimate() const;
  // The data of this process, to read.
  const Context& context() const { return c_; }
  const H2<T>& h2() const;    // after build()
  const Rss<T>& rss() const;  // after factor()

 private:
  // Throws on all processes if 1 of them has a wrong row number or a value that is not finite, or if the column
  // numbers differ.
  void check(const Mat& x, std::int64_t rows) const;
  void times_d(Mat& x) const;      // x <- D x
  void divide_by_d(Mat& x) const;  // x <- D^-1 x
  int rows() const { return c_.local_range().second - c_.local_range().first; }
  mutable Context c_;
  H2<T> h_;
  std::unique_ptr<Rss<T>> f_;
  bool blocks_ = false;  // near and coupling blocks exist; equal on all processes
};

}  // namespace ph2
