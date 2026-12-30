// Facade: build, factor, solve.
#pragma once
#include <memory>
#include <utility>

#include "rss.hpp"

namespace ph2 {

// The part of a vector on this process, 1 column for each right-hand side.  Row i belongs to DoF Solver::dofs()[i].
// Only for the solver that gave dofs() or scatter(): the points, the options and P set the rows and their order.
// A full vector is no Local: solve(full) and solve({full}) do not compile.
struct Local {
  Local() = default;
  explicit Local(Mat v) : m(std::move(v)) {}
  Mat m;
};

class Solver {
 public:
  // All processes call each function.  The kernel must live as long as the solver.  Wrong input on 1 process
  // is an exception on all; a kernel or memory error on 1 of several processes ends the MPI job.
  // Options, points and entries must be equal on all processes.  The solver uses the points of process 0: if those of
  // the others differ by rounding only, the solution is correct.  The constructor finds options that differ and points
  // that differ by more than 1e-9 of the size of the body: std::invalid_argument on all.  There is no check of the
  // entries.  The constructor sets OpenBLAS to 1 thread.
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
  // Estimate of s |(D A D)^-1|_2 from 3 solves with the factors.  The error of x can be up to about eps x this value:
  // no digit of x is safe if the product is 1 or more.  Much too low (measured: 26 x) if the rows and the columns need
  // different scales.  The last digits depend on P.  (eq:scale, eq:normD)
  double condition_estimate() const;
  // The data of this process, to read.
  const Context& context() const { return c_; }
  const H2& h2() const;    // after build()
  const Rss& rss() const;  // after factor()

 private:
  // Throws on all processes if 1 of them has a wrong row number or a value that is not finite, or if the column
  // numbers differ.
  void check(const Mat& x, std::int64_t rows) const;
  void scale(Mat& x) const;    // x <- D x
  void unscale(Mat& x) const;  // x <- D^-1 x
  int rows() const { return c_.local_range().second - c_.local_range().first; }
  mutable Context c_;
  H2 h_;
  std::unique_ptr<Rss> f_;
  bool blocks_ = false;  // near and coupling blocks exist; equal on all processes
};

}  // namespace ph2
