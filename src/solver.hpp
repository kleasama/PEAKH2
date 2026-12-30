// Facade: build, factor, solve.
#pragma once
#include <memory>

#include "rss.hpp"
#include "threads.hpp"  // set_blas_threads: the constructor of Solver sets 1 thread

namespace ph2 {

class Solver {
 public:
  // All processes call each function.  The kernel must live as long as the solver.  Wrong input on 1 process
  // is an exception on all; a kernel or memory error on 1 of several processes ends the MPI job.
  // Options, points and entries must be equal on all processes.  The solver uses the points of process 0: if those of
  // the others differ by rounding only, the solution is correct.  The constructor finds options that differ and points
  // that differ by more than 1e-9 of the size of the body: std::invalid_argument on all.  There is no check of the
  // entries.
  Solver(const Kernel& a, const Options& opt, MPI_Comm comm = MPI_COMM_WORLD);
  Solver(Kernel&&, const Options&, MPI_Comm = MPI_COMM_WORLD) = delete;
  Solver(const Solver&) = delete;
  Solver& operator=(const Solver&) = delete;
  void build();    // H2 build and recompression; sets the counters of Stats to 0
  void factor();   // RS-S LU
  // Distributed form: rows = local_range() in tree order.
  Mat solve(const Mat& local) const;
  Mat apply(const Mat& local);  // H2 product; after factor() only with keep_h2
  // DoF-order helpers for small problems: the full vector on all processes.
  Mat scatter(const Mat& full) const;
  Mat gather(const Mat& local) const;
  // Relative residual on `count` rows of the true matrix (bit-reversed row sample).
  double sampled_residual(const Mat& x_local, const Mat& b_local, int count) const;
  Context& context() { return c_; }
  const H2& h2() const { return h_; }
  const Rss& rss() const { return *f_; }

 private:
  // Throws on all processes if 1 of them has a wrong row number, or if the column numbers differ.
  void check(const Mat& x, std::int64_t rows) const;
  void scale(Mat& local) const;    // x <- D x
  void unscale(Mat& local) const;  // x <- D^-1 x
  int rows() const { return c_.local_range().second - c_.local_range().first; }
  mutable Context c_;
  H2 h_;
  std::unique_ptr<Rss> f_;
  bool blocks_ = false;  // near and coupling blocks exist; equal on all processes
};

}  // namespace ph2
