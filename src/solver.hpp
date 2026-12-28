// Facade: build, factor, solve.
#pragma once
#include <memory>

#include "rss.hpp"

namespace ph2 {

class Solver {
 public:
  // The kernel must live as long as the solver.  An error on 1 of several processes ends the MPI job.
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
  void local(const Mat& x) const;  // throws if x does not have the rows of local_range()
  void rescale(Mat& local, bool inverse) const;
  mutable Context c_;
  H2 h_;
  std::unique_ptr<Rss> f_;
  bool blocks_ = false;  // near and coupling blocks exist; equal on all processes
};

}  // namespace ph2
