// Problems of the benchmark programs.
#pragma once
#include <memory>
#include <stdexcept>
#include <string>

#include "kernel_point.hpp"
#include "kernel_rwg.hpp"

namespace bench {

struct Problem {  // name: option `case` of ph2_run; the others: its options with the same names
  std::string name;
  int n;
  double k, alpha = 0.5, distance = 0.1;
};

inline std::unique_ptr<ph2::Kernel> make_kernel(const Problem& p) {
  using namespace ph2;
  if (p.name == "sphere") return std::make_unique<PointKernel>(ellipsoid(p.n, {1, 1, 1}), p.k);
  if (p.name == "ellipsoid") return std::make_unique<PointKernel>(ellipsoid(p.n, {1, 0.6, 0.35}), p.k);
  if (p.name == "first") return std::make_unique<PointKernel>(ellipsoid(p.n, {1, 0.6, 0.35}), p.k, true);
  if (p.name == "plates") return std::make_unique<PointKernel>(two_plates(p.n, p.distance), p.k);
#ifdef PEAKH2_WITH_PEAKMOM
  if (p.name == "rwg") return std::make_unique<RwgKernel>(icosphere(p.n, {1, 1, 1}), p.k, p.alpha);
  if (p.name == "rwg_cube") return std::make_unique<RwgKernel>(box(p.n), p.k, p.alpha);
  if (p.name == "rwg_plate") return std::make_unique<RwgKernel>(plate(p.n, p.n, 1, 1), p.k, 1.0);
#endif
  throw std::invalid_argument("unknown case " + p.name);
}

}  // namespace bench
