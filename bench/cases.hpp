// Problems of the benchmark programs.
#pragma once
#include <memory>
#include <stdexcept>
#include <string>

#include "kernel_point.hpp"
#include "kernel_rwg.hpp"

namespace bench {

struct Problem {
  std::string name;
  int n;                 // points; rwg: edge divisions of the icosahedron (N = 30 n^2); rwg_plate: divisions of a side;
                         // rwg_cube: divisions of an edge (N = 18 n^2)
  double k;              // wave number (1/m)
  double alpha = 0.5;    // rwg, rwg_cube: weight of the EFIE in the CFIE
  double distance = 0.1; // plates: distance of the 2 plates (m)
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
