// Nested ID of 1 level of the H2-matrix: samples of the far field, their test, bases and skeletons.
#pragma once
#include <array>
#include <cstdint>
#include <vector>

#include "h2.hpp"
#include "sample.hpp"

namespace ph2 {

// Data for the samples of all boxes.
struct Points {
  std::vector<double> x;  // coordinates in tree order
  Spread spread;
};
Points tree_points(const Context& c);

// Entries that the IDs of a level leave, at home.  A column of a matrix: its number j, then A(skeleton, j), for the
// column side A(j, skeleton)^*.  The j ascend.  (sec:reuse)
struct Kept {
  explicit Kept(int nodes) : upper{std::vector<Mat>(nodes), std::vector<Mat>(nodes)}, far(upper) {}
  std::array<std::vector<Mat>, 2> upper;  // [side][x]: columns in the far field of the parent, for its sample
  std::array<std::vector<Mat>, 2> far;    // [side][x]: columns in the far list of x, for the couplings
};
std::vector<int> numbers(const Mat& kept);
// Place of j in the ascending numbers v, -1: j is not in v.
int place(const std::vector<int>& v, int j);

std::uint64_t skeleton_key(int x, Side s);  // message with the skeleton of a box
// Bases and skeletons of a level from the skeletons of the children.  Fills kept for the couplings of this level and
// for the next ID.  (alg:id)
void id_level(Context& c, H2& h, Kept& kept, int level, const Points& p);

}  // namespace ph2
