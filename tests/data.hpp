// Matrices, index lists, differences and process memory for the suites.
#pragma once
#include <cmath>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "dense.hpp"

namespace ref {
using namespace ph2;

// Real and imaginary parts with normal distribution.
inline Mat random(int m, int n, unsigned seed) {
  std::mt19937 g(seed);
  std::normal_distribution<double> d;
  Mat a(m, n);
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) a(i, j) = {d(g), d(g)};
  return a;
}
// a, a + 1, ..., b - 1
inline std::vector<int> range(int a, int b) {
  std::vector<int> v(b - a);
  std::iota(v.begin(), v.end(), a);
  return v;
}
// Right-hand sides: the entries of a column have equal size and different phase.
inline Mat rhs(int n, int nr) {
  Mat b(n, nr);
  for (int j = 0; j < nr; j++)
    for (int i = 0; i < n; i++) b(i, j) = std::polar(1.0 + 0.1 * j, 0.7 * i * (j + 1));
  return b;
}
// |a - b|; infinity for different shapes.
inline double abs_diff(Mat a, const Mat& b) {
  if (a.rows() != b.rows() || a.cols() != b.cols()) return HUGE_VAL;
  for (std::int64_t i = 0; i < a.size(); i++) a.data()[i] -= b.data()[i];
  return a.norm();
}
inline double rel_diff(const Mat& a, const Mat& b) { return abs_diff(a, b) / b.norm(); }
// Linux: memory of the process (bytes), VmRSS: now, VmHWM: largest.
inline double memory_of_the_process(const std::string& name) {
  std::ifstream f("/proc/self/status");
  for (std::string w; f >> w;)
    if (double kib; w == name && f >> kib) return kib * 1024;
  throw std::runtime_error("no " + name);
}
}  // namespace ref
