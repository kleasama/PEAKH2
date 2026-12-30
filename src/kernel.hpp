// Matrix entry provider.  Any process and any thread can compute any entry.
#pragma once
#include <memory>
#include <vector>

#include "dense.hpp"

namespace ph2 {

class Kernel {
 public:
  virtual ~Kernel() = default;
  virtual int size() const = 0;
  virtual std::vector<double> points() const = 0;  // 3 x size, one point per DoF
  // out(a, b) = A(rows[a], cols[b]); DoF numbers.  Must be reentrant.
  virtual void block(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out) const = 0;
  // The same entries, bit for bit, with a memory for costly integrals; null: no such kernel.  *this must outlive it.
  virtual std::unique_ptr<Kernel> with_memory() const { return nullptr; }
};

}  // namespace ph2
