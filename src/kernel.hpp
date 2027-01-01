// Matrix entry provider.  Any process and any thread can compute any entry.
#pragma once
#include <memory>
#include <vector>

#include "dense.hpp"

namespace ph2 {

// 1 block of the matrix: out(a, b) = A(rows[a], cols[b]); DoF numbers.
struct Request {
  const std::vector<int>&rows, &cols;
  Mat& out;
};

class Kernel {
 public:
  virtual ~Kernel() = default;
  virtual int size() const = 0;
  virtual std::vector<double> points() const = 0;  // 3 x size, one point per DoF
  // out(a, b) = A(rows[a], cols[b]); DoF numbers.  Must be reentrant.
  virtual void block(const std::vector<int>& rows, const std::vector<int>& cols, Mat& out) const = 0;
  // 2 blocks in 1 call: back.rows are almost there.cols and back.cols almost there.rows, so a kernel can use 1 value of
  // the Green function for A(i, j) and A(j, i).  The entries can differ from those of block() by rounding.  The bits of
  // a block must not depend on the other block, which can be empty.
  virtual void both(const Request& there, const Request& back) const {
    for (const Request* q : {&there, &back})
      if (!q->out.empty()) block(q->rows, q->cols, q->out);
  }
  // The same entries, bit for bit, with a memory for costly integrals; null: no such kernel.  *this must outlive it.
  virtual std::unique_ptr<Kernel> with_memory() const { return nullptr; }
};

}  // namespace ph2
