// Product y = A x with the H2-matrix.  (sec:apply)
#include <utility>

#include "h2.hpp"
#include "threads.hpp"

namespace ph2 {

namespace {
// Vectors [box], at home and where a block needs them: leaf: rows of x; up: x_p = V_p^* x for all boxes with a basis.
template <Precision T> std::vector<Matrix<T>> up_sweep(Context& c, const H2<T>& h, const std::vector<Matrix<T>>& leaf) {
  const int depth = c.tree.depth;
  std::vector<Matrix<T>> up(c.tree.nodes());
  for (int l = depth; l >= c.lists.top; l--) {
    if (l < depth) send_children(c, l, true, up);
    pfor_each(c.homes(l), [&](int p) {
      up[p] = mul(h.basis[kCol][p], l == depth ? leaf[p] : vcat(up[2 * p], up[2 * p + 1]), 'C');
    });
  }
  return up;
}

// Message: all segments that the owners of the blocks need, in 1 exchange: up[q] (key Vec) for the coupling blocks
// (., q), leaf[q] (key Chunk) for the near blocks (., q).
template <Precision T> void send_segments(Context& c, std::vector<Matrix<T>>& up, std::vector<Matrix<T>>& leaf) {
  const Tree& t = c.tree;
  const Owner& o = c.owner;
  Exchange ex(c.comm);
  const auto add = [&](Kind kind, int p, const std::vector<int>& list) {
    for (int q : list) {
      ex.add(key(kind, p), o.home(p), o.own(q, p));
      if (o.own(p, q) == c.rank) ex.add(key(kind, q), o.home(q), c.rank);
    }
  };
  for (int l = c.lists.top; l <= t.depth; l++)
    for (int p : c.groups(l)) add(Kind::Vec, p, c.lists.far[p]);
  for (int p : c.groups(t.depth)) add(Kind::Chunk, p, c.lists.near[p]);
  const auto segment = [&](std::uint64_t k) -> Matrix<T>& { return (kind_of(k) == Kind::Vec ? up : leaf)[x_of(k)]; };
  BlockMap<T> received;
  ex.run(segment, received, c.st.c_solve);
  for (auto& [k, m] : received) segment(k) = std::move(m);
}

// At the owner of the coupling block.
template <Precision T> Matrix<T> far_product(const H2<T>& h, const std::vector<Matrix<T>>& up, int p, int q) {
  return mul(at(h.coup, key(Kind::Coup, p, q)), up[q]);
}

// Message: the products go to home(p) if it is another process.  Key (Aux, p, q).
template <Precision T> BlockMap<T> remote_products(Context& c, const H2<T>& h, const std::vector<Matrix<T>>& up) {
  const Owner& o = c.owner;
  Exchange ex(c.comm);
  BlockMap<T> sent, received;
  std::vector<BlockTask<T>> tasks;
  for (int l = c.lists.top; l <= c.tree.depth; l++)
    for (int p : c.groups(l))
      for (int q : c.lists.far[p]) {
        const auto k = key(Kind::Aux, p, q);
        ex.add(k, o.own(p, q), o.home(p));
        if (o.own(p, q) == c.rank && !c.mine(p)) tasks.push_back({p, q, &sent[k]});
      }
  pfor_each(tasks, [&](const BlockTask<T>& task) { *task.out = far_product(h, up, task.x, task.y); });
  ex.run(std::move(sent), received, c.st.c_solve);
  return received;
}

// Down: y_p = U_p (sum of the products in ascending column order + part of the parent).  Result: the leaf rows.
template <Precision T> Matrix<T> down_sweep(Context& c, const H2<T>& h, const std::vector<Matrix<T>>& up, int nr) {
  const Tree& t = c.tree;
  const auto rows = c.local_range();
  const BlockMap<T> remote = remote_products(c, h, up);
  std::vector<Matrix<T>> down(t.nodes());  // the part of the parent
  Matrix<T> out(rows.second - rows.first, nr);
  for (int l = c.lists.top; l <= t.depth; l++) {
    if (l > c.lists.top) send_children(c, l - 1, false, down);
    pfor_each(c.homes(l), [&](int p) {
      Matrix<T> y(h.basis[kRow][p].cols(), nr);
      for (int q : c.lists.far[p])
        y.add(0, 0, c.owner.own(p, q) == c.rank ? far_product(h, up, p, q) : at(remote, key(Kind::Aux, p, q)));
      if (l > c.lists.top) y.add(0, 0, down[p]);
      y = mul(h.basis[kRow][p], y);
      if (l == t.depth) {
        out.set(t.beg[p] - rows.first, 0, y);
        return;
      }
      const int k = h.rank[kRow][2 * p];
      down[2 * p] = y.block(0, 0, k, nr);
      down[2 * p + 1] = y.block(k, 0, y.rows() - k, nr);
    });
  }
  return out;
}

// out += products with the near blocks, in ascending column order.
template <Precision T>
void add_near(const Context& c, const H2<T>& h, const std::vector<Matrix<T>>& leaf, Matrix<T>& out) {
  const Tree& t = c.tree;
  const int off = c.local_range().first;
  pfor_each(c.homes(t.depth), [&](int p) {
    Matrix<T> y(t.size(p), out.cols());
    for (int q : c.lists.near[p]) gemm('N', 'N', 1.0, at(h.near, key(Kind::Near, p, q)), leaf[q], 1.0, y);
    out.add(t.beg[p] - off, 0, y);
  });
}
}  // namespace

template <Precision T> Matrix<T> h2_apply(Context& c, const H2<T>& h, const Matrix<T>& x) {
  const Tree& t = c.tree;
  const int off = c.local_range().first;
  std::vector<Matrix<T>> leaf(t.nodes());
  pfor_each(c.homes(t.depth), [&](int p) { leaf[p] = x.block(t.beg[p] - off, 0, t.size(p), x.cols()); });
  std::vector<Matrix<T>> up = up_sweep(c, h, leaf);
  send_segments(c, up, leaf);
  Matrix<T> y = down_sweep(c, h, up, x.cols());
  add_near(c, h, leaf, y);
  return y;
}

template Matrix<float> h2_apply(Context&, const H2<float>&, const Matrix<float>&);
template Mat h2_apply(Context&, const H2<double>&, const Mat&);

}  // namespace ph2
