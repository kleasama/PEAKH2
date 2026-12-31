// Product y = A x with the H2-matrix.  (sec:apply)
#include <utility>

#include "h2.hpp"
#include "threads.hpp"

namespace ph2 {

namespace {
// Up: x_p = V_p^* x for all boxes with a basis, at home.
std::vector<Mat> up_sweep(Context& c, const H2& h, const Mat& x) {
  const Tree& t = c.tree;
  const int off = c.local_range().first;
  std::vector<Mat> up(t.nodes());
  for (int l = t.depth; l >= c.lists.top; l--) {
    if (l < t.depth) stack_children(c, l, up);
    pfor_each(c.homes(l), [&](int p) {
      if (l == t.depth) up[p] = x.block(t.beg[p] - off, 0, t.size(p), x.cols());
      up[p] = mul(h.basis[kCol][p], up[p], 'C');
    });
  }
  return up;
}

// Message: all segments that the owners of the blocks need, in 1 exchange.  Key (Vec, q): x_q for the coupling
// blocks (., q).  Key (Chunk, q): rows q of x for the near blocks (., q), also those of this process.
BlockMap segments_at_owners(Context& c, const std::vector<Mat>& up, const Mat& x) {
  const Tree& t = c.tree;
  const Owner& o = c.owner;
  const int off = c.local_range().first;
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
  BlockMap seg;
  for (int p : c.homes(t.depth)) seg[key(Kind::Chunk, p)] = x.block(t.beg[p] - off, 0, t.size(p), x.cols());
  const auto get = [&](std::uint64_t k) -> const Mat& { return kind_of(k) == Kind::Vec ? up[x_of(k)] : at(seg, k); };
  ex.run(get, seg, c.st.c_solve);
  return seg;
}

// Products C(p, q) x_q at the owners of the coupling blocks, then at home(p): key (Aux, p, q).
BlockMap far_products(Context& c, const H2& h, const std::vector<Mat>& up, const BlockMap& seg) {
  const Owner& o = c.owner;
  Exchange ex(c.comm);
  BlockMap part;
  std::vector<BlockTask> tasks;
  for (int l = c.lists.top; l <= c.tree.depth; l++)
    for (int p : c.groups(l))
      for (int q : c.lists.far[p]) {
        const auto k = key(Kind::Aux, p, q);
        ex.add(k, o.own(p, q), o.home(p));
        if (o.own(p, q) == c.rank) tasks.push_back({p, q, &part[k]});
      }
  pfor_each(tasks, [&](const BlockTask& task) {
    const auto [p, q, y] = task;
    *y = mul(at(h.coup, key(Kind::Coup, p, q)), c.mine(q) ? up[q] : at(seg, key(Kind::Vec, q)));
  });
  ex.run(part, part, c.st.c_solve);
  return part;
}

// Down: y_p = U_p (sum of the products in ascending column order + part of the parent).  Result: the leaf rows.
Mat down_sweep(Context& c, const H2& h, const BlockMap& part, int nr) {
  const Tree& t = c.tree;
  const auto rows = c.local_range();
  std::vector<Mat> down(t.nodes());
  Mat out(rows.second - rows.first, nr);
  for (int l = c.lists.top; l <= t.depth; l++) {
    if (l > c.lists.top) split_to_children(c, l - 1, h.rank[kRow], down);
    pfor_each(c.homes(l), [&](int p) {
      Mat y(h.basis[kRow][p].cols(), nr);
      for (int q : c.lists.far[p]) y.add(0, 0, at(part, key(Kind::Aux, p, q)));
      if (l > c.lists.top) y.add(0, 0, down[p]);
      y = mul(h.basis[kRow][p], y);
      if (l == t.depth) out.set(t.beg[p] - rows.first, 0, y);
      else down[p] = std::move(y);
    });
  }
  return out;
}

// out += products with the near blocks, in ascending column order.
void add_near(const Context& c, const H2& h, const BlockMap& seg, Mat& out) {
  const Tree& t = c.tree;
  const int off = c.local_range().first;
  pfor_each(c.homes(t.depth), [&](int p) {
    Mat y(t.size(p), out.cols());
    for (int q : c.lists.near[p])
      gemm('N', 'N', 1.0, at(h.near, key(Kind::Near, p, q)), at(seg, key(Kind::Chunk, q)), 1.0, y);
    out.add(t.beg[p] - off, 0, y);
  });
}
}  // namespace

Mat h2_apply(Context& c, const H2& h, const Mat& x) {
  const std::vector<Mat> up = up_sweep(c, h, x);
  const BlockMap seg = segments_at_owners(c, up, x);
  Mat y = down_sweep(c, h, far_products(c, h, up, seg), x.cols());
  add_near(c, h, seg, y);
  return y;
}

}  // namespace ph2
