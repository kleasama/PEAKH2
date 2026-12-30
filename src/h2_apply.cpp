#include <algorithm>

#include "h2.hpp"
#include "threads.hpp"

namespace ph2 {

// 3 sweeps: up (V^* x), couplings, down (U y) and near blocks.  (sec:apply)
Mat h2_apply(Context& c, const H2& h, const Mat& x) {
  const Tree& t = c.tree;
  const Owner& o = c.owner;
  const int top = c.lists.top, nr = x.cols(), off = c.local_range().first;
  std::vector<Mat> up(t.nodes()), down(t.nodes());
  CommStats& cs = c.st.c_solve;
  for (int l = t.depth; l >= top; l--) {
    BlockMap got;
    if (l < t.depth) {
      Exchange ex(c.comm);
      for (int p : c.groups(l))
        for (int ch : {2 * p, 2 * p + 1}) ex.add(key(Kind::Vec, ch), o.home(ch), o.home(p));
      ex.run([&](std::uint64_t k) -> const Mat& { return up[x_of(k)]; }, got, cs);
    }
    const auto in = [&](int ch) -> const Mat& { return c.mine(ch) ? up[ch] : at(got, key(Kind::Vec, ch)); };
    pfor_each(c.homes(l), [&](int p) {
      const Mat segment = l == t.depth ? x.block(t.beg[p] - off, 0, t.size(p), nr) : vcat(in(2 * p), in(2 * p + 1));
      up[p] = mul(h.v[p], segment, 'C');
    });
  }
  // Products at the block owners, sums at home in ascending column order.
  BlockMap src, part;
  Exchange ex(c.comm), back(c.comm);
  for (int l = std::min(top, t.depth); l <= t.depth; l++)
    for (int p : c.groups(l)) {
      const auto& list = c.lists.far[p];
      for (int y : list) {
        ex.add(key(Kind::Vec, p), o.home(p), o.own(y, p));
        if (o.own(p, y) == c.rank) ex.add(key(Kind::Vec, y), o.home(y), c.rank);
        back.add(key(Kind::Aux, p, y), o.own(p, y), o.home(p));
      }
    }
  for (int p : c.groups(t.depth))
    for (int y : c.lists.near[p]) {
      ex.add(key(Kind::Chunk, p), o.home(p), o.own(y, p));
      if (o.own(p, y) == c.rank) ex.add(key(Kind::Chunk, y), o.home(y), c.rank);
    }
  for (int p : c.homes(t.depth)) src[key(Kind::Chunk, p)] = x.block(t.beg[p] - off, 0, t.size(p), nr);
  ex.run([&](std::uint64_t k) -> const Mat& { return kind_of(k) == Kind::Vec ? up[x_of(k)] : at(src, k); }, src, cs);
  std::vector<BlockTask> tasks;
  for (int l = top; l <= t.depth; l++)
    for (int p : c.groups(l))
      for (int y : c.lists.far[p])
        if (o.own(p, y) == c.rank) tasks.push_back({p, y, &part[key(Kind::Aux, p, y)]});
  pfor_each(tasks, [&](const BlockTask& task) {
    const auto [p, y, m] = task;
    *m = mul(at(h.coup, key(Kind::Coup, p, y)), c.mine(y) ? up[y] : at(src, key(Kind::Vec, y)));
  });
  back.run(part, part, cs);
  Mat out(x.rows(), nr);
  for (int l = top; l <= t.depth; l++) {
    BlockMap got;
    if (l > top) {
      Exchange dn(c.comm);
      for (int p : c.groups(l - 1))
        for (int ch : {2 * p, 2 * p + 1}) dn.add(key(Kind::Vec, ch), o.home(p), o.home(ch));
      dn.run([&](std::uint64_t k) -> const Mat& { return down[x_of(k)]; }, got, cs);
    }
    pfor_each(c.homes(l), [&](int p) {
      Mat y(h.u[p].cols(), nr);
      for (int q : c.lists.far[p]) y.add(0, 0, at(part, key(Kind::Aux, p, q)));
      if (l > top) y.add(0, 0, o.home(p >> 1) == c.rank ? down[p] : at(got, key(Kind::Vec, p)));
      const Mat f = mul(h.u[p], y);
      if (l == t.depth) {
        out.set(t.beg[p] - off, 0, f);
      } else {
        down[2 * p] = f.block(0, 0, h.ru[2 * p], nr);
        down[2 * p + 1] = f.block(h.ru[2 * p], 0, h.ru[2 * p + 1], nr);
      }
    });
  }
  pfor_each(c.homes(t.depth), [&](int p) {
    Mat y(t.size(p), nr);
    for (int q : c.lists.near[p])
      gemm('N', 'N', 1.0, at(h.near, key(Kind::Near, p, q)), at(src, key(Kind::Chunk, q)), 1.0, y);
    out.add(t.beg[p] - off, 0, y);
  });
  return out;
}

}  // namespace ph2
