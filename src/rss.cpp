// Solve with the factors of the RS-S LU.  (alg:solve)
#include "rss.hpp"

#include "threads.hpp"

namespace ph2 {

namespace {
// The boxes with home on this process.
std::vector<int> mine(const Context& c, const std::vector<int>& boxes) {
  std::vector<int> v;
  for (int p : boxes)
    if (c.mine(p)) v.push_back(p);
  return v;
}

using Pairs = std::vector<std::array<int, 2>>;  // {target d, source s}
struct Product {                                // B(d, s) from(s), B: panel G or H
  int d, s;
  bool here;  // this process owns B(d, s)
  Mat m;
};
// The products of the pairs for the targets with home here, in the order of the pairs.  The owner of B(d, s) forms
// the product: the segment from(s) goes there, the product goes to home(d).
std::vector<Product> form_products(Context& c, Kind kind, const BlockMap& panel, const Pairs& pairs,
                                   const std::vector<Mat>& from) {
  const Owner& o = c.owner;
  std::vector<Product> v;
  Exchange segments(c.comm), products(c.comm);
  for (const auto& [d, s] : pairs) {
    const int own = o.own(d, s);
    segments.add(key(Kind::Vec, s), o.home(s), own);
    products.add(key(Kind::Aux, d, s), own, o.home(d));
    if (own == c.rank || c.mine(d)) v.push_back({d, s, own == c.rank, {}});
  }
  BlockMap remote, sent, received;
  segments.run([&](std::uint64_t k) -> const Mat& { return from[x_of(k)]; }, remote, c.st.c_solve);
  pfor_each(v, [&](Product& p) {
    if (p.here) p.m = mul(at(panel, key(kind, p.d, p.s)), c.mine(p.s) ? from[p.s] : at(remote, key(Kind::Vec, p.s)));
  });
  if (c.procs == 1) return v;
  for (Product& p : v)
    if (p.here && !c.mine(p.d)) sent[key(Kind::Aux, p.d, p.s)] = std::move(p.m);
  products.run(std::move(sent), received, c.st.c_solve);
  std::erase_if(v, [&](const Product& p) { return !c.mine(p.d); });
  for (Product& p : v)
    if (!p.here) p.m = std::move(at(received, key(Kind::Aux, p.d, p.s)));
  return v;
}

// to(d) -= B(d, s) from(s) for the pairs of 1 colour: 1 task for each target.  Pairs with the same d are neighbours.
void subtract_products(Context& c, Kind kind, const BlockMap& panel, const Pairs& pairs, const std::vector<Mat>& from,
                       std::vector<Mat>& to) {
  const std::vector<Product> v = form_products(c, kind, panel, pairs, from);
  std::vector<std::array<std::size_t, 2>> targets;  // first product and end
  for (std::size_t i = 0; i < v.size(); i++) {
    if (i == 0 || v[i].d != v[i - 1].d) targets.push_back({i, i});
    targets.back()[1]++;
  }
  pfor_each(targets, [&](const std::array<std::size_t, 2>& range) {
    Mat& t = to[v[range[0]].d];
    for (std::size_t i = range[0]; i < range[1]; i++)
      for (std::int64_t e = 0; e < t.size(); e++) t.data()[e] -= v[i].m.data()[e];
  });
}
}  // namespace

void Rss::solve(Mat& b) const {
  const Tree& t = c_.tree;
  const int off = c_.local_range().first;
  const auto leaves = c_.homes(t.depth);
  std::vector<Mat> x(t.nodes()), y(t.nodes());
  for (int p : leaves) x[p] = b.block(t.beg[p] - off, 0, t.size(p), b.cols());
  forward(x, y);
  solve_root(x, b.cols());
  backward(x, y);
  for (int p : leaves) b.set(t.beg[p] - off, 0, x[p]);
}

// Leaf level to root: y = T^r x, x <- U^* x - G_S y, then x(q) -= G(q, p) y(p).  (eq:forward)
void Rss::forward(std::vector<Mat>& x, std::vector<Mat>& y) const {
  for (const Factors::Level& lv : f_.levels) {
    if (lv.level < c_.tree.depth) stack_children(c_, lv.level, x);
    for (const auto& boxes : lv.colours) {
      pfor_each(mine(c_, boxes), [&](int p) {
        const Pivot& f = f_.pivot[p];
        y[p] = mul(f.tr, x[p]);
        Mat s = mul(f.us, x[p], 'C');
        gemm('N', 'N', -1.0, f.gs, y[p], 1.0, s);
        x[p] = std::move(s);
      });
      Pairs pairs;
      for (int p : boxes)
        for (int q : c_.lists.near[p])
          if (q != p) pairs.push_back({q, p});
      subtract_products(c_, Kind::G, lv.g, pairs, y, x);
    }
  }
}

// Every process holds the full root vector.
void Rss::solve_root(std::vector<Mat>& x, int cols) const {
  const int first = c_.tree.first(f_.root_level);
  const auto boxes = c_.homes(f_.root_level);
  Mat z(f_.root->size(), cols);
  for (int p : boxes) z.set(f_.root_begin[p - first], 0, x[p]);
  share_sum(c_.comm, z);
  f_.root->solve(z, c_.st.c_solve);
  for (int p : boxes) x[p] = z.block(f_.root_begin[p - first], 0, f_.kept[p], cols);
}

// Reverse order, root to leaf level: y <- y - H_S x, y(p) -= H(p, q) x(q), then x <- V x + T^c y.  (eq:backward-sweep)
void Rss::backward(std::vector<Mat>& x, std::vector<Mat>& y) const {
  for (auto lv = f_.levels.rbegin(); lv != f_.levels.rend(); ++lv) {
    for (auto boxes = lv->colours.rbegin(); boxes != lv->colours.rend(); ++boxes) {
      const auto here = mine(c_, *boxes);
      pfor_each(here, [&](int p) { gemm('N', 'N', -1.0, f_.pivot[p].hs, x[p], 1.0, y[p]); });
      Pairs pairs;
      for (int p : *boxes)
        for (int q : c_.lists.near[p])
          if (q != p) pairs.push_back({p, q});
      subtract_products(c_, Kind::H, lv->h, pairs, x, y);
      pfor_each(here, [&](int p) {
        const Pivot& f = f_.pivot[p];
        Mat s = mul(f.vs, x[p]);
        gemm('N', 'N', 1.0, f.tc, y[p], 1.0, s);
        x[p] = std::move(s);
      });
    }
    if (lv->level < c_.tree.depth) split_to_children(c_, lv->level, f_.kept, x);
  }
}

}  // namespace ph2
