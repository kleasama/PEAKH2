#include "rss.hpp"

#include "threads.hpp"

namespace ph2 {

// to(d) -= B(d, s) from(s) for the pairs {d, s} of 1 colour, B: panels G or H.  The owner of B(d, s) forms the
// product, the home of d subtracts.  Pairs with the same d are neighbours in the list: 1 task adds up 1 target.
void Rss::subtract_products(Kind kind, const BlockMap& panel, const std::vector<std::array<int, 2>>& pairs,
                            const Segments& from, Segments& to) const {
  const Owner& o = c_.owner;
  struct Job {
    int d, s;
    bool here;  // this process owns the panel
    Mat out;
  };
  std::vector<Job> jobs;
  Exchange segments(c_.comm), products(c_.comm);
  for (const auto& [d, s] : pairs) {
    const int own = o.own(d, s);
    segments.add(key(Kind::Vec, s), o.home(s), own);
    products.add(key(Kind::Aux, d, s), own, o.home(d));
    if (own == c_.rank || c_.mine(d)) jobs.push_back({d, s, own == c_.rank, {}});
  }
  BlockMap in, got;
  segments.run([&](std::uint64_t k) -> const Mat& { return from[x_of(k)]; }, in, c_.st.c_solve);
  pfor_each(jobs, [&](Job& j) {
    if (j.here) j.out = mul(at(panel, key(kind, j.d, j.s)), c_.mine(j.s) ? from[j.s] : at(in, key(Kind::Vec, j.s)));
  });
  std::unordered_map<std::uint64_t, const Mat*> out;
  if (c_.procs > 1)
    for (const Job& j : jobs) out[key(Kind::Aux, j.d, j.s)] = &j.out;
  products.run([&](std::uint64_t k) -> const Mat& { return *out.at(k); }, got, c_.st.c_solve);
  std::vector<std::array<std::size_t, 2>> sums;  // first job and end of each target with home here
  for (std::size_t a = 0, b; a < jobs.size(); a = b) {
    for (b = a; b < jobs.size() && jobs[b].d == jobs[a].d; b++) {}
    if (c_.mine(jobs[a].d)) sums.push_back({a, b});
  }
  pfor_each(sums, [&](const std::array<std::size_t, 2>& sum) {
    Mat& t = to[jobs[sum[0]].d];
    for (std::size_t i = sum[0]; i < sum[1]; i++) {
      const Job& j = jobs[i];
      const Mat& p = j.here ? j.out : at(got, key(Kind::Aux, j.d, j.s));
      for (std::int64_t e = 0; e < t.size(); e++) t.data()[e] -= p.data()[e];
    }
  });
}

std::vector<int> Rss::mine(const std::vector<int>& boxes) const {
  std::vector<int> v;
  for (int p : boxes)
    if (c_.mine(p)) v.push_back(p);
  return v;
}

// Leaf level to root: y = T^r x, x <- U^* x - G_S y, then x(q) -= G(q, p) y(p).  (eq:forward)
void Rss::forward(Segments& x, Segments& y) const {
  for (const Factors::Level& lv : f_.levels) {
    if (lv.level < c_.tree.depth) stack_children(c_, lv.level, x);
    for (const auto& boxes : lv.colours) {
      pfor_each(mine(boxes), [&](int p) {
        const Pivot& f = f_.pivot[p];
        y[p] = mul(f.tr, x[p]);
        Mat s = mul(f.us, x[p], 'C');
        gemm('N', 'N', -1.0, f.gs, y[p], 1.0, s);
        x[p] = std::move(s);
      });
      std::vector<std::array<int, 2>> pairs;
      for (int p : boxes)
        for (int q : c_.lists.near[p])
          if (q != p) pairs.push_back({q, p});
      subtract_products(Kind::G, lv.g, pairs, y, x);
    }
  }
}

// Every process holds the full root vector.
void Rss::solve_root(Segments& x, int cols) const {
  const int f = c_.tree.first(f_.root_level);
  const auto boxes = c_.homes(f_.root_level);
  Mat z(f_.root->size(), cols);
  for (int p : boxes) z.set(f_.root_begin[p - f], 0, x[p]);
  share_sum(c_.comm, z);
  f_.root->solve(z, c_.st.c_solve);
  for (int p : boxes) x[p] = z.block(f_.root_begin[p - f], 0, f_.k[p], cols);
}

// Root to leaf level: y <- y - H_S x, y(p) -= H(p, q) x(q), then x <- V x + T^c y.  (eq:backward-sweep)
void Rss::backward(Segments& x, Segments& y) const {
  for (auto lv = f_.levels.rbegin(); lv != f_.levels.rend(); ++lv) {
    for (auto boxes = lv->colours.rbegin(); boxes != lv->colours.rend(); ++boxes) {
      const auto here = mine(*boxes);
      pfor_each(here, [&](int p) { gemm('N', 'N', -1.0, f_.pivot[p].hs, x[p], 1.0, y[p]); });
      std::vector<std::array<int, 2>> pairs;
      for (int p : *boxes)
        for (int q : c_.lists.near[p])
          if (q != p) pairs.push_back({p, q});
      subtract_products(Kind::H, lv->h, pairs, x, y);
      pfor_each(here, [&](int p) {
        const Pivot& f = f_.pivot[p];
        Mat s = mul(f.vs, x[p]);
        gemm('N', 'N', 1.0, f.tc, y[p], 1.0, s);
        x[p] = std::move(s);
      });
    }
    if (lv->level < c_.tree.depth) split_to_children(c_, lv->level, f_.k, x);
  }
}

// (alg:solve)
void Rss::solve(Mat& b) const {
  const Tree& t = c_.tree;
  const int off = c_.local_range().first;
  const auto leaves = c_.homes(t.depth);
  Segments x(t.nodes()), y(t.nodes());
  for (int p : leaves) x[p] = b.block(t.beg[p] - off, 0, t.size(p), b.cols());
  forward(x, y);
  solve_root(x, b.cols());
  backward(x, y);
  for (int p : leaves) b.set(t.beg[p] - off, 0, x[p]);
}

}  // namespace ph2
