// Gram recompression of the nested bases.  Side s = 0: rows (U, E), s = 1: columns (V, F).  (sec:recompress)
#include <algorithm>
#include <array>

#include "h2.hpp"
#include "threads.hpp"

namespace ph2 {

namespace {
using Sides = std::array<std::vector<Mat>, 2>;  // [s][x]: 1 matrix for each side of each box, at home

Sides empty_sides(const Tree& t) { return {std::vector<Mat>(t.nodes()), std::vector<Mat>(t.nodes())}; }

// Parallel loop over the sides of the boxes of a level with home on this process.
template <class F>
void for_sides(const Context& c, int level, const F& f) {
  const auto b = c.homes(level);
  pfor(2 * std::int64_t(b.size()), [&](std::int64_t i) { f(b[i / 2], int(i % 2)); });
}
// Own matrix of side s of box x, or the received one: key (Aux, x, s).
const Mat& pick(const Context& c, const Sides& own, const BlockMap& got, int x, int s) {
  return c.mine(x) ? own[s][x] : at(got, key(Kind::Aux, x, s));
}
// Transfer matrix E or F of child number b of box x, with the ranks of the ID.
Mat transfer(const H2& h, int x, int b, int s) {
  const Mat& stack = (s ? h.v : h.u)[x];
  const std::vector<int>& rank = s ? h.rv : h.ru;
  return stack.block(b ? rank[2 * x] : 0, 0, rank[2 * x + b], stack.cols());
}
// Packed Hermitian blocks to full ones.
void unpack(BlockMap& m) {
  std::vector<Mat*> v;
  for (auto& e : m) v.push_back(&e.second);
  pfor_each(v, [](Mat* a) { *a = unpack_herm(*a); });
}

// Messages: the matrices of the children go to the homes of the boxes of a level.
BlockMap from_children(Context& c, const Sides& m, int level) {
  BlockMap got;
  if (level == c.tree.depth) return got;
  Exchange ex(c.comm);
  for (int x : c.groups(level))
    for (int ch : {2 * x, 2 * x + 1})
      for (int s : {0, 1}) ex.add(key(Kind::Aux, ch, s), c.owner.home(ch), c.owner.home(x));
  ex.run([&](std::uint64_t k) -> const Mat& { return m[y_of(k)][x_of(k)]; }, got, c.st.c_build);
  return got;
}
// Items of a message: the matrices of the boxes of a level go to the owners of their coupling blocks.
void add_to_owners(const Context& c, int level, Exchange& ex) {
  const Owner& o = c.owner;
  for (int x : c.groups(level))
    for (int y : c.lists.far[x]) {
      // x is a row here and, by list symmetry, a column of (y, x).
      ex.add(key(Kind::Aux, x, 0), o.home(x), o.own(x, y));
      ex.add(key(Kind::Aux, x, 1), o.home(x), o.own(y, x));
      if (o.own(x, y) == c.rank) ex.add(key(Kind::Aux, y, 1), o.home(y), c.rank);
    }
}

// Basis Grams Theta = U^* U and V^* V, bottom-up.  (eq:basisgram)
Sides basis_grams(Context& c, const H2& h) {
  const int leaf = c.tree.depth;
  Sides gram = empty_sides(c.tree);
  for (int l = leaf; l >= c.lists.top; l--) {
    const BlockMap got = from_children(c, gram, l);
    for_sides(c, l, [&](int x, int s) {
      const Mat& u = (s ? h.v : h.u)[x];
      Mat g = l == leaf ? mul(u, u, 'C') : Mat(u.cols(), u.cols());
      if (l < leaf)
        for (int b : {0, 1}) {
          const Mat e = transfer(h, x, b, s);
          gemm('C', 'N', 1.0, e, mul(pick(c, gram, got, 2 * x + b, s), e), 1.0, g);
        }
      hermitise(g);
      gram[s][x] = std::move(g);
    });
  }
  return gram;
}

// Message: the Grams of a level at the owners of the coupling blocks.
BlockMap grams_at_owners(Context& c, const Sides& gram, int level) {
  BlockMap got;
  if (c.procs == 1) return got;
  Sides half = empty_sides(c.tree);
  for_sides(c, level, [&](int x, int s) { half[s][x] = pack_herm(gram[s][x]); });
  Exchange ex(c.comm);
  add_to_owners(c, level, ex);
  ex.run([&](std::uint64_t k) -> const Mat& { return half[y_of(k)][x_of(k)]; }, got, c.st.c_build);
  unpack(got);
  return got;
}
// Term of C(x, y) in eq:weight.  s = 0: C Theta_y C^* for the rows of x.  s = 1: C^* Theta_x C for the columns of y.
Mat weight_term(const Context& c, const H2& h, const Sides& gram, const BlockMap& got, int x, int y, int s) {
  const Mat& m = at(h.coup, key(Kind::Coup, x, y));
  Mat z = s ? mul(m, mul(pick(c, gram, got, x, 0), m), 'C') : mul(mul(m, pick(c, gram, got, y, 1)), m, 'N', 'C');
  hermitise(z);
  return z;
}
// Message: the terms from other owners at the homes, key (WorkU or WorkV, x, y).
BlockMap remote_terms(Context& c, const H2& h, const Sides& gram, const BlockMap& got, int level) {
  const Owner& o = c.owner;
  struct Task { int x, y, s; Mat* out; };
  std::vector<Task> tasks;
  BlockMap out, in;
  Exchange ex(c.comm);
  for (int x : c.groups(level))
    for (int y : c.lists.far[x]) {
      const auto u = key(Kind::WorkU, x, y), v = key(Kind::WorkV, x, y);
      const int own = o.own(x, y);
      ex.add(u, own, o.home(x));
      ex.add(v, own, o.home(y));
      ex.add(key(Kind::WorkV, y, x), o.own(y, x), o.home(x));
      if (own == c.rank && !c.mine(x)) tasks.push_back({x, y, 0, &out[u]});
      if (own == c.rank && !c.mine(y)) tasks.push_back({x, y, 1, &out[v]});
    }
  pfor_each(tasks, [&](const Task& task) {
    const auto [x, y, s, m] = task;
    *m = pack_herm(weight_term(c, h, gram, got, x, y, s));
  });
  ex.run(out, in, c.st.c_build, &out);
  unpack(in);
  return in;
}
// Parent terms E Z E^* of the boxes of a level, key (Aux, x, s): formed at the home of the parent.
BlockMap parent_terms(Context& c, const H2& h, const Sides& weight, int level) {
  struct Task { int x, b, s; Mat* out; };
  std::vector<Task> tasks;
  BlockMap term;
  if (level == c.lists.top) return term;
  Exchange ex(c.comm);
  for (int x : c.groups(level - 1))
    for (int b : {0, 1})
      for (int s : {0, 1}) {
        const auto k = key(Kind::Aux, 2 * x + b, s);
        if (c.mine(x)) tasks.push_back({x, b, s, &term[k]});
        ex.add(k, c.owner.home(x), c.owner.home(2 * x + b));
      }
  pfor_each(tasks, [&](const Task& task) {
    const auto [x, b, s, m] = task;
    const Mat e = transfer(h, x, b, s);
    *m = mul(mul(e, weight[s][x]), e, 'N', 'C');
  });
  ex.run(term, term, c.st.c_build);
  return term;
}
// Weights Z, top-down: terms in ascending order of the partner, then the parent term.  Frees the Grams.  (eq:weight)
Sides weights(Context& c, const H2& h, Sides gram) {
  Sides weight = empty_sides(c.tree);
  for (int l = c.lists.top; l <= c.tree.depth; l++) {
    const BlockMap got = grams_at_owners(c, gram, l), remote = remote_terms(c, h, gram, got, l);
    const BlockMap parent = parent_terms(c, h, weight, l);
    for_sides(c, l, [&](int x, int s) {
      const int k = (s ? h.rv : h.ru)[x];
      Mat z(k, k);
      for (int y : c.lists.far[x]) {
        const int i = s ? y : x, j = s ? x : y;  // coupling block C(i, j)
        if (c.owner.own(i, j) == c.rank) z.add(0, 0, weight_term(c, h, gram, got, i, j, s));
        else z.add(0, 0, at(remote, key(s ? Kind::WorkV : Kind::WorkU, i, j)));
      }
      if (l > c.lists.top) z.add(0, 0, at(parent, key(Kind::Aux, x, s)));
      weight[s][x] = std::move(z);
    });
    for (int x : c.homes(l)) gram[0][x] = Mat(), gram[1][x] = Mat();
  }
  return weight;
}

// New orthonormal bases, bottom-up (eq:trunc).  Result: the basis changes Gamma (eq:basischange).
Sides truncate(Context& c, H2& h, Sides weight) {
  // Relative cut for the far field of the box, absolute cut for the matrix.  A Gram matrix has no digits below
  // 1e-16: a smaller eps keeps the ranks of the ID.
  const double e2 = c.opt.eps * c.opt.eps, cut = c.absolute_cut(c.opt.eps);
  Sides change = empty_sides(c.tree);
  for (int l = c.tree.depth; l >= c.lists.top; l--) {
    const BlockMap got = from_children(c, change, l);
    for_sides(c, l, [&](int x, int s) {
      Mat& u = (s ? h.v : h.u)[x];
      if (l < c.tree.depth)
        u = vcat(mul(pick(c, change, got, 2 * x, s), transfer(h, x, 0, s)),
                 mul(pick(c, change, got, 2 * x + 1, s), transfer(h, x, 1, s)));
      Mat q, r, w;
      qr_thin(u, q, r);
      std::vector<double> lam;  // ascending
      herm_eig(mul(mul(r, weight[s][x]), r, 'N', 'C'), lam, w);
      const int n = int(lam.size());
      int k = 0;
      while (k < n && (e2 < 1e-16 || lam[n - 1 - k] > std::max(e2 * lam[n - 1], cut * cut))) k++;
      Mat wk(n, k, false);
      for (int j = 0; j < k; j++) wk.set(0, j, w.block(0, n - 1 - j, n, 1));
      u = mul(q, wk);
      change[s][x] = mul(wk, r, 'C');
      weight[s][x] = Mat();
    });
  }
  return change;
}

// Coupling blocks in the new bases: Gamma_x C Gamma_y^*.  (eq:newcoupling)
void project_couplings(Context& c, H2& h, const Sides& change) {
  std::vector<BlockTask> tasks;
  BlockMap got;
  Exchange ex(c.comm);
  for (int l = c.lists.top; l <= c.tree.depth; l++) {
    add_to_owners(c, l, ex);
    for (int x : c.groups(l))
      for (int y : c.lists.far[x])
        if (c.owner.own(x, y) == c.rank) tasks.push_back({x, y, &at(h.coup, key(Kind::Coup, x, y))});
  }
  ex.run([&](std::uint64_t k) -> const Mat& { return change[y_of(k)][x_of(k)]; }, got, c.st.c_build);
  pfor_each(tasks, [&](const BlockTask& task) {
    const auto [x, y, m] = task;
    *m = mul(mul(pick(c, change, got, x, 0), *m), pick(c, change, got, y, 1), 'N', 'C');
  });
}
}  // namespace

// (alg:recompress)
void recompress(Context& c, H2& h) {
  if (c.lists.top > c.tree.depth) return;
  const Timer timer{c.st.t_recomp};
  Sides gram = basis_grams(c, h);
  Sides weight = weights(c, h, std::move(gram));
  const Sides change = truncate(c, h, std::move(weight));
  project_couplings(c, h, change);
  for (int x = 1; x < c.tree.nodes(); x++) h.ru[x] = h.u[x].cols(), h.rv[x] = h.v[x].cols();
  share_max(c.comm, h.ru);
  share_max(c.comm, h.rv);
}

}  // namespace ph2
