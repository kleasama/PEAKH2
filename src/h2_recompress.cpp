// Gram recompression of the nested bases.  (sec:recompress)
#include <algorithm>
#include <array>

#include "h2.hpp"
#include "threads.hpp"

namespace ph2 {

namespace {
// [s][x]: 1 matrix for each side of each box, at home.
template <Precision T> using Sides = std::array<std::vector<Matrix<T>>, 2>;
using Grams = Sides<double>;  // packed
using Weights = std::array<std::vector<Gram>, 2>;

template <Precision T> Sides<T> empty_sides(const Tree& t) {
  return {std::vector<Matrix<T>>(t.nodes()), std::vector<Matrix<T>>(t.nodes())};
}

// Key of the matrix of side s of box x in a message.
std::uint64_t side_key(int x, Side s) { return key(Kind::Aux, x, s); }
// Own matrix of side s of box x, or the received one.
template <Precision T>
const Matrix<T>& pick(const Context& c, const Sides<T>& own, const BlockMap<T>& got, int x, Side s) {
  return c.mine(x) ? own[s][x] : at(got, side_key(x, s));
}
// Basis of a leaf box x from the ID.
template <Precision T> Matrix<T> leaf_basis(const H2<T>& h, int x, Side s) {
  const std::vector<int>& order = h.order[s][x];
  return id_rows(order, h.basis[s][x], 0, int(order.size()));
}
// Transfer matrix E or F of child number b of box x, with the ranks of the ID.
template <Precision T> Matrix<T> transfer(const H2<T>& h, int x, int b, Side s) {
  const std::vector<int>& rank = h.rank[s];
  return id_rows(h.order[s][x], h.basis[s][x], b ? rank[2 * x] : 0, rank[2 * x + b]);
}
// Messages: the matrices of the children go to the homes of the boxes of a level.
template <Precision T> BlockMap<T> from_children(Context& c, const Sides<T>& m, int level) {
  BlockMap<T> got;
  if (level == c.tree.depth) return got;
  Exchange ex(c.comm);
  for (int x : c.groups(level))
    for (int ch : {2 * x, 2 * x + 1})
      for (Side s : {kRow, kCol}) ex.add(side_key(ch, s), c.owner.home(ch), c.owner.home(x));
  ex.run([&](std::uint64_t k) -> const Matrix<T>& { return m[y_of(k)][x_of(k)]; }, got, c.st.c_build);
  return got;
}

// Basis Grams Theta = U^* U and V^* V, packed, bottom-up.  (eq:basisgram)
template <Precision T> Grams basis_grams(Context& c, const H2<T>& h) {
  const int leaf = c.tree.depth;
  Grams theta = empty_sides<double>(c.tree);
  for (int l = leaf; l >= c.lists.top; l--) {
    const BlockMap<double> got = from_children(c, theta, l);
    for_sides(c, l, [&](int x, Side s) {
      Gram g;
      if (l == leaf) g = gram(leaf_basis(h, x, s), 'C');
      else
        for (int b : {0, 1})
          g = gram(transfer(h, x, b, s), unpack_herm(pick(c, theta, got, 2 * x + b, s)), 'C', std::move(g));
      hermitise(g);
      theta[s][x] = pack_herm(g);
    });
  }
  return theta;
}

// Message: the Grams of a level at the owners of the coupling blocks.
BlockMap<double> grams_at_owners(Context& c, const Grams& theta, int level) {
  BlockMap<double> got;
  if (c.procs == 1) return got;
  Exchange ex(c.comm);
  add_to_owners(c, level, ex, side_key);
  ex.run([&](std::uint64_t k) -> const Mat& { return theta[y_of(k)][x_of(k)]; }, got, c.st.c_build);
  return got;
}
// Term of C(x, y) in eq:weight: C Theta_y C^* for the rows of x, C^* Theta_x C for the columns of y.
template <Precision T>
Gram weight_term(const Context& c, const H2<T>& h, const Grams& theta, const BlockMap<double>& got, int x, int y,
                 Side s) {
  const Matrix<T>& m = at(h.coup, key(Kind::Coup, x, y));
  Gram z = s == kRow ? gram(m, unpack_herm(pick(c, theta, got, y, kCol)), 'N')
                     : gram(m, unpack_herm(pick(c, theta, got, x, kRow)), 'C');
  hermitise(z);
  return z;
}
// Message: the terms from other owners at the homes, packed, key (WorkR or WorkC, x, y).
template <Precision T>
BlockMap<double> remote_terms(Context& c, const H2<T>& h, const Grams& theta, const BlockMap<double>& got, int level) {
  const Owner& o = c.owner;
  struct Task { int x, y; Side s; Mat* out; };
  std::vector<Task> tasks;
  BlockMap<double> out, in;
  Exchange ex(c.comm);
  for (int x : c.groups(level))
    for (int y : c.lists.far[x]) {
      const auto u = key(Kind::WorkR, x, y), v = key(Kind::WorkC, x, y);
      const int own = o.own(x, y);
      ex.add(u, own, o.home(x));
      ex.add(v, own, o.home(y));
      ex.add(key(Kind::WorkC, y, x), o.own(y, x), o.home(x));
      if (own == c.rank && !c.mine(x)) tasks.push_back({x, y, kRow, &out[u]});
      if (own == c.rank && !c.mine(y)) tasks.push_back({x, y, kCol, &out[v]});
    }
  pfor_each(tasks, [&](const Task& task) {
    const auto [x, y, s, m] = task;
    *m = pack_herm(weight_term(c, h, theta, got, x, y, s));
  });
  ex.run(std::move(out), in, c.st.c_build);
  return in;
}
// Parent terms E Z E^* of the boxes of a level: formed at the home of the parent.
template <Precision T> BlockMap<double> parent_terms(Context& c, const H2<T>& h, const Weights& weight, int level) {
  struct Task { int x, b; Side s; Mat* out; };
  std::vector<Task> tasks;
  BlockMap<double> term;
  if (level == c.lists.top) return term;
  Exchange ex(c.comm);
  for (int x : c.groups(level - 1))
    for (int b : {0, 1})
      for (Side s : {kRow, kCol}) {
        const auto k = side_key(2 * x + b, s);
        if (c.mine(x)) tasks.push_back({x, b, s, &term[k]});
        ex.add(k, c.owner.home(x), c.owner.home(2 * x + b));
      }
  pfor_each(tasks, [&](const Task& task) {
    const auto [x, b, s, m] = task;
    *m = gram(transfer(h, x, b, s), weight[s][x], 'N');
  });
  ex.run(term, term, c.st.c_build);
  return term;
}
// Terms of all coupling blocks of side s of box x, in ascending order of the partner.
template <Precision T>
Gram far_weight(const Context& c, const H2<T>& h, const Grams& theta, const BlockMap<double>& got,
                const BlockMap<double>& remote, int x, Side s) {
  const int k = h.rank[s][x];
  Gram z(k, k);
  for (int y : c.lists.far[x]) {
    const int i = s == kRow ? x : y, j = s == kRow ? y : x;  // coupling block C(i, j)
    if (c.owner.own(i, j) == c.rank) z.add(weight_term(c, h, theta, got, i, j, s));
    else z.add(unpack_herm(at(remote, key(s == kRow ? Kind::WorkR : Kind::WorkC, i, j))));
  }
  return z;
}
// Weights Z, top-down: the terms of the coupling blocks, then the parent term.  Frees the Grams.  (eq:weight)
template <Precision T> Weights weights(Context& c, const H2<T>& h, Grams theta) {
  Weights weight{std::vector<Gram>(c.tree.nodes()), std::vector<Gram>(c.tree.nodes())};
  for (int l = c.lists.top; l <= c.tree.depth; l++) {
    const BlockMap<double> got = grams_at_owners(c, theta, l), remote = remote_terms(c, h, theta, got, l);
    const BlockMap<double> parent = parent_terms(c, h, weight, l);
    for_sides(c, l, [&](int x, Side s) {
      Gram z = far_weight(c, h, theta, got, remote, x, s);
      if (l > c.lists.top) z.Mat::add(0, 0, at(parent, side_key(x, s)));
      weight[s][x] = std::move(z);
    });
    for (int x : c.homes(l)) theta[kRow][x] = Gram(), theta[kCol][x] = Gram();
  }
  return weight;
}

// New orthonormal bases, bottom-up (eq:trunc).  Result: the basis changes Gamma (eq:basischange).
template <Precision T> Sides<T> truncate(Context& c, H2<T>& h, Weights weight) {
  // Relative cut for the far field of the box, absolute cut for the matrix.  A Gram matrix has no digits below
  // 1e-16: a smaller eps keeps the ranks of the ID.
  const double e2 = c.opt.eps * c.opt.eps, cut = c.absolute_cut(c.opt.eps);
  Sides<T> change = empty_sides<T>(c.tree);
  for (int l = c.tree.depth; l >= c.lists.top; l--) {
    const BlockMap<T> got = from_children(c, change, l);
    for_sides(c, l, [&](int x, Side s) {
      Matrix<T>& u = h.basis[s][x];
      u = l == c.tree.depth ? leaf_basis(h, x, s)
                            : vcat(mul(pick(c, change, got, 2 * x, s), transfer(h, x, 0, s)),
                                   mul(pick(c, change, got, 2 * x + 1, s), transfer(h, x, 1, s)));
      Mat q, r, w;
      qr_thin(in_double(u), q, r);
      std::vector<double> lam;  // ascending
      herm_eig(gram(r, weight[s][x], 'N'), lam, w);
      const int n = int(lam.size());
      int k = 0;
      while (k < n && (e2 < 1e-16 || lam[n - 1 - k] > std::max(e2 * lam[n - 1], cut * cut))) k++;
      Mat wk(n, k, false);
      for (int j = 0; j < k; j++) wk.set(0, j, w.block(0, n - 1 - j, n, 1));
      u = rounded<T>(mul(q, wk));
      change[s][x] = rounded<T>(mul(wk, r, 'C'));
      weight[s][x] = Gram();
    });
  }
  h.order = {};
  return change;
}

// Coupling blocks in the new bases: Gamma_x C Gamma_y^*.  (eq:newcoupling)
template <Precision T> void project_couplings(Context& c, H2<T>& h, const Sides<T>& change) {
  std::vector<BlockTask<T>> tasks;
  BlockMap<T> got;
  Exchange ex(c.comm);
  for (int l = c.lists.top; l <= c.tree.depth; l++) {
    add_to_owners(c, l, ex, side_key);
    for (int x : c.groups(l))
      for (int y : c.lists.far[x])
        if (c.owner.own(x, y) == c.rank) tasks.push_back({x, y, &at(h.coup, key(Kind::Coup, x, y))});
  }
  ex.run([&](std::uint64_t k) -> const Matrix<T>& { return change[y_of(k)][x_of(k)]; }, got, c.st.c_build);
  pfor_each(tasks, [&](const BlockTask<T>& task) {
    const auto [x, y, m] = task;
    *m = mul(mul(pick(c, change, got, x, kRow), *m), pick(c, change, got, y, kCol), 'N', 'C');
  });
}
}  // namespace

// (alg:recompress)
template <Precision T> void recompress(Context& c, H2<T>& h) {
  if (c.lists.top > c.tree.depth) return;
  const Timer timer{c.st.t_recomp};
  Grams theta = basis_grams(c, h);
  Weights weight = weights(c, h, std::move(theta));
  const Sides<T> change = truncate(c, h, std::move(weight));
  project_couplings(c, h, change);
  h.share_ranks(c.comm);
}

template void recompress(Context&, H2<float>&);
template void recompress(Context&, H2<double>&);

}  // namespace ph2
