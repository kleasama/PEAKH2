// Build of the H2-matrix: near blocks and scaling, coupling blocks, order of the steps (build_h2).
#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

#include "h2_id.hpp"
#include "threads.hpp"

namespace ph2 {

template <Precision T> std::int64_t H2<T>::bytes() const {
  std::int64_t b = 0;
  for (const auto& v : basis) for (const Matrix<T>& m : v) b += m.size();
  for (const auto* v : {&near, &coup}) for (const auto& e : *v) b += e.second.size();
  return b * std::int64_t(sizeof(std::complex<T>));
}
template <Precision T> void H2<T>::share_ranks(MPI_Comm comm) {
  for (Side s : {kRow, kCol}) {
    rank[s].clear();
    for (const Matrix<T>& m : basis[s]) rank[s].push_back(m.cols());
    share_max(comm, rank[s]);
  }
}
void add_to_owners(const Context& c, int level, Exchange& ex, std::uint64_t (*key)(int x, Side side)) {
  const Owner& o = c.owner;
  for (int x : c.groups(level))
    for (int y : c.lists.far[x]) {
      // x is a row here and, by list symmetry, a column of (y, x).
      ex.add(key(x, kRow), o.home(x), o.own(x, y));
      ex.add(key(x, kCol), o.home(x), o.own(y, x));
      if (o.own(x, y) == c.rank) ex.add(key(y, kCol), o.home(y), c.rank);
    }
}

namespace {
// The blocks (x, y) and (y, x), x <= y, of 1 kernel call: an RWG kernel then computes each triangle pair once.  null:
// not a block of this process; the other one goes the same way, so its bits do not depend on the owner map.
template <Precision T>
struct BothBlocks {
  int x, y;
  Matrix<T> *there, *back;
};
// The near blocks (x, x) of this process, or all others.  1 call takes up to 6 boxes y.
template <Precision T> void fill_near(Context& c, BlockMap<T>& near, bool diagonal) {
  constexpr int most = 6;
  const auto block = [&](int x, int y) { return c.mine(x) ? &near[key(Kind::Near, x, y)] : nullptr; };
  std::vector<std::vector<BothBlocks<T>>> calls;
  for (int x = c.tree.first(c.tree.depth); x < c.tree.nodes(); x++) {
    int pairs = 0;
    for (int y : c.lists.near[x]) {
      if (y < x || (y == x) != diagonal || !(c.mine(x) || c.mine(y))) continue;
      if (pairs++ % most == 0) calls.emplace_back();
      calls.back().push_back({x, y, block(x, y), diagonal ? nullptr : block(y, x)});
    }
  }
  pfor_each(calls, [&](const std::vector<BothBlocks<T>>& call) {
    const auto own = c.tree.positions(call[0].x);
    Where there{own, {}}, back{{}, own};
    for (const BothBlocks<T>& p : call) {
      const auto other = c.tree.positions(p.y);
      if (p.there) there.cols.insert(there.cols.end(), other.begin(), other.end());
      if (p.back) back.rows.insert(back.rows.end(), other.begin(), other.end());
    }
    const auto [row, col] = c.entries(there, back);
    int i = 0, j = 0;
    for (const BothBlocks<T>& p : call) {
      const int m = int(own.size()), n = c.tree.size(p.y);
      if (p.there) *p.there = rounded<T>(row.block(0, j, m, n)), j += n;
      if (p.back) *p.back = rounded<T>(col.block(i, 0, n, m)), i += n;
    }
  });
  for (const auto& call : calls)
    for (const BothBlocks<T>& p : call)
      for (const Matrix<T>* m : {p.there, p.back}) c.st.entries += m ? m->size() : 0;
}

// What the scaling reads from the row and the column of a leaf x, apart from A_xx.
struct NearView {
  std::vector<int> at;  // DoFs of other near leaves
  Mat row, col;         // A(x, at), A(at, x)
  bool weak = true;     // shows a larger entry than A_xx  (eq:weakleaf)
};
// 1 DoF of each other near leaf, or (all) all its DoFs.
NearView view_near(const Context& c, int x, bool all) {
  const Tree& t = c.tree;
  NearView v;
  for (int y : c.lists.near[x]) {
    const int count = y == x ? 0 : all ? t.size(y) : 1;
    for (int j = 0; j < count; j++) v.at.push_back(t.beg[y] + (x + j) % t.size(y));
  }
  const auto own = t.positions(x);
  auto [row, col] = c.raw_entries({own, v.at}, {v.at, own});
  v.row = std::move(row), v.col = std::move(col);
  return v;
}

// Next d of the leaf x: d_i / sqrt(max_j d_i b_ij d_j), or 0 if the row and the column are empty.  Sets v.weak.
void scale_leaf(const Context& c, int x, const Mat& diagonal, NearView& v, std::vector<double>& next) {
  const std::vector<double>& d = c.d;
  const int beg = c.tree.beg[x], n = diagonal.rows();
  const auto larger = [](cplx a, cplx b) { return std::max(std::abs(a), std::abs(b)); };
  v.weak = false;
  for (int i = 0; i < n; i++) {
    double in = 0, out = 0;  // largest b_ij d_j in A_xx, in the view
    for (int j = 0; j < n; j++) in = std::max(in, d[beg + j] * larger(diagonal(i, j), diagonal(j, i)));
    for (int j = 0; j < v.row.cols(); j++) out = std::max(out, d[v.at[j]] * larger(v.row(i, j), v.col(j, i)));
    v.weak = v.weak || in < 0.5 * out;
    const double largest = d[beg + i] * std::max(in, out);
    next[beg + i] = largest > 0 ? d[beg + i] / std::sqrt(largest) : 0;
  }
}

// 1 step of eq:maxscaling for all leaves.
void scaling_step(Context& c, const std::vector<int>& leaves, const BlockMap<double>& near,
                  std::vector<NearView>& view) {
  std::vector<double> next(c.tree.n, 0.0);
  pfor(std::int64_t(leaves.size()), [&](std::int64_t i) {
    const int x = leaves[i];
    scale_leaf(c, x, at(near, key(Kind::Near, x, x)), view[i], next);
  });
  // At most 1 term of each sum is not 0: exact.
  MPI_Allreduce(MPI_IN_PLACE, next.data(), int(c.tree.n), MPI_DOUBLE, MPI_SUM, c.comm);
  double least = 0;  // an empty row and column gets the factor of the largest entry
  for (double v : next)
    if (v > 0) least = least > 0 ? std::min(least, v) : v;
  for (double& v : next)
    if (v == 0) v = least > 0 ? least : 1;
  c.d.swap(next);
}

// D: the largest near entry of each row and column of D A D is about 1.  The rule sees the leaf diagonal blocks
// (`near`) and, for each other near leaf, 1 row and 1 column.  If these show a larger entry than the diagonal
// block (blocks of field pairs can be 0 or tiny), the leaf reads its near blocks in full.  (eq:maxscaling, eq:weakleaf)
void equilibrate(Context& c, BlockMap<double>& near) {
  const auto leaves = c.homes(c.tree.depth);
  std::vector<NearView> view(leaves.size());
  for (bool all : {false, true}) {
    pfor(std::int64_t(leaves.size()), [&](std::int64_t i) {
      if (view[i].weak) view[i] = view_near(c, leaves[i], all);
    });
    for (const NearView& v : view)
      if (v.weak) c.st.entries += v.row.size() + v.col.size();
    c.d.assign(c.tree.n, 1.0);
    for (int step = 0; step < kScalingSteps; step++) scaling_step(c, leaves, near, view);
    int weak = std::any_of(view.begin(), view.end(), [](const NearView& v) { return v.weak; });
    MPI_Allreduce(MPI_IN_PLACE, &weak, 1, MPI_INT, MPI_MAX, c.comm);
    if (!weak) break;
  }
  pfor_each(leaves, [&](int x) {
    Mat& a = at(near, key(Kind::Near, x, x));
    const double* d = &c.d[c.tree.beg[x]];
    for (int j = 0; j < a.cols(); j++)
      for (int i = 0; i < a.rows(); i++) a(i, j) *= d[i] * d[j];
  });
}

// Leaf blocks A_xx, then D, then s: the absolute thresholds of the next steps need s.  In double until they are scaled.
template <Precision T> void diagonal_blocks(Context& c, H2<T>& h) {
  const Timer timer{c.st.t_near};
  c.d.assign(c.tree.n, 1.0);  // blocks of A; equilibrate() sets D and scales them
  BlockMap<double> near;
  fill_near(c, near, true);
  if (c.opt.equilibrate) equilibrate(c, near);
  const auto leaves = c.homes(c.tree.depth);
  std::vector<double> norm(leaves.size());
  pfor(std::int64_t(leaves.size()), [&](std::int64_t i) {
    norm[i] = norm2(at(near, key(Kind::Near, leaves[i], leaves[i])));
  });
  c.scale = c.opt.equilibrate ? 1 : 0;  // the largest near entry of a row of D A D is about 1, in any near block
  for (double v : norm) c.scale = std::max(c.scale, v);
  MPI_Allreduce(MPI_IN_PLACE, &c.scale, 1, MPI_DOUBLE, MPI_MAX, c.comm);
  // Single without equilibrate(): D is 1 power of 2, which brings the entries into the range of single; s: 1/2 to 4.
  if (std::same_as<T, float> && !c.opt.equilibrate && c.scale > 0) {
    const double d = std::exp2(-std::ilogb(c.scale) / 2);
    c.d.assign(c.tree.n, d), c.scale *= d * d;
    for (auto& [k, m] : near)
      for (std::int64_t i = 0; i < m.size(); i++) m.data()[i] *= d * d;
  }
  for (auto& [k, m] : near) h.near[k] = rounded<T>(std::move(m));
}

// Coupling block A(i, j).  The 2 samples have a part of its entries.
template <Precision T>
struct Coupling {
  std::vector<int> i, j;  // row skeleton of x, column skeleton of y
  Matrix<T> cols, rows;   // as in Kept: columns in y of the row sample of x, rows in x of the column sample of y
  Where others() const {  // the rows and columns that are in no sample
    const auto without = [](std::vector<int> v, const std::vector<int>& have) {
      std::erase_if(v, [&](int q) { return place(have, q) >= 0; });
      return v;
    };
    return {without(i, numbers(rows)), without(j, numbers(cols))};
  }
  Matrix<T> all(const Matrix<T>& other) const {
    const auto have_i = numbers(rows), have_j = numbers(cols);
    Matrix<T> m(int(i.size()), int(j.size()), false);
    for (int b = 0, q = 0; b < m.cols(); b++) {
      const int known = place(have_j, j[b]);
      for (int a = 0, p = 0; a < m.rows(); a++) {
        const int row = place(have_i, i[a]);
        m(a, b) = known >= 0 ? cols(a + 1, known) : row >= 0 ? std::conj(rows(b + 1, row)) : other(p++, q);
      }
      q += known < 0;
    }
    return m;
  }
};
std::uint64_t part_key(int x, int y, Side s) { return key(s == kRow ? Kind::WorkR : Kind::WorkC, x, y); }
// Coupling blocks A(row skeleton of x, column skeleton of y) of a level.  Messages to the owner: the skeletons and the
// entries that the 2 samples have; the kernel gives the others.  (eq:coupling)
template <Precision T> void couplings(Context& c, H2<T>& h, Kept<T>& kept, int level) {
  const Timer timer{c.st.t_coup};
  const Owner& o = c.owner;
  Exchange ex(c.comm);
  BlockMap<T> own, got;
  std::vector<BothBlocks<T>> tasks;
  add_to_owners(c, level, ex, skeleton_key);
  for (int x : c.homes(level))
    for (Side s : {kRow, kCol}) {
      const Matrix<T> m = std::move(kept.far[s][x]);
      const auto v = numbers(m);
      const auto below = [&](int j) { return int(std::lower_bound(v.begin(), v.end(), j) - v.begin()); };
      own[skeleton_key(x, s)] = pack_ints<T>(h.skeleton[s][x]);
      for (int y : c.lists.far[x]) {
        const int a = below(c.tree.beg[y]), b = below(c.tree.end[y]);
        own[part_key(x, y, s)] = m.block(0, a, m.rows(), b - a);
      }
    }
  for (int x : c.groups(level))
    for (int y : c.lists.far[x]) {
      ex.add(part_key(x, y, kRow), o.home(x), o.own(x, y)), ex.add(part_key(x, y, kCol), o.home(x), o.own(y, x));
      if (o.own(x, y) != c.rank) continue;
      ex.add(part_key(y, x, kCol), o.home(y), c.rank);
      Matrix<T>* out = &h.coup[key(Kind::Coup, x, y)];
      const bool both = o.own(y, x) == c.rank;
      if (x < y) tasks.push_back({x, y, out, both ? &h.coup[key(Kind::Coup, y, x)] : nullptr});
      else if (!both) tasks.push_back({y, x, nullptr, out});
    }
  ex.run(own, got, c.st.c_build);
  got.merge(own);
  std::vector<std::int64_t> entries(tasks.size());
  pfor(std::int64_t(tasks.size()), [&](std::int64_t t) {
    const auto [x, y, there, back] = tasks[t];
    const auto coupling = [&](int a, int b) {
      return Coupling<T>{unpack_ints(at(got, skeleton_key(a, kRow))), unpack_ints(at(got, skeleton_key(b, kCol))),
                         std::move(at(got, part_key(a, b, kRow))), std::move(at(got, part_key(b, a, kCol)))};
    };
    const Coupling<T> p = there ? coupling(x, y) : Coupling<T>(), q = back ? coupling(y, x) : Coupling<T>();
    auto z = c.entries(p.others(), q.others());
    entries[t] = z[0].size() + z[1].size();
    if (there) *there = p.all(rounded<T>(std::move(z[0])));
    if (back) *back = q.all(rounded<T>(std::move(z[1])));
  });
  c.st.entries = std::accumulate(entries.begin(), entries.end(), c.st.entries);
}

// Bases, skeletons and couplings, leaves first.
template <Precision T> void nested_bases(Context& c, H2<T>& h) {
  for (Side s : {kRow, kCol}) {
    h.basis[s].resize(c.tree.nodes()), h.order[s].resize(c.tree.nodes()), h.skeleton[s].resize(c.tree.nodes());
    if (c.opt.trace) h.tiles[s].resize(c.tree.nodes()), h.columns[s].resize(c.tree.nodes());
  }
  const Points p = tree_points(c);  // about 63 N bytes: until the end of this function
  Kept<T> kept(c.tree.nodes());
  for (int l = c.tree.depth; l >= c.lists.top; l--) {
    id_level(c, h, kept, l, p);
    couplings(c, h, kept, l);
  }
  h.share_ranks(c.comm);
}
}  // namespace

// (sec:buildorder)
template <Precision T> H2<T> build_h2(Context& c) {
  H2<T> h;
  diagonal_blocks(c, h);
  nested_bases(c, h);
  return h;
}

template <Precision T> void build_near(Context& c, H2<T>& h) {
  const Timer timer{c.st.t_near};
  std::int64_t entries = 0;
  for (int x : c.homes(c.tree.depth))
    for (int y : c.lists.near[x])
      if (y != x) entries += std::int64_t(c.tree.size(x)) * c.tree.size(y);
  mem::make_room(entries * std::int64_t(sizeof(std::complex<T>)));
  fill_near(c, h.near, false);
}

#define PH2_INSTANTIATE(T)                \
  template struct H2<T>;                  \
  template H2<T> build_h2(Context&);      \
  template void build_near(Context&, H2<T>&);
PH2_INSTANTIATE(float)
PH2_INSTANTIATE(double)

}  // namespace ph2
