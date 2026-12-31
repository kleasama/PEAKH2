// Build of the H2-matrix: scaling, nested ID, coupling and near blocks.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

#include "h2.hpp"
#include "threads.hpp"

namespace ph2 {

std::int64_t H2::bytes() const {
  std::int64_t b = 0;
  for (const auto* v : {&u, &v}) for (const Mat& m : *v) b += m.size();
  for (const auto* v : {&near, &coup}) for (const auto& e : *v) b += e.second.size();
  return b * std::int64_t(sizeof(cplx));
}
void H2::share_ranks(MPI_Comm comm) {
  for (const auto& [rank, basis] : {std::pair(&ru, &u), std::pair(&rv, &v)}) {
    rank->clear();
    for (const Mat& m : *basis) rank->push_back(m.cols());
    share_max(comm, *rank);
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
// Tree positions of the DoFs of box x.
std::vector<int> positions(const Tree& t, int x) {
  std::vector<int> v(t.size(x));
  std::iota(v.begin(), v.end(), t.beg[x]);
  return v;
}

// Blocks of D A D: tree positions rows(x) and cols(y) for the task (x, y).  Up to 6 neighbour tasks with the same x
// are 1 kernel call: an RWG kernel then computes each triangle pair once.
template <class Rows, class Cols>
void fill_blocks(Context& c, const std::vector<BlockTask>& tasks, const Rows& rows, const Cols& cols) {
  constexpr std::size_t most = 6;
  std::vector<std::size_t> begin{0};  // first task of each call, then the number of tasks
  for (std::size_t i = 1; i <= tasks.size(); i++)
    if (i == tasks.size() || tasks[i].x != tasks[begin.back()].x || i - begin.back() == most) begin.push_back(i);
  pfor(std::int64_t(begin.size()) - 1, [&](std::int64_t g) {
    std::vector<int> all;
    for (std::size_t i = begin[g]; i < begin[g + 1]; i++) {
      const auto v = cols(tasks[i].y);
      all.insert(all.end(), v.begin(), v.end());
    }
    const Mat m = c.entries(rows(tasks[begin[g]].x), all);
    int j = 0;
    for (std::size_t i = begin[g]; i < begin[g + 1]; i++) {
      const int n = int(cols(tasks[i].y).size());
      *tasks[i].out = m.block(0, j, m.rows(), n);
      j += n;
    }
  });
  for (const BlockTask& task : tasks) c.st.entries += task.out->size();
}
// Near blocks: all entries of 2 leaves.
void fill_near(Context& c, const std::vector<BlockTask>& tasks) {
  const auto of = [&](int x) { return positions(c.tree, x); };
  fill_blocks(c, tasks, of, of);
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
  v.row = c.raw_entries(positions(t, x), v.at);
  v.col = c.raw_entries(v.at, positions(t, x));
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
void scaling_step(Context& c, const std::vector<int>& leaves, const BlockMap& near, std::vector<NearView>& view) {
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
void equilibrate(Context& c, BlockMap& near) {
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

// Leaf blocks A_xx, then D, then s: the absolute thresholds of the next steps need s.
void diagonal_blocks(Context& c, H2& h) {
  const Timer timer{c.st.t_near};
  std::vector<BlockTask> tasks;
  for (int x : c.homes(c.tree.depth)) tasks.push_back({x, x, &h.near[key(Kind::Near, x, x)]});
  c.d.assign(c.tree.n, 1.0);  // blocks of A; equilibrate() sets D and scales them
  fill_near(c, tasks);
  if (c.opt.equilibrate) equilibrate(c, h.near);
  std::vector<double> norm(tasks.size());
  pfor(std::int64_t(tasks.size()), [&](std::int64_t i) { norm[i] = norm2(*tasks[i].out); });
  c.scale = c.opt.equilibrate ? 1 : 0;  // the largest near entry of a row of D A D is about 1, in any near block
  for (double v : norm) c.scale = std::max(c.scale, v);
  MPI_Allreduce(MPI_IN_PLACE, &c.scale, 1, MPI_DOUBLE, MPI_MAX, c.comm);
}

// 1 side of 1 box x in the nested ID of a level.
struct IdSide {
  int x;
  Side side;
  int want;                        // size of the next sample
  std::vector<int> cand;           // candidates C_X: DoFs of a leaf, or the skeletons of the 2 children
  std::vector<int> smp{};          // columns: the sample J_X, then the test columns
  int fit = 0, single = 0;         // sizes of the sample and of the test columns with weight 1
  std::vector<int> tile_begin{0};  // first column of each tile, then the number of columns
  int tiles() const { return int(tile_begin.size()) - 1; }
  std::uint64_t tile(int i) const { return key(side == kRow ? Kind::WorkR : Kind::WorkC, x, i); }
};

std::uint64_t skeleton_key(int x, Side s) { return key(s == kRow ? Kind::SkelR : Kind::SkelC, x); }
// Message: the skeletons of the children of all boxes of a level, for the group of the parent.
BlockMap child_skeletons(Context& c, const H2& h, int level) {
  Exchange ex(c.comm);
  BlockMap own, got;
  for (int x : c.groups(level)) {
    const auto [first, last] = c.owner.group(x);
    for (int ch : {2 * x, 2 * x + 1}) {
      const auto u = skeleton_key(ch, kRow), v = skeleton_key(ch, kCol);
      if (c.mine(ch)) own[u] = pack_ints(h.su[ch]), own[v] = pack_ints(h.sv[ch]);
      for (int p = first; p <= last; p++) ex.add(u, c.owner.home(ch), p), ex.add(v, c.owner.home(ch), p);
    }
  }
  ex.run(own, got, c.st.c_build);
  got.merge(own);
  return got;
}
std::vector<int> candidates(const Context& c, const BlockMap& skeletons, int x, Side side) {
  if (level_of(x) == c.tree.depth) return positions(c.tree, x);
  std::vector<int> v;
  for (int ch : {2 * x, 2 * x + 1})
    for (int j : unpack_ints(at(skeletons, skeleton_key(ch, side)))) v.push_back(j);
  return v;
}
// The sides of all boxes of a level, before the first sample.
std::vector<IdSide> id_sides(Context& c, const H2& h, int level) {
  const BlockMap skeletons = level < c.tree.depth ? child_skeletons(c, h, level) : BlockMap();
  std::vector<IdSide> sides;
  for (int x : c.groups(level))
    for (Side side : {kRow, kCol}) {
      std::vector<int> cand = candidates(c, skeletons, x, side);
      const double n = double(cand.size()), m = c.opt.sample * std::max(2 * n, n + 64);  // (eq:samplesize)
      const int want = int(std::clamp(m, 1.0, double(c.tree.n)));
      sides.push_back({.x = x, .side = side, .want = want, .cand = std::move(cand)});
    }
  return sides;
}

// Data of the columns of all sides.
struct Points {
  std::vector<double> x;  // coordinates in tree order
  Spread spread;
};
// Adds the columns of the next sample (alg:sample) and of its test (tab:testcolumns).  The nearest columns are for the
// test only: in the sample they hide its faults.
void add_columns(const Context& c, const Points& p, IdSide& w) {
  constexpr int tile = 64;  // columns of a tile
  const auto near = far_nearest(c.tree, c.lists, p.x, w.x, c.opt.test_columns, w.smp);
  auto sample = far_sample(c.tree, c.lists, p.spread, w.x, w.want);
  std::erase_if(sample, [&](int j) { return std::find(near.begin(), near.end(), j) != near.end(); });
  add_new(w.smp, sample);
  w.fit = int(w.smp.size());
  add_new(w.smp, near);
  if (c.opt.test_columns > 0) add_new(w.smp, far_each(c.tree, c.lists, w.x, w.smp));
  w.single = int(w.smp.size()) - w.fit;
  add_new(w.smp, far_random(c.tree, c.lists, w.x, c.opt.test_columns, 2 * w.want + w.side));
  while (w.tile_begin.back() < int(w.smp.size()))
    w.tile_begin.push_back(std::min(w.tile_begin.back() + tile, int(w.smp.size())));
}

// Evaluates the new columns of the sides: tile i at group member i mod size.  The home gets all tiles.
void sample_tiles(Context& c, const Points& p, std::vector<IdSide>& sides, BlockMap& tiles) {
  const Timer timer{c.st.t_sample};
  std::vector<int> old(sides.size());  // number of tiles that exist
  pfor(std::int64_t(sides.size()), [&](std::int64_t q) {
    old[q] = sides[q].tiles();
    add_columns(c, p, sides[q]);
  });
  struct Task { const IdSide* w; int i; Mat* out; };
  std::vector<Task> tasks;
  BlockMap sent;
  Exchange ex(c.comm);
  for (std::size_t q = 0; q < sides.size(); q++)
    for (int i = old[q]; i < sides[q].tiles(); i++) {
      const IdSide& w = sides[q];
      const auto [a, b] = c.owner.group(w.x);
      const int r = a + i % (b - a + 1);
      if (r == c.rank) tasks.push_back({&w, i, &(c.mine(w.x) ? tiles : sent)[w.tile(i)]});
      ex.add(w.tile(i), r, c.owner.home(w.x));
    }
  pfor_each(tasks, [&](const Task& task) {
    const auto [w, i, out] = task;
    const std::vector<int> j(w->smp.begin() + w->tile_begin[i], w->smp.begin() + w->tile_begin[i + 1]);
    *out = w->side == kRow ? c.entries(w->cand, j) : c.entries(j, w->cand).adjoint();
  });
  for (const Task& task : tasks) c.st.entries += task.out->size();
  ex.run(std::move(sent), tiles, c.st.c_build);
}

// Test of the ID of f(:, 0..m-1) on the other columns of f.  Each of the first `single` test columns stands for
// itself, the random ones stand for the whole far field.  (eq:idtest)
bool passes(const Mat& f, const RowId& id, int m, int single) {
  constexpr double margin = 10;  // permitted error in units of the cut
  const int n = f.rows(), h = f.cols() - m, r = int(id.piv.size());
  if (h == 0 || n == r) return true;
  Mat e = f.block(0, m, n, h), sk(r, h, false);
  for (int j = 0; j < h; j++)
    for (int i = 0; i < r; i++) sk(i, j) = e(id.piv[i], j);
  gemm('N', 'N', -1.0, id.p, sk, 1.0, e);
  const double rest = h > single ? double(m) / (h - single) : 0;
  double worst = 0;
  for (int i = 0; i < n; i++) {
    double v = 0;
    for (int j = 0; j < h; j++) v += (j < single ? 1 : rest) * std::norm(e(i, j));
    worst = std::max(worst, v);
  }
  return std::sqrt(worst) <= margin * id.cut;
}

// Basis and skeleton of 1 side from its tiles (eq:rank, eq:id); true if the test passes.
bool find_basis(const Context& c, H2& h, const IdSide& w, const BlockMap& tiles) {
  Mat f(int(w.cand.size()), int(w.smp.size()), false);
  for (int i = 0; i < w.tiles(); i++) f.set(0, w.tile_begin[i], at(tiles, w.tile(i)));
  const double tol = c.opt.eps / c.opt.id_factor;
  // The floor limits the rows of a sample.  The errors of a smooth vector have 1 phase: they add over all rows and
  // columns of the far block, so a large block needs a lower floor.
  const double rows = double(w.cand.size()) / c.tree.size(w.x);
  const double cols = std::min(1.0, w.fit / std::max(1.0, double(far_size(c.tree, c.lists, w.x))));
  const double floor = std::min(c.absolute_cut(tol), std::sqrt(rows * cols) * tol * c.scale);
  RowId id = row_id(f.block(0, 0, f.rows(), w.fit), tol, floor);
  const bool good = passes(f, id, w.fit, w.single);
  std::vector<int>& skel = (w.side == kRow ? h.su : h.sv)[w.x];
  skel.clear();
  for (int p : id.piv) skel.push_back(w.cand[p]);
  h.basis(w.side)[w.x] = std::move(id.p);
  if (c.opt.trace) h.tiles[w.side][w.x] = w.tile_begin;
  return good;
}

// Nested ID of 1 level.  A side that fails the test keeps all its columns and gets 1.5 x the sample.  (alg:id)
void id_level(Context& c, H2& h, int level, const Points& p) {
  std::vector<IdSide> sides = id_sides(c, h, level);
  BlockMap tiles;         // at home: A(cand, smp) of the sides that have not passed
  std::vector<int> fail;  // 1 flag for each side of the level, equal on all processes
  const auto flag = [&](const IdSide& w) -> int& { return fail[2 * (w.x - c.tree.first(level)) + w.side]; };
  for (int fails = 1; fails > 0;) {
    sample_tiles(c, p, sides, tiles);
    const Timer timer{c.st.t_id};
    fail.assign(2 * c.tree.count(level), 0);
    pfor_each(sides, [&](const IdSide& w) {
      if (c.mine(w.x)) flag(w) = !find_basis(c, h, w, tiles);
    });
    if (c.procs > 1) share_max(c.comm, fail);
    fails = int(std::count(fail.begin(), fail.end(), 1));
    c.st.resampled += fails;
    for (const IdSide& w : sides)
      for (int i = 0; !flag(w) && i < w.tiles(); i++) tiles.erase(w.tile(i));
    std::erase_if(sides, [&](const IdSide& w) { return !flag(w); });
    for (IdSide& w : sides) w.want = int(std::min<std::int64_t>(w.want + w.want / 2 + 1, c.tree.n));
  }
}

// Coordinates of process 0: the columns of the ID and of its test must be equal on all processes.
Points tree_points(const Context& c) {
  auto p = c.a.points();
  share_from(c.comm, 0, p);
  std::vector<double> x(p.size());
  for (std::size_t i = 0; i < c.tree.perm.size(); i++)
    std::copy_n(&p[3 * std::size_t(c.tree.perm[i])], 3, &x[3 * i]);
  auto spread = spread_points(c.tree, x);
  return {std::move(x), std::move(spread)};
}

// Bases and skeletons, leaves first.
void nested_bases(Context& c, H2& h) {
  for (auto* v : {&h.u, &h.v}) v->resize(c.tree.nodes());
  for (auto* v : {&h.su, &h.sv}) v->resize(c.tree.nodes());
  if (c.opt.trace)
    for (auto& v : h.tiles) v.resize(c.tree.nodes());
  const Points p = tree_points(c);  // about 31 N bytes: during the ID only
  for (int l = c.tree.depth; l >= c.lists.top; l--) id_level(c, h, l, p);
  h.share_ranks(c.comm);
}

// Coupling blocks A(row skeleton of x, column skeleton of y): only skeleton lists travel.  (eq:coupling)
void couplings(Context& c, H2& h) {
  const Timer timer{c.st.t_coup};
  Exchange ex(c.comm);
  BlockMap own, skel;
  std::vector<BlockTask> tasks;
  for (int l = c.lists.top; l <= c.tree.depth; l++) {
    add_to_owners(c, l, ex, skeleton_key);
    for (int x : c.homes(l)) {
      own[skeleton_key(x, kRow)] = pack_ints(h.su[x]);
      own[skeleton_key(x, kCol)] = pack_ints(h.sv[x]);
    }
    for (int x : c.groups(l))
      for (int y : c.lists.far[x])
        if (c.owner.own(x, y) == c.rank) tasks.push_back({x, y, &h.coup[key(Kind::Coup, x, y)]});
  }
  ex.run(own, skel, c.st.c_build);
  skel.merge(own);
  const auto rows = [&](int x) { return unpack_ints(at(skel, skeleton_key(x, kRow))); };
  const auto cols = [&](int y) { return unpack_ints(at(skel, skeleton_key(y, kCol))); };
  fill_blocks(c, tasks, rows, cols);
}
}  // namespace

// (sec:buildorder)
H2 build_h2(Context& c) {
  H2 h;
  diagonal_blocks(c, h);
  nested_bases(c, h);
  couplings(c, h);
  return h;
}

void build_near(Context& c, H2& h) {
  const Timer timer{c.st.t_near};
  std::vector<BlockTask> tasks;
  for (int x : c.homes(c.tree.depth))
    for (int y : c.lists.near[x])
      if (y != x) tasks.push_back({x, y, &h.near[key(Kind::Near, x, y)]});
  fill_near(c, tasks);
}

}  // namespace ph2
