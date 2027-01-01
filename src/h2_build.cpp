// Build of the H2-matrix: scaling, nested ID, coupling and near blocks.
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <utility>

#include "h2.hpp"
#include "sample.hpp"
#include "threads.hpp"

namespace ph2 {

std::int64_t H2::bytes() const {
  std::int64_t b = 0;
  for (const auto& v : basis) for (const Mat& m : v) b += m.size();
  for (const auto* v : {&near, &coup}) for (const auto& e : *v) b += e.second.size();
  return b * std::int64_t(sizeof(cplx));
}
void H2::share_ranks(MPI_Comm comm) {
  for (Side s : {kRow, kCol}) {
    rank[s].clear();
    for (const Mat& m : basis[s]) rank[s].push_back(m.cols());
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
// Tree positions of the DoFs of box x.
std::vector<int> positions(const Tree& t, int x) {
  std::vector<int> v(t.size(x));
  std::iota(v.begin(), v.end(), t.beg[x]);
  return v;
}

// The blocks (x, y) and (y, x), x <= y, of 1 kernel call: an RWG kernel then computes each triangle pair once.  null:
// not a block of this process; the other one goes the same way, so its bits do not depend on the owner map.
struct BothBlocks {
  int x, y;
  Mat *there, *back;
};
// The near blocks (x, x) of this process, or all others.  1 call takes up to 6 boxes y.
void fill_near(Context& c, BlockMap& near, bool diagonal) {
  constexpr int most = 6;
  const auto block = [&](int x, int y) { return c.mine(x) ? &near[key(Kind::Near, x, y)] : nullptr; };
  std::vector<std::vector<BothBlocks>> calls;
  for (int x = c.tree.first(c.tree.depth); x < c.tree.nodes(); x++) {
    int pairs = 0;
    for (int y : c.lists.near[x]) {
      if (y < x || (y == x) != diagonal || !(c.mine(x) || c.mine(y))) continue;
      if (pairs++ % most == 0) calls.emplace_back();
      calls.back().push_back({x, y, block(x, y), diagonal ? nullptr : block(y, x)});
    }
  }
  pfor_each(calls, [&](const std::vector<BothBlocks>& call) {
    const auto own = positions(c.tree, call[0].x);
    Where there{own, {}}, back{{}, own};
    for (const BothBlocks& p : call) {
      const auto other = positions(c.tree, p.y);
      if (p.there) there.cols.insert(there.cols.end(), other.begin(), other.end());
      if (p.back) back.rows.insert(back.rows.end(), other.begin(), other.end());
    }
    const auto [row, col] = c.entries(there, back);
    int i = 0, j = 0;
    for (const BothBlocks& p : call) {
      const int m = int(own.size()), n = c.tree.size(p.y);
      if (p.there) *p.there = row.block(0, j, m, n), j += n;
      if (p.back) *p.back = col.block(i, 0, n, m), i += n;
    }
  });
  for (const auto& call : calls)
    for (const BothBlocks& p : call)
      for (const Mat* m : {p.there, p.back}) c.st.entries += m ? m->size() : 0;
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
  const auto own = positions(t, x);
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
  c.d.assign(c.tree.n, 1.0);  // blocks of A; equilibrate() sets D and scales them
  fill_near(c, h.near, true);
  if (c.opt.equilibrate) equilibrate(c, h.near);
  const auto leaves = c.homes(c.tree.depth);
  std::vector<double> norm(leaves.size());
  pfor(std::int64_t(leaves.size()), [&](std::int64_t i) {
    norm[i] = norm2(at(h.near, key(Kind::Near, leaves[i], leaves[i])));
  });
  c.scale = c.opt.equilibrate ? 1 : 0;  // the largest near entry of a row of D A D is about 1, in any near block
  for (double v : norm) c.scale = std::max(c.scale, v);
  MPI_Allreduce(MPI_IN_PLACE, &c.scale, 1, MPI_DOUBLE, MPI_MAX, c.comm);
}

// Entries that the IDs of a level leave, at home.  A column of a matrix: its number j, then A(skeleton, j), for the
// column side A(j, skeleton)^*.  The j ascend.  (sec:reuse)
struct Kept {
  explicit Kept(int nodes) : upper{std::vector<Mat>(nodes), std::vector<Mat>(nodes)}, far(upper) {}
  std::array<std::vector<Mat>, 2> upper;  // [side][x]: columns in the far field of the parent, for its sample
  std::array<std::vector<Mat>, 2> far;    // [side][x]: columns in the far list of x, for the couplings
};
std::vector<int> numbers(const Mat& kept) {
  std::vector<int> v(kept.cols());
  for (int j = 0; j < kept.cols(); j++) v[j] = int(kept(0, j).real());
  return v;
}
// Place of j in the ascending numbers v, -1: j is not in v.
int place(const std::vector<int>& v, int j) {
  const auto p = std::lower_bound(v.begin(), v.end(), j);
  return p != v.end() && *p == j ? int(p - v.begin()) : -1;
}

// 1 kernel call for a sample: the columns `at` (places in IdBox::smp) of the candidates first .. first + rows - 1.
struct Tile {
  std::array<int, 2> first, rows;  // [side]; rows 0: nothing
  std::vector<int> at;
};
// A box x in the nested ID of a level.  Both sides have the same columns J, so 1 kernel call gives A(C_X, J) and
// A(J, C'_X).
struct IdBox {
  int x;
  int want = 0;                                           // size of the next sample
  std::array<std::vector<int>, 2> cand{};                 // [side]: DoFs of a leaf, or the skeletons of the 2 children
  std::array<int, 2> first{};                             // [side]: number of candidates from the first child
  std::array<std::array<std::vector<int>, 2>, 2> have{};  // [side][child], ascending: its columns in the far field of x
  std::array<bool, 2> open{true, true};                   // [side]: the test has not passed
  std::vector<int> smp{};                                 // columns: the sample J_X, then the test columns
  int fit = 0, single = 0;                                // sizes of the sample and of the test columns with weight 1
  std::vector<Tile> tiles{};                              // all entries that no child has
  std::uint64_t tile(Side s, int i) const { return key(s == kRow ? Kind::WorkR : Kind::WorkC, x, i); }
};

std::uint64_t skeleton_key(int x, Side s) { return key(s == kRow ? Kind::SkelR : Kind::SkelC, x); }
std::uint64_t numbers_key(int x, Side s) { return key(s == kRow ? Kind::SkelR : Kind::SkelC, x, 1); }
std::uint64_t kept_key(int x, Side s) { return key(Kind::Aux, x, s); }
// Message: the skeletons of the children of all boxes of a level and the numbers of the entries that they have, for the
// group of the parent; the entries for its home.
BlockMap from_children(Context& c, const H2& h, Kept& kept, int level) {
  Exchange ex(c.comm);
  BlockMap own, got;
  for (int x : c.groups(level)) {
    const auto [first, last] = c.owner.group(x);
    for (int ch : {2 * x, 2 * x + 1})
      for (Side s : {kRow, kCol}) {
        if (c.mine(ch)) {
          Mat& m = own[kept_key(ch, s)] = std::move(kept.upper[s][ch]);
          own[skeleton_key(ch, s)] = pack_ints(h.skeleton[s][ch]), own[numbers_key(ch, s)] = pack_ints(numbers(m));
        }
        const int from = c.owner.home(ch);
        ex.add(kept_key(ch, s), from, c.owner.home(x));
        for (int p = first; p <= last; p++) ex.add(skeleton_key(ch, s), from, p), ex.add(numbers_key(ch, s), from, p);
      }
  }
  ex.run(own, got, c.st.c_build);
  got.merge(own);
  for (int x : c.groups(level))
    for (int ch : {2 * x, 2 * x + 1})
      for (Side s : {kRow, kCol})
        if (!c.mine(x)) got.erase(kept_key(ch, s));  // they have left
  return got;
}
// The boxes of a level, before the first sample.
std::vector<IdBox> id_boxes(const Context& c, const BlockMap& children, int level) {
  std::vector<IdBox> boxes;
  for (int x : c.groups(level)) {
    IdBox& w = boxes.emplace_back(IdBox{.x = x});
    for (Side s : {kRow, kCol}) {
      if (level == c.tree.depth) {
        w.cand[s] = positions(c.tree, x);
        continue;
      }
      const auto a = unpack_ints(at(children, skeleton_key(2 * x, s)));
      const auto b = unpack_ints(at(children, skeleton_key(2 * x + 1, s)));
      w.first[s] = int(a.size());
      w.cand[s] = a;
      w.cand[s].insert(w.cand[s].end(), b.begin(), b.end());
      for (int ch : {0, 1}) w.have[s][ch] = unpack_ints(at(children, numbers_key(2 * x + ch, s)));
    }
    const double n = double(std::max(w.cand[kRow].size(), w.cand[kCol].size()));
    w.want = int(std::clamp(c.opt.sample * std::max(2 * n, n + 64), 1.0, double(c.tree.n)));  // (eq:samplesize)
  }
  return boxes;
}

// Data of the columns of all boxes.
struct Points {
  std::vector<double> x;  // coordinates in tree order
  Spread spread;
};
// Adds the columns of the next sample (alg:sample) and of its test (tab:testcolumns).  Of the columns nearest to the
// box the first and the third ones are for the test only: in the sample they hide its faults.
void add_columns(const Context& c, const Points& p, IdBox& w, int round) {
  const int count = c.opt.test_columns;
  const auto nearest = [&](const std::vector<int>& skip) {
    return far_nearest(c.tree, c.lists, p.x, w.x, count, skip);
  };
  const auto near = nearest(w.smp);
  auto sample = far_sample(c.tree, c.lists, p.spread, p.x, w.x, w.want);
  std::erase_if(sample, [&](int j) { return std::find(near.begin(), near.end(), j) != near.end(); });
  add_new(w.smp, sample);
  auto skip = w.smp;
  add_new(skip, near);
  add_new(w.smp, nearest(skip));
  w.fit = int(w.smp.size());
  add_new(w.smp, near);
  add_new(w.smp, nearest(w.smp));
  if (count > 0) add_new(w.smp, far_each(c.tree, c.lists, w.x, w.smp, round));
  w.single = int(w.smp.size()) - w.fit;
  add_new(w.smp, far_random(c.tree, c.lists, w.x, count, round));
}
// Tiles for the columns from place `begin`.  A column that 1 child has needs the rows of the other child only.
void add_tiles(IdBox& w, int begin) {
  constexpr int most = 64;                  // columns of a tile
  std::array<std::vector<int>, 16> groups;  // by the missing parts: bit 2 side + child
  for (int q = begin; q < int(w.smp.size()); q++) {
    int missing = 0;
    for (Side s : {kRow, kCol})
      for (int ch : {0, 1})
        if (w.open[s] && place(w.have[s][ch], w.smp[q]) < 0) missing |= 1 << (2 * s + ch);
    groups[missing].push_back(q);
  }
  for (int missing = 1; missing < 16; missing++) {
    Tile tile{};
    for (Side s : {kRow, kCol}) {
      const int part = missing >> 2 * s & 3;  // bits: the first child, the second child
      tile.first[s] = part & 1 ? 0 : w.first[s];
      tile.rows[s] = (part & 2 ? int(w.cand[s].size()) : w.first[s]) - tile.first[s];
    }
    const std::vector<int>& v = groups[missing];
    for (int q = 0; q < int(v.size()) && tile.rows[kRow] + tile.rows[kCol] > 0; q += most) {
      tile.at.assign(v.begin() + q, v.begin() + std::min(q + most, int(v.size())));
      w.tiles.push_back(tile);
    }
  }
}

// Evaluates the new columns of the open sides: tile i at group member i mod size.  The home gets all tiles.
void sample_tiles(Context& c, const Points& p, std::vector<IdBox>& boxes, BlockMap& tiles, int round) {
  const Timer timer{c.st.t_sample};
  std::vector<std::size_t> old(boxes.size());  // number of tiles that exist
  pfor(std::int64_t(boxes.size()), [&](std::int64_t q) {
    IdBox& w = boxes[q];
    old[q] = w.tiles.size();
    const int begin = int(w.smp.size());
    add_columns(c, p, w, round);
    add_tiles(w, begin);
  });
  struct Task { const IdBox* w; const Tile* tile; std::array<Mat*, 2> out; };
  std::vector<Task> tasks;
  BlockMap sent;
  Exchange ex(c.comm);
  for (std::size_t q = 0; q < boxes.size(); q++)
    for (int i = int(old[q]); i < int(boxes[q].tiles.size()); i++) {
      const IdBox& w = boxes[q];
      const auto [a, b] = c.owner.group(w.x);
      const int r = a + i % (b - a + 1);
      Task task{&w, &w.tiles[i], {}};
      for (Side s : {kRow, kCol}) {
        if (w.tiles[i].rows[s] == 0) continue;
        if (r == c.rank) task.out[s] = &(c.mine(w.x) ? tiles : sent)[w.tile(s, i)];
        ex.add(w.tile(s, i), r, c.owner.home(w.x));
      }
      if (r == c.rank) tasks.push_back(task);
    }
  pfor_each(tasks, [&](const Task& task) {
    const auto& [w, tile, out] = task;
    std::vector<int> j;
    for (int q : tile->at) j.push_back(w->smp[q]);
    const auto part = [&, w = w, tile = tile](Side s) {
      const int* p = w->cand[s].data() + tile->first[s];
      return std::vector<int>(p, p + tile->rows[s]);
    };
    auto [row, col] = c.entries({part(kRow), j}, {j, part(kCol)});
    if (out[kRow]) *out[kRow] = std::move(row);
    if (out[kCol]) *out[kCol] = col.adjoint();
  });
  for (const Task& task : tasks)
    for (const Mat* out : task.out)
      if (out) c.st.entries += out->size();
  ex.run(std::move(sent), tiles, c.st.c_build);
}
// A(cand, smp) of a side at home, from its tiles and from the entries of the children.
Mat sampled(const IdBox& w, Side s, const BlockMap& children, const BlockMap& tiles) {
  Mat f(int(w.cand[s].size()), int(w.smp.size()), false);
  for (int i = 0; i < int(w.tiles.size()); i++) {
    const Tile& tile = w.tiles[i];
    if (tile.rows[s] == 0) continue;
    const Mat& m = at(tiles, w.tile(s, i));
    for (int j = 0; j < m.cols(); j++) std::copy_n(m.col(j), m.rows(), f.col(tile.at[j]) + tile.first[s]);
  }
  for (int ch : {0, 1}) {
    const std::vector<int>& have = w.have[s][ch];
    if (have.empty()) continue;
    const Mat& m = at(children, kept_key(2 * w.x + ch, s));
    for (int q = 0; q < f.cols(); q++)
      if (const int j = place(have, w.smp[q]); j >= 0)
        std::copy_n(m.col(j) + 1, m.rows() - 1, f.col(q) + (ch ? w.first[s] : 0));
  }
  return f;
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

// Part of the sample f for Kept: the rows `skeleton` of the columns in the far list of the box, or of the others.
Mat keep(const Context& c, const IdBox& w, const Mat& f, const std::vector<int>& skeleton, bool in_list) {
  const auto& far = c.lists.far[w.x];
  std::vector<std::pair<int, int>> v;  // number, column of f
  for (int q = 0; q < f.cols(); q++) {
    const int j = w.smp[q];
    if (std::any_of(far.begin(), far.end(), [&](int y) { return c.tree.beg[y] <= j && j < c.tree.end[y]; }) == in_list)
      v.emplace_back(j, q);
  }
  std::sort(v.begin(), v.end());
  Mat m(int(skeleton.size()) + 1, int(v.size()), false);
  for (int j = 0; j < m.cols(); j++) {
    m(0, j) = v[j].first;
    for (int i = 1; i < m.rows(); i++) m(i, j) = f(skeleton[i - 1], v[j].second);
  }
  return m;
}
// Basis and skeleton of 1 side from its sample f (eq:rank, eq:id); true if the test passes.
bool find_basis(const Context& c, H2& h, Kept& kept, const IdBox& w, Side side, const Mat& f) {
  const std::vector<int>& cand = w.cand[side];
  const double tol = c.opt.eps / c.opt.id_factor;
  // The floor limits the rows of a sample.  The errors of a smooth vector have 1 phase: they add over all rows and
  // columns of the far block, so a large block needs a lower floor.
  const double rows = double(cand.size()) / c.tree.size(w.x);
  const double cols = std::min(1.0, w.fit / std::max(1.0, double(far_size(c.tree, c.lists, w.x))));
  const double floor = std::min(c.absolute_cut(tol), std::sqrt(rows * cols) * tol * c.scale);
  RowId id = row_id(f.block(0, 0, f.rows(), w.fit), tol, floor);
  if (!passes(f, id, w.fit, w.single)) return false;
  std::vector<int>& skel = h.skeleton[side][w.x];
  for (int p : id.piv) skel.push_back(cand[p]);
  kept.far[side][w.x] = keep(c, w, f, id.piv, true);
  kept.upper[side][w.x] = keep(c, w, f, id.piv, false);
  h.basis[side][w.x] = std::move(id.p);
  if (c.opt.trace) {
    h.columns[side][w.x] = w.smp;
    for (const Tile& tile : w.tiles) h.tiles[side][w.x].push_back(tile.rows[side] * int(tile.at.size()));
  }
  return true;
}

// Nested ID of 1 level.  A side that fails the test keeps all its columns and gets 1.5 x the sample.  (alg:id)
void id_level(Context& c, H2& h, Kept& kept, int level, const Points& p) {
  BlockMap children = level < c.tree.depth ? from_children(c, h, kept, level) : BlockMap();
  std::vector<IdBox> boxes = id_boxes(c, children, level);
  BlockMap tiles;         // at home: the tiles of the open sides
  std::vector<int> fail;  // 1 flag for each side of the level, equal on all processes
  const auto flag = [&](const IdBox& w, Side s) -> int& { return fail[2 * (w.x - c.tree.first(level)) + s]; };
  for (int round = 0, fails = 1; fails > 0; round++) {
    sample_tiles(c, p, boxes, tiles, round);
    const Timer timer{c.st.t_id};
    fail.assign(2 * c.tree.count(level), 0);
    pfor(2 * std::int64_t(boxes.size()), [&](std::int64_t i) {
      const IdBox& w = boxes[i / 2];
      const Side s = Side(i % 2);
      if (!c.mine(w.x) || !w.open[s]) return;
      flag(w, s) = !find_basis(c, h, kept, w, s, sampled(w, s, children, tiles));
      if (flag(w, s)) return;
      for (int q = 0; q < int(w.tiles.size()); q++)
        if (w.tiles[q].rows[s] > 0) at(tiles, w.tile(s, q)) = Mat();
      for (int ch : {0, 1})
        if (!w.have[s][ch].empty()) at(children, kept_key(2 * w.x + ch, s)) = Mat();
    });
    if (c.procs > 1) share_max(c.comm, fail);
    fails = int(std::count(fail.begin(), fail.end(), 1));
    c.st.resampled += fails;
    for (IdBox& w : boxes) {
      for (Side s : {kRow, kCol}) w.open[s] = flag(w, s);
      w.want = int(std::min<std::int64_t>(w.want + w.want / 2 + 1, c.tree.n));
    }
    std::erase_if(boxes, [](const IdBox& w) { return !w.open[kRow] && !w.open[kCol]; });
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

// Coupling block A(i, j).  The 2 samples have a part of its entries.
struct Coupling {
  std::vector<int> i, j;  // row skeleton of x, column skeleton of y
  Mat cols, rows;         // as in Kept: columns in y of the row sample of x, rows in x of the column sample of y
  Where others() const {  // the rows and columns that are in no sample
    const auto without = [](std::vector<int> v, const std::vector<int>& have) {
      std::erase_if(v, [&](int q) { return place(have, q) >= 0; });
      return v;
    };
    return {without(i, numbers(rows)), without(j, numbers(cols))};
  }
  Mat all(const Mat& other) const {
    const auto have_i = numbers(rows), have_j = numbers(cols);
    Mat m(int(i.size()), int(j.size()), false);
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
void couplings(Context& c, H2& h, Kept& kept, int level) {
  const Timer timer{c.st.t_coup};
  const Owner& o = c.owner;
  Exchange ex(c.comm);
  BlockMap own, got;
  std::vector<BothBlocks> tasks;
  add_to_owners(c, level, ex, skeleton_key);
  for (int x : c.homes(level))
    for (Side s : {kRow, kCol}) {
      const Mat m = std::move(kept.far[s][x]);
      const auto v = numbers(m);
      const auto below = [&](int j) { return int(std::lower_bound(v.begin(), v.end(), j) - v.begin()); };
      own[skeleton_key(x, s)] = pack_ints(h.skeleton[s][x]);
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
      Mat* out = &h.coup[key(Kind::Coup, x, y)];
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
      return Coupling{unpack_ints(at(got, skeleton_key(a, kRow))), unpack_ints(at(got, skeleton_key(b, kCol))),
                      std::move(at(got, part_key(a, b, kRow))), std::move(at(got, part_key(b, a, kCol)))};
    };
    const Coupling p = there ? coupling(x, y) : Coupling(), q = back ? coupling(y, x) : Coupling();
    const auto z = c.entries(p.others(), q.others());
    entries[t] = z[0].size() + z[1].size();
    if (there) *there = p.all(z[0]);
    if (back) *back = q.all(z[1]);
  });
  c.st.entries = std::accumulate(entries.begin(), entries.end(), c.st.entries);
}

// Bases, skeletons and couplings, leaves first.
void nested_bases(Context& c, H2& h) {
  for (Side s : {kRow, kCol}) {
    h.basis[s].resize(c.tree.nodes()), h.skeleton[s].resize(c.tree.nodes());
    if (c.opt.trace) h.tiles[s].resize(c.tree.nodes()), h.columns[s].resize(c.tree.nodes());
  }
  const Points p = tree_points(c);  // about 63 N bytes: until the end of this function
  Kept kept(c.tree.nodes());
  for (int l = c.tree.depth; l >= c.lists.top; l--) {
    id_level(c, h, kept, l, p);
    couplings(c, h, kept, l);
  }
  h.share_ranks(c.comm);
}
}  // namespace

// (sec:buildorder)
H2 build_h2(Context& c) {
  H2 h;
  diagonal_blocks(c, h);
  nested_bases(c, h);
  return h;
}

void build_near(Context& c, H2& h) {
  const Timer timer{c.st.t_near};
  fill_near(c, h.near, false);
}

}  // namespace ph2
