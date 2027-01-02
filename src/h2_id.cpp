#include "h2_id.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "threads.hpp"

namespace ph2 {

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

template <Precision T> std::vector<int> numbers(const Matrix<T>& kept) {
  std::vector<int> v(kept.cols());
  for (int j = 0; j < kept.cols(); j++) v[j] = to_int(kept(0, j));
  return v;
}
int place(const std::vector<int>& v, int j) {
  const auto p = std::lower_bound(v.begin(), v.end(), j);
  return p != v.end() && *p == j ? int(p - v.begin()) : -1;
}
std::uint64_t skeleton_key(int x, Side s) { return key(s == kRow ? Kind::SkelR : Kind::SkelC, x); }

namespace {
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

std::uint64_t numbers_key(int x, Side s) { return key(s == kRow ? Kind::SkelR : Kind::SkelC, x, 1); }
std::uint64_t kept_key(int x, Side s) { return key(Kind::Aux, x, s); }
// Message: the skeletons of the children of all boxes of a level and the numbers of the entries that they have, for the
// group of the parent; the entries for its home.
template <Precision T> BlockMap<T> from_children(Context& c, const H2<T>& h, Kept<T>& kept, int level) {
  Exchange ex(c.comm);
  BlockMap<T> own, got;
  for (int x : c.groups(level)) {
    const auto [first, last] = c.owner.group(x);
    for (int ch : {2 * x, 2 * x + 1})
      for (Side s : {kRow, kCol}) {
        if (c.mine(ch)) {
          Matrix<T>& m = own[kept_key(ch, s)] = std::move(kept.upper[s][ch]);
          own[skeleton_key(ch, s)] = pack_ints<T>(h.skeleton[s][ch]);
          own[numbers_key(ch, s)] = pack_ints<T>(numbers(m));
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
template <Precision T> std::vector<IdBox> id_boxes(const Context& c, const BlockMap<T>& children, int level) {
  std::vector<IdBox> boxes;
  for (int x : c.groups(level)) {
    IdBox& w = boxes.emplace_back(IdBox{.x = x});
    for (Side s : {kRow, kCol}) {
      if (level == c.tree.depth) {
        w.cand[s] = c.tree.positions(x);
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
template <Precision T>
void sample_tiles(Context& c, const Points& p, std::vector<IdBox>& boxes, BlockMap<T>& tiles, int round) {
  const Timer timer{c.st.t_sample};
  std::vector<std::size_t> old(boxes.size());  // number of tiles that exist
  pfor(std::int64_t(boxes.size()), [&](std::int64_t q) {
    IdBox& w = boxes[q];
    old[q] = w.tiles.size();
    const int begin = int(w.smp.size());
    add_columns(c, p, w, round);
    add_tiles(w, begin);
  });
  struct Task { const IdBox* w; const Tile* tile; std::array<Matrix<T>*, 2> out; };
  std::vector<Task> tasks;
  BlockMap<T> sent;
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
    if (out[kRow]) *out[kRow] = rounded<T>(std::move(row));
    if (out[kCol]) *out[kCol] = rounded<T>(col.adjoint());
  });
  for (const Task& task : tasks)
    for (const Matrix<T>* out : task.out)
      if (out) c.st.entries += out->size();
  ex.run(std::move(sent), tiles, c.st.c_build);
}
// A(cand, smp) of a side at home, from its tiles and from the entries of the children.
template <Precision T>
Matrix<T> sampled(const IdBox& w, Side s, const BlockMap<T>& children, const BlockMap<T>& tiles) {
  Matrix<T> f(int(w.cand[s].size()), int(w.smp.size()), false);
  for (int i = 0; i < int(w.tiles.size()); i++) {
    const Tile& tile = w.tiles[i];
    if (tile.rows[s] == 0) continue;
    const Matrix<T>& m = at(tiles, w.tile(s, i));
    for (int j = 0; j < m.cols(); j++) std::copy_n(m.col(j), m.rows(), f.col(tile.at[j]) + tile.first[s]);
  }
  for (int ch : {0, 1}) {
    const std::vector<int>& have = w.have[s][ch];
    if (have.empty()) continue;
    const Matrix<T>& m = at(children, kept_key(2 * w.x + ch, s));
    for (int q = 0; q < f.cols(); q++)
      if (const int j = place(have, w.smp[q]); j >= 0)
        std::copy_n(m.col(j) + 1, m.rows() - 1, f.col(q) + (ch ? w.first[s] : 0));
  }
  return f;
}

// Test of the ID of f(:, 0..m-1) on the other columns of f.  Each of the first `single` test columns stands for
// itself, the random ones stand for the whole far field.  (eq:idtest)
template <Precision T> bool passes(const Matrix<T>& f, const RowId<T>& id, int m, int single) {
  constexpr double margin = 10;  // permitted error in units of the cut
  const int n = f.rows(), h = f.cols() - m, r = int(id.piv.size());
  if (h == 0 || n == r) return true;
  Matrix<T> e(n - r, h, false), sk(r, h, false);
  for (int j = 0; j < h; j++)
    for (int i = 0; i < n; i++) (i < r ? sk(i, j) : e(i - r, j)) = f(id.order[i], m + j);
  gemm('N', 'N', -1.0, id.rest, sk, 1.0, e);
  const double rest = h > single ? double(m) / (h - single) : 0;
  double worst = 0;
  for (int i = 0; i < n - r; i++) {
    double v = 0;
    for (int j = 0; j < h; j++) v += (j < single ? 1 : rest) * std::norm(cplx(e(i, j)));
    worst = std::max(worst, v);
  }
  return std::sqrt(worst) <= margin * id.cut;
}

// Part of the sample f for Kept: the rows `skeleton` of the columns in the far list of the box, or of the others.
template <Precision T>
Matrix<T> keep(const Context& c, const IdBox& w, const Matrix<T>& f, const std::vector<int>& skeleton, bool in_list) {
  const auto& far = c.lists.far[w.x];
  std::vector<std::pair<int, int>> v;  // number, column of f
  for (int q = 0; q < f.cols(); q++) {
    const int j = w.smp[q];
    if (std::any_of(far.begin(), far.end(), [&](int y) { return c.tree.beg[y] <= j && j < c.tree.end[y]; }) == in_list)
      v.emplace_back(j, q);
  }
  std::sort(v.begin(), v.end());
  Matrix<T> m(int(skeleton.size()) + 1, int(v.size()), false);
  for (int j = 0; j < m.cols(); j++) {
    m(0, j) = int_entry<T>(v[j].first);
    for (int i = 1; i < m.rows(); i++) m(i, j) = f(skeleton[i - 1], v[j].second);
  }
  return m;
}
// Basis and skeleton of 1 side from its sample f (eq:rank, eq:id); true if the test passes.
template <Precision T>
bool find_basis(const Context& c, H2<T>& h, Kept<T>& kept, const IdBox& w, Side side, const Matrix<T>& f) {
  const std::vector<int>& cand = w.cand[side];
  const double tol = c.opt.eps / c.opt.id_factor;
  // The floor limits the rows of a sample.  The errors of a smooth vector have 1 phase: they add over all rows and
  // columns of the far block, so a large block needs a lower floor.
  const double rows = double(cand.size()) / c.tree.size(w.x);
  const double cols = std::min(1.0, w.fit / std::max(1.0, double(far_size(c.tree, c.lists, w.x))));
  const double floor = std::min(c.absolute_cut(tol), std::sqrt(rows * cols) * tol * c.scale);
  RowId<T> id = row_id(f.block(0, 0, f.rows(), w.fit), tol, floor);
  if (!passes(f, id, w.fit, w.single)) return false;
  std::vector<int>& skel = h.skeleton[side][w.x];
  for (int p : id.piv) skel.push_back(cand[p]);
  kept.far[side][w.x] = keep(c, w, f, id.piv, true);
  kept.upper[side][w.x] = keep(c, w, f, id.piv, false);
  h.order[side][w.x] = std::move(id.order);
  h.basis[side][w.x] = std::move(id.rest);
  if (c.opt.trace) {
    h.columns[side][w.x] = w.smp;
    for (const Tile& tile : w.tiles) h.tiles[side][w.x].push_back(tile.rows[side] * int(tile.at.size()));
  }
  return true;
}
}  // namespace

// Nested ID of 1 level.  A side that fails the test keeps all its columns and gets 1.5 x the sample.
template <Precision T> void id_level(Context& c, H2<T>& h, Kept<T>& kept, int level, const Points& p) {
  BlockMap<T> children = level < c.tree.depth ? from_children(c, h, kept, level) : BlockMap<T>();
  std::vector<IdBox> boxes = id_boxes(c, children, level);
  BlockMap<T> tiles;      // at home: the tiles of the open sides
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
        if (w.tiles[q].rows[s] > 0) at(tiles, w.tile(s, q)) = {};
      for (int ch : {0, 1})
        if (!w.have[s][ch].empty()) at(children, kept_key(2 * w.x + ch, s)) = {};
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

#define PH2_INSTANTIATE(T)                                 \
  template std::vector<int> numbers(const Matrix<T>&);     \
  template void id_level(Context&, H2<T>&, Kept<T>&, int, const Points&);
PH2_INSTANTIATE(float)
PH2_INSTANTIATE(double)

}  // namespace ph2
