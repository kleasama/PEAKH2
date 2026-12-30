// Build of the H2-matrix: scaling, nested ID, coupling and near blocks.
#include <algorithm>
#include <atomic>
#include <cmath>

#include "h2.hpp"
#include "threads.hpp"

namespace ph2 {

std::int64_t H2::bytes() const {
  std::int64_t b = 0;
  for (const auto* v : {&u, &v}) for (const Mat& m : *v) b += m.size();
  for (const auto* v : {&near, &coup}) for (const auto& e : *v) b += e.second.size();
  return b * std::int64_t(sizeof(cplx));
}

namespace {
std::vector<int> range(int a, int b) {
  std::vector<int> v(b - a);
  for (int i = a; i < b; i++) v[i - a] = i;
  return v;
}

// D: the largest near entry of each row and column of D A D is about 1.  The rule sees the leaf diagonal blocks
// (`near`) and, for each other near leaf, 1 row and 1 column.  If these show a larger entry than the diagonal
// block (blocks of field pairs can be 0 or tiny), the leaf reads its near blocks in full.  (eq:maxscaling, eq:weakleaf)
void equilibrate(Context& c, const std::vector<int>& leaves, BlockMap& near, std::atomic<std::int64_t>& count) {
  const Tree& t = c.tree;
  const std::int64_t nb = std::int64_t(leaves.size());
  struct Side {
    std::vector<int> at;  // DoFs of the other near leaves
    Mat row, col;         // A(x, at), A(at, x)
    bool weak = true;
  };
  std::vector<Side> side(leaves.size());
  const auto block = [&](std::int64_t b) -> Mat& { return at(near, key(Kind::Near, leaves[b], leaves[b])); };
  std::vector<double> d;
  for (int full : {0, 1}) {
    pfor(nb, [&](std::int64_t b) {
      const int x = leaves[b];
      Side& s = side[b];
      if (!s.weak) return;
      s.at.clear();
      for (int y : c.lists.near[x])
        for (int j = 0; j < (y == x ? 0 : full ? t.size(y) : 1); j++) s.at.push_back(t.beg[y] + (x + j) % t.size(y));
      const auto q = range(t.beg[x], t.end[x]);
      s.row = c.entries(q, s.at, false);
      s.col = c.entries(s.at, q, false);
      count += s.row.size() + s.col.size();
    });
    d.assign(t.n, 1.0);
    for (int step = 0; step < 6; step++) {
      std::vector<double> g(t.n, 0.0);
      pfor(nb, [&](std::int64_t b) {
        const int a = t.beg[leaves[b]], n = t.size(leaves[b]);
        const Mat& m = block(b);
        Side& s = side[b];
        s.weak = false;
        for (int i = 0; i < n; i++) {
          double in = 0, out = 0;
          for (int j = 0; j < n; j++) in = std::max(in, d[a + j] * std::max(std::abs(m(i, j)), std::abs(m(j, i))));
          for (int j = 0; j < s.row.cols(); j++)
            out = std::max(out, d[s.at[j]] * std::max(std::abs(s.row(i, j)), std::abs(s.col(j, i))));
          s.weak = s.weak || in < 0.5 * out;
          const double v = d[a + i] * std::max(in, out);
          g[a + i] = v > 0 ? d[a + i] / std::sqrt(v) : 0;
        }
      });
      MPI_Allreduce(MPI_IN_PLACE, g.data(), int(t.n), MPI_DOUBLE, MPI_SUM, c.comm);
      // An empty row and column gets the factor of the largest entry.
      double lo = 0;
      for (double v : g)
        if (v > 0) lo = lo > 0 ? std::min(lo, v) : v;
      for (double& v : g)
        if (v == 0) v = lo > 0 ? lo : 1;
      d.swap(g);
    }
    int weak = 0;
    for (const Side& s : side) weak = weak || s.weak;
    MPI_Allreduce(MPI_IN_PLACE, &weak, 1, MPI_INT, MPI_MAX, c.comm);
    if (!weak) break;
  }
  c.d = d;
  pfor(nb, [&](std::int64_t b) {
    Mat& m = block(b);
    const double* s = &d[t.beg[leaves[b]]];
    for (int j = 0; j < m.cols(); j++)
      for (int i = 0; i < m.rows(); i++) m(i, j) *= s[i] * s[j];
  });
}

// Coordinates in tree order.
std::vector<double> tree_points(const Context& c) {
  const auto p = c.a.points();
  std::vector<double> x(p.size());
  for (std::int64_t i = 0; i < c.tree.n; i++) std::copy_n(&p[3 * std::size_t(c.tree.perm[i])], 3, &x[3 * std::size_t(i)]);
  return x;
}

// 1 side of 1 box X in the nested ID of a level.
struct IdSide {
  int s;                  // X
  bool col;               // false: rows (u), true: columns (v)
  int want;               // size of the next sample
  std::vector<int> cand;  // candidates C_X: DoFs of a leaf, or the skeletons of the 2 children
  std::vector<int> smp;   // columns: the sample J_X, then the test columns
  int fit = 0, near = 0;  // sizes of the sample and of the near part of the test
  std::vector<int> cut;   // first column of each tile, then the number of columns
  bool open = true;       // no ID has passed the test
  std::uint64_t tile(std::size_t i) const { return key(col ? Kind::WorkV : Kind::WorkU, s, int(i)); }
};

// The sides of a level with their candidates.  The skeletons of the children go to the group of the parent.
std::vector<IdSide> id_sides(Context& c, const H2& h2, int level) {
  const Tree& t = c.tree;
  const bool leaf = level == t.depth;
  const auto boxes = c.groups(level);
  BlockMap got;
  if (!leaf) {
    Exchange ex(c.comm);
    BlockMap src;
    for (int s : boxes) {
      const auto [a, b] = c.owner.group(s);
      for (int ch : {2 * s, 2 * s + 1}) {
        const auto u = key(Kind::SkelU, ch), v = key(Kind::SkelV, ch);
        if (c.mine(ch)) src[u] = pack_ints(h2.su[ch]), src[v] = pack_ints(h2.sv[ch]);
        for (int r = a; r <= b; r++) ex.add(u, c.owner.home(ch), r), ex.add(v, c.owner.home(ch), r);
      }
    }
    ex.run(src, got, c.st.c_build);
    got.merge(src);
  }
  std::vector<IdSide> side;
  for (int s : boxes)
    for (bool col : {false, true}) {
      std::vector<int> cand;
      if (leaf) cand = range(t.beg[s], t.end[s]);
      else
        for (int ch : {2 * s, 2 * s + 1})
          for (int j : unpack_ints(at(got, key(col ? Kind::SkelV : Kind::SkelU, ch)))) cand.push_back(j);
      const double n = double(cand.size()), m = c.opt.sample * std::max(2 * n, n + 64);  // (eq:samplesize)
      side.push_back({s, col, int(std::clamp(m, 1.0, double(t.n))), std::move(cand), {}, 0, 0, {0}, true});
    }
  return side;
}

// Adds the columns of the next sample (alg:sample) and of its test (tab:testcolumns).
void add_columns(const Context& c, const std::vector<double>& xyz, IdSide& w) {
  constexpr int tile = 64;  // columns of a tile
  add_new(w.smp, far_sample(c.tree, c.lists, w.s, w.want));
  w.fit = int(w.smp.size());
  add_new(w.smp, far_nearest(c.tree, c.lists, xyz, w.s, c.opt.check, w.smp));
  w.near = int(w.smp.size()) - w.fit;
  add_new(w.smp, far_random(c.tree, c.lists, w.s, c.opt.check, 2 * w.want + w.col));
  while (w.cut.back() < int(w.smp.size())) w.cut.push_back(std::min(w.cut.back() + tile, int(w.smp.size())));
}

// Evaluates the new columns of the open sides: tile i at group member i mod size.  The home gets all tiles.
void sample_tiles(Context& c, const std::vector<double>& xyz, std::vector<IdSide>& side, BlockMap& tiles,
                  std::atomic<std::int64_t>& count) {
  const Timer timer{c.st.t_sample};
  std::vector<std::size_t> old(side.size());  // number of tiles that exist
  pfor(std::int64_t(side.size()), [&](std::int64_t q) {
    old[q] = side[q].cut.size() - 1;
    if (side[q].open) add_columns(c, xyz, side[q]);
  });
  struct Task { const IdSide* w; std::size_t i; Mat* out; };
  std::vector<Task> tasks;
  BlockMap sent;
  Exchange ex(c.comm);
  for (std::size_t q = 0; q < side.size(); q++)
    for (std::size_t i = old[q]; i + 1 < side[q].cut.size(); i++) {
      const IdSide& w = side[q];
      const auto [a, b] = c.owner.group(w.s);
      const int r = a + int(i) % (b - a + 1);
      if (r == c.rank) tasks.push_back({&w, i, &(c.mine(w.s) ? tiles : sent)[w.tile(i)]});
      ex.add(w.tile(i), r, c.owner.home(w.s));
    }
  pfor_each(tasks, [&](const Task& task) {
    const auto [w, i, out] = task;
    const std::vector<int> j(w->smp.begin() + w->cut[i], w->smp.begin() + w->cut[i + 1]);
    *out = w->col ? c.entries(j, w->cand).adjoint() : c.entries(w->cand, j);
    count += out->size();
  });
  ex.run(sent, tiles, c.st.c_build, &sent);
}

// Test of the ID of f(:, 0..m-1) on the other columns of f.  Each of the first `near` test columns stands for
// itself, the random ones stand for the whole far field.  (eq:idtest)
bool passes(const Mat& f, const RowId& id, int m, int near) {
  constexpr double margin = 10;  // permitted error in units of the cut
  const int n = f.rows(), h = f.cols() - m, r = int(id.piv.size());
  if (h == 0 || n == r) return true;
  Mat e = f.block(0, m, n, h), sk(r, h, false);
  for (int j = 0; j < h; j++)
    for (int i = 0; i < r; i++) sk(i, j) = e(id.piv[i], j);
  gemm('N', 'N', -1.0, id.p, sk, 1.0, e);
  const double rest = h > near ? double(m) / (h - near) : 0;
  double worst = 0;
  for (int i = 0; i < n; i++) {
    double v = 0;
    for (int j = 0; j < h; j++) v += (j < near ? 1 : rest) * std::norm(e(i, j));
    worst = std::max(worst, v);
  }
  return std::sqrt(worst) <= margin * id.cut;
}

// Basis and skeleton of 1 side from its tiles (eq:rank, eq:id); true if the test passes.
bool find_basis(const Context& c, H2& h2, const IdSide& w, const BlockMap& tiles) {
  Mat f(int(w.cand.size()), int(w.smp.size()), false);
  for (std::size_t i = 0; i + 1 < w.cut.size(); i++) f.set(0, w.cut[i], at(tiles, w.tile(i)));
  const double tol = c.opt.eps / c.opt.id_factor;
  RowId id = row_id(f.block(0, 0, f.rows(), w.fit), tol, c.absolute_cut(tol));
  const bool good = passes(f, id, w.fit, w.near);
  std::vector<int>& skel = (w.col ? h2.sv : h2.su)[w.s];
  skel.clear();
  for (int p : id.piv) skel.push_back(w.cand[p]);
  (w.col ? h2.v : h2.u)[w.s] = std::move(id.p);
  return good;
}

// Nested ID of 1 level.  A side that fails the test keeps all its columns and gets 1.5 x the sample.  (alg:id)
void id_level(Context& c, H2& h2, int level, const std::vector<double>& xyz, std::atomic<std::int64_t>& count) {
  std::vector<IdSide> side = id_sides(c, h2, level);
  BlockMap tiles;         // at home: A(cand, smp) of the open sides
  std::vector<int> fail;  // 1 flag for each side of the level, equal on all processes
  const auto flag = [&](const IdSide& w) -> int& { return fail[2 * (w.s - c.tree.first(level)) + w.col]; };
  for (int fails = 1; fails > 0;) {
    sample_tiles(c, xyz, side, tiles, count);
    const Timer timer{c.st.t_id};
    fail.assign(2 * c.tree.count(level), 0);
    pfor_each(side, [&](const IdSide& w) {
      if (w.open && c.mine(w.s)) flag(w) = !find_basis(c, h2, w, tiles);
    });
    if (c.procs > 1) share_max(c.comm, fail);
    fails = int(std::count(fail.begin(), fail.end(), 1));
    c.st.resampled += fails;
    for (IdSide& w : side) {
      w.open = flag(w);
      if (w.open) {
        w.want = int(std::min<std::int64_t>(w.want + w.want / 2 + 1, c.tree.n));
        continue;
      }
      for (std::size_t i = 0; i + 1 < w.cut.size(); i++) tiles.erase(w.tile(i));
      w.cut = {0};
    }
  }
}

// Blocks with the same rows are 1 kernel call: an RWG kernel then computes each triangle pair 1 time.
template <class Rows, class Cols>
void fill_blocks(const Context& c, const std::vector<BlockTask>& tasks, const Rows& rows, const Cols& cols,
                 std::atomic<std::int64_t>& count) {
  constexpr std::size_t most = 6;
  std::vector<std::size_t> cut{0};
  for (std::size_t i = 1; i <= tasks.size(); i++)
    if (i == tasks.size() || tasks[i].x != tasks[cut.back()].x || i - cut.back() == most) cut.push_back(i);
  pfor(std::int64_t(cut.size()) - 1, [&](std::int64_t g) {
    std::vector<int> all;
    for (std::size_t i = cut[g]; i < cut[g + 1]; i++) {
      const auto v = cols(tasks[i].y);
      all.insert(all.end(), v.begin(), v.end());
    }
    const Mat m = c.entries(rows(tasks[cut[g]].x), all);
    count += m.size();
    int j = 0;
    for (std::size_t i = cut[g]; i < cut[g + 1]; i++) {
      const int n = int(cols(tasks[i].y).size());
      *tasks[i].out = m.block(0, j, m.rows(), n);
      j += n;
    }
  });
}
}  // namespace

// (sec:buildorder)
H2 build_h2(Context& c) {
  const Tree& t = c.tree;
  H2 h;
  h.u.resize(t.nodes());
  h.v.resize(t.nodes());
  h.su.resize(t.nodes());
  h.sv.resize(t.nodes());
  std::atomic<std::int64_t> count{0};
  // Diagonal blocks first: their norm is the unit of the absolute thresholds.
  double t0 = MPI_Wtime();
  const auto leaves = c.homes(t.depth);
  std::vector<BlockTask> tasks;
  for (int x : leaves) tasks.push_back({x, x, &h.near[key(Kind::Near, x, x)]});
  const auto dofs = [&](int x) { return range(t.beg[x], t.end[x]); };
  std::fill(c.d.begin(), c.d.end(), 1.0);  // blocks of A; equilibrate() sets D and scales them
  fill_blocks(c, tasks, dofs, dofs, count);
  std::vector<double> nrm(leaves.size());
  if (c.opt.equilibrate) equilibrate(c, leaves, h.near, count);
  pfor(std::int64_t(leaves.size()), [&](std::int64_t i) { nrm[i] = norm2(*tasks[i].out); });
  c.norm = 0;
  for (double v : nrm) c.norm = std::max(c.norm, v);
  MPI_Allreduce(MPI_IN_PLACE, &c.norm, 1, MPI_DOUBLE, MPI_MAX, c.comm);
  c.st.t_near += MPI_Wtime() - t0;
  tasks.clear();
  {
    const auto xyz = tree_points(c);  // 24 N bytes: during the ID only
    for (int l = t.depth; l >= c.lists.top; l--) id_level(c, h, l, xyz, count);
  }
  h.ru.assign(t.nodes(), 0);
  h.rv.assign(t.nodes(), 0);
  for (int x = 1; x < t.nodes(); x++) h.ru[x] = int(h.su[x].size()), h.rv[x] = int(h.sv[x].size());
  share_max(c.comm, h.ru);
  share_max(c.comm, h.rv);

  // Coupling blocks: only skeleton lists travel.  (eq:coupling)
  t0 = MPI_Wtime();
  Exchange ex(c.comm);
  BlockMap sk, got;
  for (int l = c.lists.top; l <= t.depth; l++) {
    for (int x : c.homes(l)) {
      sk[key(Kind::SkelU, x)] = pack_ints(h.su[x]);
      sk[key(Kind::SkelV, x)] = pack_ints(h.sv[x]);
      for (int y : c.lists.far[x]) {
        ex.add(key(Kind::SkelU, x), c.rank, c.owner.own(x, y));
        ex.add(key(Kind::SkelV, x), c.rank, c.owner.own(y, x));
      }
    }
    for (int x : c.groups(l))
      for (int y : c.lists.far[x])
        if (c.owner.own(x, y) == c.rank) {
          tasks.push_back({x, y, &h.coup[key(Kind::Coup, x, y)]});
          ex.add(key(Kind::SkelU, x), c.owner.home(x), c.rank);
          ex.add(key(Kind::SkelV, y), c.owner.home(y), c.rank);
        }
  }
  ex.run(sk, got, c.st.c_build);
  got.merge(sk);
  fill_blocks(
      c, tasks, [&](int x) { return unpack_ints(at(got, key(Kind::SkelU, x))); },
      [&](int y) { return unpack_ints(at(got, key(Kind::SkelV, y))); }, count);
  c.st.t_coup += MPI_Wtime() - t0;
  c.st.entries += count;
  return h;
}

void build_near(Context& c, H2& h) {
  const Tree& t = c.tree;
  const Timer timer{c.st.t_near};
  std::atomic<std::int64_t> count{0};
  std::vector<BlockTask> tasks;
  for (int x : c.homes(t.depth))
    for (int y : c.lists.near[x])
      if (y != x) tasks.push_back({x, y, &h.near[key(Kind::Near, x, y)]});
  const auto dofs = [&](int x) { return range(t.beg[x], t.end[x]); };
  fill_blocks(c, tasks, dofs, dofs, count);
  c.st.entries += count;
}

}  // namespace ph2
