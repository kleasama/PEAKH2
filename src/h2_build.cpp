#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cmath>

#include "h2.hpp"

namespace ph2 {

Context::Context(const Kernel& k, const Options& o, MPI_Comm user) : a(k), opt(o) {
  const double t0 = MPI_Wtime();
  MPI_Comm_size(user, &procs);
  together(user, [&] { set_up(); });
  MPI_Comm_dup(user, &comm);
  MPI_Comm_rank(comm, &rank);
  st.t_symbolic = MPI_Wtime() - t0;
}
void Context::set_up() {
  const Options& o = opt;
  const auto need = [](bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(what);
  };
  need(o.eps > 0 && o.eps < 1, "Options: eps");
  need(o.eta > 0, "Options: eta");
  need(o.nleaf >= 1, "Options: nleaf");
  need(o.id_factor >= 1, "Options: id_factor");
  need(o.sample > 0, "Options: sample");
  need(o.check >= 0, "Options: check");
  need(o.gap >= 0, "Options: gap");
  need(o.guard >= 1e-12 && o.guard <= 1, "Options: guard");
  need(o.screen >= 0, "Options: screen");
  need(o.root_tile >= 1, "Options: root_tile");
  const auto p = a.points();
  need(std::int64_t(p.size()) == 3 * std::int64_t(a.size()), "Kernel: points() needs 3 x size() numbers");
  need(std::all_of(p.begin(), p.end(), [](double v) { return std::isfinite(v); }), "Kernel: a point is not finite");
  tree = build_tree(p, {o.nleaf, o.gap});
  need(tree.nodes() < 1 << 29, "Context: too many boxes");
  lists = build_lists(tree, o.eta);
  owner = build_owner(tree, lists, procs);
  scale.assign(tree.n, 1.0);
}
Context::~Context() {
  int over = 0;
  MPI_Finalized(&over);
  if (!over && comm != MPI_COMM_NULL) MPI_Comm_free(&comm);
}
std::vector<int> Context::homes(int level) const {
  std::vector<int> v;
  for (int x = tree.first(level); x < 2 * tree.first(level); x++)
    if (mine(x)) v.push_back(x);
  return v;
}
std::vector<int> Context::groups(int level) const {
  std::vector<int> v;
  for (int x = tree.first(level); x < 2 * tree.first(level); x++)
    if (owner.in_group(rank, x)) v.push_back(x);
  return v;
}
std::pair<int, int> Context::local_range() const {
  const auto h = homes(tree.depth);
  if (h.empty()) return {0, 0};
  return {tree.beg[h.front()], tree.end[h.back()]};
}
Mat Context::entries(const std::vector<int>& rows, const std::vector<int>& cols, bool scaled) const {
  std::vector<int> r(rows.size()), q(cols.size());
  for (std::size_t i = 0; i < r.size(); i++) r[i] = tree.perm[rows[i]];
  for (std::size_t i = 0; i < q.size(); i++) q[i] = tree.perm[cols[i]];
  Mat m(int(r.size()), int(q.size()));
  if (m.empty()) return m;
  (memory ? *memory : a).block(r, q, m);
  for (int j = 0; j < m.cols(); j++)
    for (int i = 0; i < m.rows(); i++) {
      if (!std::isfinite(m(i, j).real()) || !std::isfinite(m(i, j).imag()))
        throw std::runtime_error("entry (" + std::to_string(r[i]) + ", " + std::to_string(q[j]) + ") is not finite");
      if (scaled) m(i, j) *= scale[rows[i]] * scale[cols[j]];
    }
  return m;
}

std::int64_t H2::bytes() const {
  std::int64_t b = 0;
  for (const auto* v : {&u, &v}) for (const Mat& m : *v) b += m.size();
  for (const auto* v : {&near, &coup}) for (const auto& e : *v) b += e.second.size();
  return b * std::int64_t(sizeof(cplx));
}

namespace {
// Absolute cut of the ID and of the truncation: kFloor x tolerance x s.  (eq:rank, eq:trunc)
constexpr double kFloor = 0.02;

std::vector<int> range(int a, int b) {
  std::vector<int> v(b - a);
  for (int i = a; i < b; i++) v[i - a] = i;
  return v;
}
const Mat& at(const BlockMap& m, std::uint64_t k) {
  const auto it = m.find(k);
  if (it == m.end()) throw std::logic_error("block " + std::to_string(k) + " is missing");
  return it->second;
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
  const auto block = [&](std::int64_t b) -> Mat& { return near.at(key(Kind::Near, leaves[b], leaves[b])); };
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
  c.scale = d;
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
    ex.run([&](std::uint64_t k) -> const Mat& { return at(src, k); }, got, c.st.c_build);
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
  pfor(std::int64_t(tasks.size()), [&](std::int64_t q) {
    const auto [w, i, out] = tasks[q];
    const std::vector<int> j(w->smp.begin() + w->cut[i], w->smp.begin() + w->cut[i + 1]);
    *out = w->col ? c.entries(j, w->cand).adjoint() : c.entries(w->cand, j);
    count += out->size();
  });
  ex.run([&](std::uint64_t k) -> const Mat& { return at(sent, k); }, tiles, c.st.c_build, &sent);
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
  RowId id = row_id(f.block(0, 0, f.rows(), w.fit), tol, kFloor * tol * c.st.scale);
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
    const double t0 = MPI_Wtime();
    sample_tiles(c, xyz, side, tiles, count);
    const double t1 = MPI_Wtime();
    c.st.t_sample += t1 - t0;
    fail.assign(2 * c.tree.count(level), 0);
    pfor(std::int64_t(side.size()), [&](std::int64_t q) {
      const IdSide& w = side[q];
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
    c.st.t_id += MPI_Wtime() - t1;
  }
}

// Blocks with the same rows are 1 kernel call: an RWG kernel then computes each triangle pair 1 time.
struct BlockTask {
  int x, y;
  Mat* out;
};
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
  // Diagonal blocks first: their norm is the scale of the absolute thresholds.
  double t0 = MPI_Wtime();
  const auto leaves = c.homes(t.depth);
  std::vector<BlockTask> tasks;
  for (int x : leaves) tasks.push_back({x, x, &h.near[key(Kind::Near, x, x)]});
  const auto dofs = [&](int x) { return range(t.beg[x], t.end[x]); };
  std::fill(c.scale.begin(), c.scale.end(), 1.0);  // blocks of A; equilibrate() sets D and scales them
  fill_blocks(c, tasks, dofs, dofs, count);
  std::vector<double> nrm(leaves.size());
  if (c.opt.equilibrate) equilibrate(c, leaves, h.near, count);
  pfor(std::int64_t(leaves.size()), [&](std::int64_t i) { nrm[i] = norm2(*tasks[i].out); });
  c.st.scale = 0;
  for (double v : nrm) c.st.scale = std::max(c.st.scale, v);
  MPI_Allreduce(MPI_IN_PLACE, &c.st.scale, 1, MPI_DOUBLE, MPI_MAX, c.comm);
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
  ex.run([&](std::uint64_t k) -> const Mat& { return at(sk, k); }, got, c.st.c_build);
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
  const double t0 = MPI_Wtime();
  std::atomic<std::int64_t> count{0};
  std::vector<BlockTask> tasks;
  for (int x : c.homes(t.depth))
    for (int y : c.lists.near[x])
      if (y != x) tasks.push_back({x, y, &h.near[key(Kind::Near, x, y)]});
  const auto dofs = [&](int x) { return range(t.beg[x], t.end[x]); };
  fill_blocks(c, tasks, dofs, dofs, count);
  c.st.t_near += MPI_Wtime() - t0;
  c.st.entries += count;
}

// Parts of recompress().  Side s = 0: rows (U, E), s = 1: columns (V, F).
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
  pfor(std::int64_t(v.size()), [&](std::int64_t i) { *v[i] = unpack_herm(*v[i]); });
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
  pfor(std::int64_t(tasks.size()), [&](std::int64_t i) {
    const auto [x, y, s, m] = tasks[i];
    *m = pack_herm(weight_term(c, h, gram, got, x, y, s));
  });
  ex.run([&](std::uint64_t k) -> const Mat& { return at(out, k); }, in, c.st.c_build, &out);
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
  pfor(std::int64_t(tasks.size()), [&](std::int64_t i) {
    const auto [x, b, s, m] = tasks[i];
    const Mat e = transfer(h, x, b, s);
    *m = mul(mul(e, weight[s][x]), e, 'N', 'C');
  });
  ex.run([&](std::uint64_t k) -> const Mat& { return at(term, k); }, term, c.st.c_build);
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
  const double e2 = c.opt.eps * c.opt.eps, cut = kFloor * c.opt.eps * c.st.scale;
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
        if (c.owner.own(x, y) == c.rank) tasks.push_back({x, y, &h.coup.at(key(Kind::Coup, x, y))});
  }
  ex.run([&](std::uint64_t k) -> const Mat& { return change[y_of(k)][x_of(k)]; }, got, c.st.c_build);
  pfor(std::int64_t(tasks.size()), [&](std::int64_t i) {
    const auto [x, y, m] = tasks[i];
    *m = mul(mul(pick(c, change, got, x, 0), *m), pick(c, change, got, y, 1), 'N', 'C');
  });
}
}  // namespace

// (alg:recompress)
void recompress(Context& c, H2& h) {
  if (c.lists.top > c.tree.depth) return;
  const double t0 = MPI_Wtime();
  Sides gram = basis_grams(c, h);
  Sides weight = weights(c, h, std::move(gram));
  const Sides change = truncate(c, h, std::move(weight));
  project_couplings(c, h, change);
  for (int x = 1; x < c.tree.nodes(); x++) h.ru[x] = h.u[x].cols(), h.rv[x] = h.v[x].cols();
  share_max(c.comm, h.ru);
  share_max(c.comm, h.rv);
  c.st.t_recomp += MPI_Wtime() - t0;
}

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
    const auto b = c.homes(l);
    pfor(std::int64_t(b.size()), [&](std::int64_t i) {
      const int p = b[i];
      up[p] = mul(h.v[p], l == t.depth ? x.block(t.beg[p] - off, 0, t.size(p), nr) : vcat(in(2 * p), in(2 * p + 1)), 'C');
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
  pfor(std::int64_t(tasks.size()), [&](std::int64_t i) {
    const auto [p, y, m] = tasks[i];
    *m = mul(at(h.coup, key(Kind::Coup, p, y)), c.mine(y) ? up[y] : at(src, key(Kind::Vec, y)));
  });
  back.run([&](std::uint64_t k) -> const Mat& { return at(part, k); }, part, cs);
  Mat out(x.rows(), nr);
  for (int l = top; l <= t.depth; l++) {
    BlockMap got;
    if (l > top) {
      Exchange dn(c.comm);
      for (int p : c.groups(l - 1))
        for (int ch : {2 * p, 2 * p + 1}) dn.add(key(Kind::Vec, ch), o.home(p), o.home(ch));
      dn.run([&](std::uint64_t k) -> const Mat& { return down[x_of(k)]; }, got, cs);
    }
    const auto b = c.homes(l);
    pfor(std::int64_t(b.size()), [&](std::int64_t i) {
      const int p = b[i];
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
  const auto b = c.homes(t.depth);
  pfor(std::int64_t(b.size()), [&](std::int64_t i) {
    const int p = b[i];
    Mat y(t.size(p), nr);
    for (int q : c.lists.near[p]) gemm('N', 'N', 1.0, at(h.near, key(Kind::Near, p, q)), at(src, key(Kind::Chunk, q)), 1.0, y);
    out.add(t.beg[p] - off, 0, y);
  });
  return out;
}

}  // namespace ph2
