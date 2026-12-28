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
  a.block(r, q, m);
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
// block (blocks of field pairs can be 0 or tiny), the leaf reads its near blocks in full.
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
      s.row = c.entries(q, s.at);
      s.col = c.entries(s.at, q);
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

// Nested ID of one level: samples by the group, pivoted QR at home.  Each ID is tested on far columns
// that are not in its sample; a box that fails keeps all its columns and gets 1.5 x the sample.
void id_level(Context& c, H2& h2, int level, const std::vector<double>& x, std::atomic<std::int64_t>& count) {
  constexpr int tile = 64;         // sample columns per task
  constexpr double id_margin = 10; // test error of the ID in units of its cut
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
        if (c.mine(ch)) {
          src[key(Kind::SkelU, ch)] = pack_ints(h2.su[ch]);
          src[key(Kind::SkelV, ch)] = pack_ints(h2.sv[ch]);
        }
        for (int r = a; r <= b; r++) {
          ex.add(key(Kind::SkelU, ch), c.owner.home(ch), r);
          ex.add(key(Kind::SkelV, ch), c.owner.home(ch), r);
        }
      }
    }
    ex.run([&](std::uint64_t k) -> const Mat& { return at(src, k); }, got, c.st.c_build);
    got.merge(src);
  }
  struct Work {
    int s;
    bool col;
    int want;               // size of the next sample
    std::vector<int> cand;
    std::vector<int> smp;   // sample, then the test columns
    int fit = 0, near = 0;  // sizes of the sample and of the near part of the test
    std::vector<int> cut;   // first column of each tile
  };
  struct Task {
    int w, i;
    Mat* out;
  };
  std::vector<Work> work;
  for (int s : boxes)
    for (bool col : {false, true}) {
      Work w{s, col, 0, {}, {}, 0, 0, {0}};
      if (leaf) {
        w.cand = range(t.beg[s], t.end[s]);
      } else {
        for (int ch : {2 * s, 2 * s + 1}) {
          const auto v = unpack_ints(at(got, key(col ? Kind::SkelV : Kind::SkelU, ch)));
          w.cand.insert(w.cand.end(), v.begin(), v.end());
        }
      }
      const double n = double(w.cand.size());
      w.want = int(std::clamp(c.opt.sample * std::max(2 * n, n + 64), 1.0, double(t.n)));
      work.push_back(std::move(w));
    }
  const double tol = c.opt.eps / c.opt.id_factor, floor = 0.02 * tol * c.st.scale;
  const auto kind = [](bool col) { return col ? Kind::WorkV : Kind::WorkU; };
  const auto flag = [&](const Work& w) { return 2 * (w.s - t.first(level)) + w.col; };
  std::vector<int> again(2 * t.count(level), 1);
  BlockMap tiles;  // columns of the open boxes, |cand| x tile
  for (bool open = true; open;) {
    double t0 = MPI_Wtime();
    std::vector<std::size_t> old(work.size());
    pfor(std::int64_t(work.size()), [&](std::int64_t i) {
      Work& w = work[i];
      if (!again[flag(w)]) return;
      old[i] = w.cut.size() - 1;
      add_new(w.smp, far_sample(t, c.lists, w.s, w.want));
      w.fit = int(w.smp.size());
      add_new(w.smp, far_nearest(t, c.lists, x, w.s, c.opt.check, w.smp));
      w.near = int(w.smp.size()) - w.fit;
      add_new(w.smp, far_random(t, c.lists, w.s, c.opt.check, 2 * w.want + w.col));
      while (w.cut.back() < int(w.smp.size())) w.cut.push_back(std::min(w.cut.back() + tile, int(w.smp.size())));
    });
    // Tile i of a sample goes to group member i mod size.
    std::vector<Task> tasks;
    BlockMap sent;
    Exchange ex(c.comm);
    for (std::size_t q = 0; q < work.size(); q++) {
      const Work& w = work[q];
      if (!again[flag(w)]) continue;
      const auto [a, b] = c.owner.group(w.s);
      for (std::size_t i = old[q]; i + 1 < w.cut.size(); i++) {
        const int r = a + int(i) % (b - a + 1);
        const auto k = key(kind(w.col), w.s, int(i));
        if (r == c.rank) tasks.push_back({int(q), int(i), &(c.mine(w.s) ? tiles : sent)[k]});
        ex.add(k, r, c.owner.home(w.s));
      }
    }
    pfor(std::int64_t(tasks.size()), [&](std::int64_t i) {
      const Task& k = tasks[i];
      const Work& w = work[k.w];
      const std::vector<int> j(w.smp.begin() + w.cut[k.i], w.smp.begin() + w.cut[k.i + 1]);
      *k.out = w.col ? c.entries(j, w.cand).adjoint() : c.entries(w.cand, j);
      count += k.out->size();
    });
    ex.run([&](std::uint64_t k) -> const Mat& { return at(sent, k); }, tiles, c.st.c_build, &sent);
    c.st.t_sample += MPI_Wtime() - t0;
    t0 = MPI_Wtime();
    std::vector<int> fail(again.size(), 0);
    pfor(std::int64_t(work.size()), [&](std::int64_t q) {
      const Work& w = work[q];
      if (!again[flag(w)] || !c.mine(w.s)) return;
      const int n = int(w.cand.size()), m = w.fit, h = int(w.smp.size()) - m;
      Mat f(n, m + h, false);
      for (std::size_t i = 0; i + 1 < w.cut.size(); i++) f.set(0, w.cut[i], at(tiles, key(kind(w.col), w.s, int(i))));
      RowId id = row_id(f.block(0, 0, n, m), tol, floor);
      const int r = int(id.piv.size());
      if (h > 0 && n > r) {
        Mat e = f.block(0, m, n, h), sk(r, h, false);
        for (int j = 0; j < h; j++)
          for (int i = 0; i < r; i++) sk(i, j) = e(id.piv[i], j);
        gemm('N', 'N', -1.0, id.p, sk, 1.0, e);
        // The random columns stand for the whole far field, the near columns only for themselves.
        const double rest = h > w.near ? double(m) / (h - w.near) : 0;
        double worst = 0;
        for (int i = 0; i < n; i++) {
          double v = 0;
          for (int j = 0; j < h; j++) v += (j < w.near ? 1 : rest) * std::norm(e(i, j));
          worst = std::max(worst, v);
        }
        fail[flag(w)] = std::sqrt(worst) > id_margin * id.cut;
      }
      auto& sk = (w.col ? h2.sv : h2.su)[w.s];
      sk.clear();
      for (int p : id.piv) sk.push_back(w.cand[p]);
      (w.col ? h2.v : h2.u)[w.s] = std::move(id.p);
    });
    if (c.procs > 1) share_max(c.comm, fail);
    again.swap(fail);
    const int nf = int(std::count(again.begin(), again.end(), 1));
    open = nf > 0;
    c.st.resampled += nf;
    for (Work& w : work) {
      if (again[flag(w)]) {
        w.want = int(std::min<std::int64_t>(w.want + w.want / 2 + 1, t.n));
        continue;
      }
      for (std::size_t i = 0; i + 1 < w.cut.size(); i++) tiles.erase(key(kind(w.col), w.s, int(i)));
      w.cut = {0};
    }
    c.st.t_id += MPI_Wtime() - t0;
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
  std::fill(c.scale.begin(), c.scale.end(), 1.0);
  fill_blocks(c, tasks, dofs, dofs, count);
  std::vector<double> nrm(leaves.size());
  if (c.opt.equilibrate) equilibrate(c, leaves, h.near, count);
  pfor(std::int64_t(leaves.size()), [&](std::int64_t i) { nrm[i] = norm2(*tasks[i].out); });
  c.st.scale = 0;
  for (double v : nrm) c.st.scale = std::max(c.st.scale, v);
  MPI_Allreduce(MPI_IN_PLACE, &c.st.scale, 1, MPI_DOUBLE, MPI_MAX, c.comm);
  c.st.t_near += MPI_Wtime() - t0;
  tasks.clear();
  const auto x = tree_points(c);
  for (int l = t.depth; l >= c.lists.top; l--) id_level(c, h, l, x, count);
  h.ru.assign(t.nodes(), 0);
  h.rv.assign(t.nodes(), 0);
  for (int x = 1; x < t.nodes(); x++) h.ru[x] = int(h.su[x].size()), h.rv[x] = int(h.sv[x].size());
  share_max(c.comm, h.ru);
  share_max(c.comm, h.rv);

  // Coupling blocks: only skeleton lists travel.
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

namespace {
// Rows of the stacked transfer matrix of x that belong to child number b.
Mat child_part(const Mat& stacked, const std::vector<int>& rank, int x, int b) {
  return stacked.block(b ? rank[2 * x] : 0, 0, rank[2 * x + b], stacked.cols());
}
}  // namespace

void recompress(Context& c, H2& h) {
  const Tree& t = c.tree;
  const Owner& o = c.owner;
  const int top = c.lists.top;
  if (top > t.depth) return;
  const double t0 = MPI_Wtime();
  const std::vector<int> ru = h.ru, rv = h.rv;
  // Side 0: rows (u), side 1: columns (v).
  std::vector<Mat>* bas[2] = {&h.u, &h.v};
  const std::vector<int>* rk[2] = {&ru, &rv};
  const Kind work[2] = {Kind::WorkU, Kind::WorkV};
  std::vector<Mat> gram[2], weight[2], red[2];
  for (int s : {0, 1})
    for (auto* v : {gram, weight, red}) v[s].resize(t.nodes());

  // Child data of each level goes up; the parent weight goes down.
  const auto up = [&](int level, std::vector<Mat>* val, BlockMap& got) {
    Exchange ex(c.comm);
    for (int x : c.groups(level))
      for (int ch : {2 * x, 2 * x + 1})
        for (int s : {0, 1}) ex.add(key(Kind::Aux, ch, s), o.home(ch), o.home(x));
    ex.run([&](std::uint64_t k) -> const Mat& { return val[k & 1][(k >> 29) & 0x1fffffff]; }, got, c.st.c_build);
  };
  const auto pick = [&](std::vector<Mat>* val, const BlockMap& got, int node, int s) -> const Mat& {
    return c.mine(node) ? val[s][node] : at(got, key(Kind::Aux, node, s));
  };

  // 1. Basis Grams, bottom-up.
  for (int l = t.depth; l >= top; l--) {
    BlockMap got;
    if (l < t.depth) up(l, gram, got);
    const auto b = c.homes(l);
    pfor(2 * std::int64_t(b.size()), [&](std::int64_t i) {
      const int x = b[i / 2], s = int(i % 2);
      const Mat& u = (*bas[s])[x];
      if (l == t.depth) {
        gram[s][x] = mul(u, u, 'C');
        hermitise(gram[s][x]);
        return;
      }
      Mat g(u.cols(), u.cols());
      for (int q : {0, 1}) {
        const Mat e = child_part(u, *rk[s], x, q);
        gemm('C', 'N', 1.0, e, mul(pick(gram, got, 2 * x + q, s), e), 1.0, g);
      }
      hermitise(g);
      gram[s][x] = std::move(g);
    });
  }

  // 2. Contributions of each coupling block: S G^V S^H to the row, S^H G^U S to the column.
  std::vector<std::pair<int, int>> pairs;
  const auto unpack = [](BlockMap& m) {
    std::vector<Mat*> v;
    for (auto& e : m) v.push_back(&e.second);
    pfor(std::int64_t(v.size()), [&](std::int64_t i) { *v[i] = unpack_herm(*v[i]); });
  };
  const auto to_owner = [&](int from, int to, std::vector<Mat>* val, BlockMap& got, bool herm) {
    if (c.procs == 1) return;
    std::vector<Mat> half[2];
    if (herm) {
      for (auto& v : half) v.resize(t.nodes());
      pfor(2 * std::int64_t(t.nodes()), [&](std::int64_t i) {
        const int x = int(i / 2);
        if (x > 0 && level_of(x) >= from && level_of(x) <= to) half[i % 2][x] = pack_herm(val[i % 2][x]);
      });
    }
    const std::vector<Mat>* src = herm ? half : val;
    Exchange ex(c.comm);
    for (int l = from; l <= to; l++)
      for (int x : c.groups(l))
        for (int y : c.lists.far[x]) {
          // x is a row here and, by list symmetry, a column of (y, x).
          ex.add(key(Kind::Aux, x, 0), o.home(x), o.own(x, y));
          ex.add(key(Kind::Aux, x, 1), o.home(x), o.own(y, x));
          if (o.own(x, y) == c.rank) ex.add(key(Kind::Aux, y, 1), o.home(y), c.rank);
        }
    ex.run([&](std::uint64_t k) -> const Mat& { return src[k & 1][(k >> 29) & 0x1fffffff]; }, got, c.st.c_build);
    if (herm) unpack(got);
  };
  for (int l = top; l <= t.depth; l++)
    for (int x : c.groups(l))
      for (int y : c.lists.far[x])
        if (o.own(x, y) == c.rank) pairs.emplace_back(x, y);
  BlockMap gg;
  const auto contrib = [&](int x, int y, int s) {
    const Mat& c0 = at(h.coup, key(Kind::Coup, x, y));
    Mat z = s ? mul(c0, mul(pick(gram, gg, x, 0), c0), 'C') : mul(mul(c0, pick(gram, gg, y, 1)), c0, 'N', 'C');
    hermitise(z);
    return z;
  };

  // 3. Weights, top-down: Z = sum of contributions (ascending partner) + E Z_parent E^H.
  for (int l = top; l <= t.depth; l++) {
    // Only contributions for a remote box are stored; the local ones are formed in the sum below.
    to_owner(l, l, gram, gg, true);
    BlockMap got, con;
    struct Far {
      int x, y, s;
      Mat* out;
    };
    std::vector<Far> far;
    Exchange ec(c.comm);
    for (int x : c.procs > 1 ? c.groups(l) : std::vector<int>())
      for (int y : c.lists.far[x]) {
        const int a = o.own(x, y), b = o.own(y, x);
        ec.add(key(work[0], x, y), a, o.home(x));
        ec.add(key(work[1], x, y), a, o.home(y));
        ec.add(key(work[1], y, x), b, o.home(x));
        if (a != c.rank) continue;
        if (!c.mine(x)) far.push_back({x, y, 0, &con[key(work[0], x, y)]});
        if (!c.mine(y)) far.push_back({x, y, 1, &con[key(work[1], x, y)]});
      }
    pfor(std::int64_t(far.size()), [&](std::int64_t i) { *far[i].out = pack_herm(contrib(far[i].x, far[i].y, far[i].s)); });
    BlockMap in;
    ec.run([&](std::uint64_t k) -> const Mat& { return at(con, k); }, in, c.st.c_build, &con);
    unpack(in);
    std::vector<Mat> down[2] = {std::vector<Mat>(t.nodes()), std::vector<Mat>(t.nodes())};
    if (l > top) {
      const auto p = c.homes(l - 1);
      pfor(4 * std::int64_t(p.size()), [&](std::int64_t i) {
        const int x = p[i / 4], s = int(i % 2), q = int(i / 2 % 2);
        const Mat e = child_part((*bas[s])[x], *rk[s], x, q);
        down[s][2 * x + q] = mul(mul(e, weight[s][x]), e, 'N', 'C');
      });
      Exchange ex(c.comm);
      for (int x : c.groups(l - 1))
        for (int ch : {2 * x, 2 * x + 1})
          for (int s : {0, 1}) ex.add(key(Kind::Aux, ch, s), o.home(x), o.home(ch));
      ex.run([&](std::uint64_t k) -> const Mat& { return down[k & 1][(k >> 29) & 0x1fffffff]; }, got, c.st.c_build);
    }
    const auto b = c.homes(l);
    pfor(2 * std::int64_t(b.size()), [&](std::int64_t i) {
      const int x = b[i / 2], s = int(i % 2);
      Mat z((*rk[s])[x], (*rk[s])[x]);
      for (int y : c.lists.far[x]) {
        const int a = s ? y : x, b = s ? x : y;
        if (o.own(a, b) == c.rank) z.add(0, 0, contrib(a, b, s));
        else z.add(0, 0, at(in, key(work[s], a, b)));
      }
      if (l > top) z.add(0, 0, o.home(x >> 1) == c.rank ? down[s][x] : at(got, key(Kind::Aux, x, s)));
      weight[s][x] = std::move(z);
    });
    gg.clear();
    for (int x : b) gram[0][x] = Mat(), gram[1][x] = Mat();
  }

  // 4. Truncation, bottom-up: eigenvalues of the far-field Gram against eps^2.
  for (int l = t.depth; l >= top; l--) {
    BlockMap got;
    if (l < t.depth) up(l, red, got);
    const auto b = c.homes(l);
    pfor(2 * std::int64_t(b.size()), [&](std::int64_t i) {
      const int x = b[i / 2], s = int(i % 2);
      Mat& u = (*bas[s])[x];
      if (l < t.depth)
        u = vcat(mul(pick(red, got, 2 * x, s), child_part(u, *rk[s], x, 0)),
                 mul(pick(red, got, 2 * x + 1, s), child_part(u, *rk[s], x, 1)));
      Mat q, r, w;
      qr_thin(u, q, r);
      std::vector<double> lam;
      herm_eig(mul(mul(r, weight[s][x]), r, 'N', 'C'), lam, w);
      const int n = int(lam.size());
      // Relative cut for the far field of the box, absolute cut for the matrix.  A Gram matrix has no
      // digits below 1e-16: a smaller eps keeps the ID ranks.
      const double e2 = c.opt.eps * c.opt.eps, abs = 0.02 * c.opt.eps * c.st.scale;
      int k = 0;
      while (k < n && (e2 < 1e-16 || lam[n - 1 - k] > std::max(e2 * lam[n - 1], abs * abs))) k++;
      Mat wk(n, k, false);
      for (int j = 0; j < k; j++) wk.set(0, j, w.block(0, n - 1 - j, n, 1));
      u = mul(q, wk);
      red[s][x] = mul(wk, r, 'C');
      weight[s][x] = Mat();
    });
  }

  // 5. Projection of the coupling blocks.
  BlockMap got;
  to_owner(top, t.depth, red, got, false);
  std::vector<Mat*> cp;
  for (const auto& [x, y] : pairs) cp.push_back(&h.coup[key(Kind::Coup, x, y)]);
  pfor(std::int64_t(pairs.size()), [&](std::int64_t i) {
    const auto [x, y] = pairs[i];
    *cp[i] = mul(mul(pick(red, got, x, 0), *cp[i]), pick(red, got, y, 1), 'N', 'C');
  });
  for (int x = 1; x < t.nodes(); x++) h.ru[x] = h.u[x].cols(), h.rv[x] = h.v[x].cols();
  share_max(c.comm, h.ru);
  share_max(c.comm, h.rv);
  c.st.t_recomp += MPI_Wtime() - t0;
}

Mat h2_apply(Context& c, const H2& h, const Mat& x) {
  const Tree& t = c.tree;
  const Owner& o = c.owner;
  const int top = c.lists.top, nr = x.cols(), off = c.local_range().first;
  std::vector<Mat> up(t.nodes()), down(t.nodes());
  CommStats& cs = c.st.c_solve;
  const auto node = [](std::uint64_t k) { return int((k >> 29) & 0x1fffffff); };
  for (int l = t.depth; l >= top; l--) {
    BlockMap got;
    if (l < t.depth) {
      Exchange ex(c.comm);
      for (int p : c.groups(l))
        for (int ch : {2 * p, 2 * p + 1}) ex.add(key(Kind::Vec, ch), o.home(ch), o.home(p));
      ex.run([&](std::uint64_t k) -> const Mat& { return up[node(k)]; }, got, cs);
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
  ex.run([&](std::uint64_t k) -> const Mat& { return (k >> 58) == std::uint64_t(Kind::Vec) ? up[node(k)] : at(src, k); },
         src, cs);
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
      dn.run([&](std::uint64_t k) -> const Mat& { return down[node(k)]; }, got, cs);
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
