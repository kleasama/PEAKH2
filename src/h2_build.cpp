#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cmath>

#include "h2.hpp"

namespace ph2 {

Context::Context(const Kernel& k, const Options& o, MPI_Comm c) : a(k), opt(o) {
  const auto need = [](bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("Options: ") + what);
  };
  need(o.eps > 0 && o.eps < 1, "eps");
  need(o.eta > 0, "eta");
  need(o.nleaf >= 1, "nleaf");
  need(o.id_factor >= 1, "id_factor");
  need(o.sample > 0, "sample");
  need(o.check >= 0, "check");
  need(o.gap >= 0, "gap");
  need(o.guard >= 0 && o.guard <= 1, "guard");
  need(o.screen >= 0, "screen");
  need(o.root_tile >= 1, "root_tile");
  const double t0 = MPI_Wtime();
  tree = build_tree(a.points(), {o.nleaf, o.gap});
  if (tree.nodes() >= 1 << 29) throw std::invalid_argument("Context: too many boxes");
  lists = build_lists(tree, o.eta);
  MPI_Comm_size(c, &procs);
  owner = build_owner(tree, lists, procs);
  scale.assign(tree.n, 1.0);
  MPI_Comm_dup(c, &comm);
  MPI_Comm_rank(comm, &rank);
  if (o.equilibrate) {
    std::fill(scale.begin(), scale.end(), 0.0);
    const auto b = homes(tree.depth);
    pfor(std::int64_t(b.size()), [&](std::int64_t i) {
      for (int j = tree.beg[b[i]]; j < tree.end[b[i]]; j++) {
        const std::vector<int> q{tree.perm[j]};
        Mat m(1, 1);
        a.block(q, q, m);
        const double v = std::abs(m(0, 0));
        if (v > 0 && std::isfinite(v)) scale[j] = 1 / std::sqrt(v);
      }
    });
    MPI_Allreduce(MPI_IN_PLACE, scale.data(), int(tree.n), MPI_DOUBLE, MPI_SUM, comm);
    // A zero on the diagonal gets the factor of the largest one.
    double lo = 0;
    for (double v : scale)
      if (v > 0) lo = lo > 0 ? std::min(lo, v) : v;
    for (double& v : scale)
      if (v == 0) v = lo > 0 ? lo : 1;
  }
  st.t_symbolic = MPI_Wtime() - t0;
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
  if (scaled)
    for (int j = 0; j < m.cols(); j++)
      for (int i = 0; i < m.rows(); i++) m(i, j) *= scale[rows[i]] * scale[cols[j]];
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

// Nested ID of one level: samples by the group, pivoted QR at home.
void id_level(Context& c, H2& h2, int level, std::atomic<std::int64_t>& count) {
  constexpr int tile = 64;         // sample columns per task
  constexpr double id_margin = 10; // test error of the ID in units of its cut
  const Tree& t = c.tree;
  const bool leaf = level == t.depth;
  const auto boxes = c.groups(level);
  BlockMap got;
  if (!leaf) {
    Exchange ex(c.comm);
    std::vector<Mat> own;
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
    int want;                   // sample size
    std::vector<int> cand, smp;
  };
  struct Task {
    int w, i;
    Mat* out;
  };
  std::vector<Work> work;
  for (int s : boxes)
    for (bool col : {false, true}) {
      Work w{s, col, 0, {}, {}};
      if (leaf) {
        w.cand = range(t.beg[s], t.end[s]);
      } else {
        for (int ch : {2 * s, 2 * s + 1}) {
          const auto v = unpack_ints(at(got, key(col ? Kind::SkelV : Kind::SkelU, ch)));
          w.cand.insert(w.cand.end(), v.begin(), v.end());
        }
      }
      const int n = int(w.cand.size());
      w.want = std::max(1, int(c.opt.sample * std::max(2 * n, n + 64)));
      work.push_back(std::move(w));
    }
  const double tol = c.opt.eps / c.opt.id_factor, floor = 0.02 * tol * c.st.scale;
  const auto kind = [](bool col) { return col ? Kind::WorkV : Kind::WorkU; };
  const auto flag = [&](const Work& w) { return 2 * (w.s - t.first(level)) + w.col; };
  std::vector<int> again(2 * t.count(level), 1);
  for (bool open = true; open;) {
    double t0 = MPI_Wtime();
    pfor(std::int64_t(work.size()), [&](std::int64_t i) {
      Work& w = work[i];
      if (again[flag(w)]) w.smp = far_sample(t, c.lists, w.s, w.want);
    });
    // Tile i of a sample goes to group member i mod size.  Both sides are |cand| x tile.
    BlockMap tiles;
    std::vector<Task> tasks;
    Exchange ex(c.comm);
    for (std::size_t q = 0; q < work.size(); q++) {
      const Work& w = work[q];
      if (!again[flag(w)]) continue;
      const auto [a, b] = c.owner.group(w.s);
      for (int i = 0; i * tile < int(w.smp.size()); i++) {
        const int r = a + i % (b - a + 1);
        const auto k = key(kind(w.col), w.s, i);
        if (r == c.rank) tasks.push_back({int(q), i, &tiles[k]});
        ex.add(k, r, c.owner.home(w.s));
      }
    }
    pfor(std::int64_t(tasks.size()), [&](std::int64_t i) {
      const Task& k = tasks[i];
      const Work& w = work[k.w];
      const auto b = w.smp.begin() + std::int64_t(k.i) * tile;
      const std::vector<int> j(b, std::min(b + tile, w.smp.end()));
      *k.out = w.col ? c.entries(j, w.cand).adjoint() : c.entries(w.cand, j);
      count += k.out->size();
    });
    ex.run([&](std::uint64_t k) -> const Mat& { return at(tiles, k); }, tiles, c.st.c_build);
    c.st.t_sample += MPI_Wtime() - t0;
    t0 = MPI_Wtime();
    std::vector<int> fail(again.size(), 0);
    pfor(std::int64_t(work.size()), [&](std::int64_t q) {
      const Work& w = work[q];
      if (!again[flag(w)] || !c.mine(w.s)) return;
      const int n = int(w.cand.size()), m = int(w.smp.size());
      // Every stride-th column tests the ID, except if the sample is the full far field.
      const int h = m < w.want ? 0 : std::min(c.opt.check, m / 4), stride = h ? m / h : m + 1;
      Mat fit(n, m - h, false), chk(n, h, false);
      for (int j = 0, a = 0, b = 0; j < m; j++) {
        const Mat& s = at(tiles, key(kind(w.col), w.s, j / tile));
        const bool out = j % stride == stride / 2 && b < h;
        std::copy_n(s.col(j % tile), n, out ? chk.col(b++) : fit.col(a++));
      }
      RowId id = row_id(fit, tol, floor);
      const int r = int(id.piv.size());
      if (h > 0 && n > r) {
        Mat sk(r, h, false);
        for (int j = 0; j < h; j++)
          for (int i = 0; i < r; i++) sk(i, j) = chk(id.piv[i], j);
        gemm('N', 'N', -1.0, id.p, sk, 1.0, chk);
        double worst = 0;
        for (int i = 0; i < n; i++) {
          double e = 0;
          for (int j = 0; j < h; j++) e += std::norm(chk(i, j));
          worst = std::max(worst, e);
        }
        fail[flag(w)] = std::sqrt(worst * (m - h) / h) > id_margin * id.cut;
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
    for (Work& w : work)
      if (again[flag(w)]) w.want *= 2;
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
  const auto leaves = c.homes(t.depth);
  std::vector<BlockTask> tasks;
  for (int x : leaves) tasks.push_back({x, x, &h.near[key(Kind::Near, x, x)]});
  const auto dofs = [&](int x) { return range(t.beg[x], t.end[x]); };
  fill_blocks(c, tasks, dofs, dofs, count);
  std::vector<double> nrm(leaves.size());
  pfor(std::int64_t(leaves.size()), [&](std::int64_t i) { nrm[i] = norm2(*tasks[i].out); });
  c.st.scale = 0;
  for (double v : nrm) c.st.scale = std::max(c.st.scale, v);
  MPI_Allreduce(MPI_IN_PLACE, &c.st.scale, 1, MPI_DOUBLE, MPI_MAX, c.comm);
  tasks.clear();
  for (int l = t.depth; l >= c.lists.top; l--) id_level(c, h, l, count);
  h.ru.assign(t.nodes(), 0);
  h.rv.assign(t.nodes(), 0);
  for (int x = 1; x < t.nodes(); x++) h.ru[x] = int(h.su[x].size()), h.rv[x] = int(h.sv[x].size());
  share_max(c.comm, h.ru);
  share_max(c.comm, h.rv);

  // Coupling blocks: only skeleton lists travel.
  double t0 = MPI_Wtime();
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
  const auto to_owner = [&](std::vector<Mat>* val, BlockMap& got, bool herm) {
    if (c.procs == 1) return;
    std::vector<Mat> half[2];
    if (herm) {
      for (auto& v : half) v.resize(t.nodes());
      pfor(2 * std::int64_t(t.nodes()), [&](std::int64_t i) { half[i % 2][i / 2] = pack_herm(val[i % 2][i / 2]); });
    }
    const std::vector<Mat>* src = herm ? half : val;
    Exchange ex(c.comm);
    for (int l = top; l <= t.depth; l++)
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
  to_owner(gram, gg, true);
  const auto contrib = [&](int x, int y, int s) {
    const Mat& c0 = at(h.coup, key(Kind::Coup, x, y));
    Mat z = s ? mul(c0, mul(pick(gram, gg, x, 0), c0), 'C') : mul(mul(c0, pick(gram, gg, y, 1)), c0, 'N', 'C');
    hermitise(z);
    return z;
  };

  // 3. Weights, top-down: Z = sum of contributions (ascending partner) + E Z_parent E^H.
  for (int l = top; l <= t.depth; l++) {
    // Only contributions for a remote box are stored; the local ones are formed in the sum below.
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
    ec.run([&](std::uint64_t k) -> const Mat& { return at(con, k); }, in, c.st.c_build);
    con.clear();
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
  }
  gg.clear();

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
  to_owner(red, got, false);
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
