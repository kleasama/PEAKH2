#include "rss.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <numeric>

namespace ph2 {

namespace {
int node(std::uint64_t k) { return int((k >> 29) & 0x1fffffff); }
int other(std::uint64_t k) { return int(k & 0x1fffffff); }
Kind kind(std::uint64_t k) { return Kind(k >> 58); }
constexpr int kSplit = 64;  // a box with more rows than this is split into parallel tasks
}  // namespace

void Rss::Split::move(int n) {  // the first n columns of r go to s
  s = hcat(s, r.block(0, 0, r.rows(), n));
  r = r.block(0, n, r.rows(), r.cols() - n);
}

// Basis extension: complement directions, sorted by fill energy; those above tau^2 go to the skeleton.
Rss::Split Rss::extend(Mat u, const Mat& gram, double tau) {
  Split q;
  q.r = complement(u);
  q.s = std::move(u);
  const int m = q.r.cols();
  if (gram.empty() || m == 0) return q;
  const Mat g = mul(q.r, mul(gram, q.r), 'C');
  if (g.norm() <= tau * tau) return q;
  std::vector<double> lam;
  Mat w;
  herm_eig(g, lam, w);
  // Below 1e-16 of the largest eigenvalue the rest is noise of both signs: the size decides.
  std::vector<int> at(m);
  std::iota(at.begin(), at.end(), 0);
  std::stable_sort(at.begin(), at.end(), [&](int i, int j) { return std::abs(lam[i]) > std::abs(lam[j]); });
  Mat d(m, m, false);
  for (int j = 0; j < m; j++) {
    d.set(0, j, w.block(0, at[j], m, 1));
    q.added += std::abs(lam[at[j]]) > tau * tau;
  }
  q.r = mul(q.r, d);
  q.move(q.added);
  return q;
}

Rss::Rss(Context& c, H2& h) : c_(c), h_(h) {
  const Tree& t = c.tree;
  const double t0 = MPI_Wtime();
  const bool keep = c.opt.keep_h2;
  n_.assign(t.nodes(), 0);
  k_.assign(t.nodes(), 0);
  piv_.resize(t.nodes());
  ub_.resize(t.nodes());
  vb_.resize(t.nodes());
  for (int x = t.first(t.depth); x < t.nodes(); x++) n_[x] = t.size(x);
  tau_ = c.opt.eps * c.st.scale;

  if (keep) near_ = h.near; else near_ = std::move(h.near);
  const int top = c.lists.top;
  for (int l = t.depth; l >= top; l--) {
    if (l < t.depth) assemble_parent(l);
    open_level(l);
    const auto boxes = c.homes(l);
    pfor(2 * std::int64_t(boxes.size()), [&](std::int64_t i) {
      const int x = boxes[i / 2], s = int(i % 2);
      Mat &e = (s ? h.v : h.u)[x], &to = (s ? vb_ : ub_)[x];
      if (l == t.depth) {
        if (keep) to = e; else to = std::move(e);
        return;
      }
      // Stacked transfers, zero rows for the extension and pad coordinates of the children.
      const int r0 = (s ? h.rv : h.ru)[2 * x];
      Mat b(n_[x], e.cols());
      b.set(0, 0, e.block(0, 0, r0, e.cols()));
      b.set(k_[2 * x], 0, e.block(r0, 0, e.rows() - r0, e.cols()));
      to = std::move(b);
      if (!keep) e = Mat();
    });
    Level& lv = levels_.back();
    for (const auto& cls : colour_level(t, c.lists, l)) {
      lv.colours.emplace_back();
      for (int b : cls) {
        bool touch = false;
        for (const auto* v : {&c.lists.near[b], &c.lists.ring[b]})
          for (int x : *v) touch = touch || c.owner.in_group(c.rank, x);
        if (touch) lv.colours.back().push_back(b);
      }
      eliminate(lv, lv.colours.back());
    }
    share_max(c.comm, k_);
  }
  root_level_ = std::min(top, t.depth);
  if (top > t.depth)  // no far block: the root is the whole matrix
    for (int x = t.first(root_level_); x < 2 * t.first(root_level_); x++) k_[x] = n_[x];
  const double t1 = MPI_Wtime();
  assemble_root(root_level_);
  root_->factor(c.st.c_factor);
  c.st.t_root += MPI_Wtime() - t1;
  c.st.root_pivot = root_->pivot_ratio();
  c.st.root_size = root_->size();
  std::int64_t b = root_->bytes() / std::int64_t(sizeof(cplx));
  for (const Pivot& p : piv_)
    for (const Mat* m : {&p.tr, &p.us, &p.gs, &p.tc, &p.vs, &p.hs}) b += m->size();
  for (const Level& lv : levels_)
    for (const auto* m : {&lv.g, &lv.h})
      for (const auto& e : *m) b += e.second.size();
  c.st.b_factor = b * std::int64_t(sizeof(cplx));
  std::int64_t cnt[2] = {guarded_, added_};
  MPI_Allreduce(MPI_IN_PLACE, cnt, 2, MPI_INT64_T, MPI_SUM, c.comm);
  MPI_Allreduce(&min_pivot_, &c.st.min_pivot, 1, MPI_DOUBLE, MPI_MIN, c.comm);
  c.st.guarded = int(cnt[0]);
  c.st.fill_added = int(cnt[1]);
  c.st.t_factor += MPI_Wtime() - t0;
}

// Map entries of a level: later loops only look them up, so that threads can do it.
void Rss::open_level(int l) {
  levels_.push_back({l, {}, {}, {}});
  Level& lv = levels_.back();
  for (int x : c_.groups(l)) {
    for (int y : c_.lists.near[x]) {
      if (y == x || c_.owner.own(x, y) != c_.rank) continue;
      lv.g[key(Kind::G, x, y)];
      lv.h[key(Kind::H, x, y)];
    }
    for (int y : c_.lists.ring[x])
      if (c_.owner.own(x, y) == c_.rank) fill_[key(Kind::Fill, x, y)];
  }
}

// Local work of the pivot box: unitary change, LU of the redundant block, generators.
void Rss::pivot(int b, Split& u, Split& v) {
  static std::mutex mtx;
  const int n = n_[b];
  Mat& a = near_.at(key(Kind::Near, b, b));
  // The rounding error of A_RR is relative to the full block, and the fill of the other blocks is relative to
  // the matrix scale (a diagonal block can be tiny): so is the pivot ratio.
  const double size = a.norm(), ref = std::max(size / std::sqrt(std::max(1.0, double(n))), c_.st.scale);
  if (!std::isfinite(size)) throw std::runtime_error("RS-S: entries of box " + std::to_string(b) + " are not finite");
  // Order of the S coordinates: basis, extension, pad.  Couplings then need no write.
  const int k0 = std::max(u.s.cols(), v.s.cols());
  u.move(k0 - u.s.cols());
  v.move(k0 - v.s.cols());
  Mat f, ar;
  std::vector<int> ip;
  double ratio = 1;
  int tries = 0;
  for (; u.r.cols() > 0; tries++) {
    ar = mul(a, v.r);
    f = mul(u.r, ar, 'C');
    const Mat rr = tries == 0 ? f : Mat();
    lu(f, ip);
    double lo = 1e300, hi = ref;
    for (int i = 0; i < f.rows(); i++) {
      lo = std::min(lo, std::abs(f(i, i)));
      hi = std::max(hi, std::abs(f(i, i)));
    }
    ratio = hi > 0 ? lo / hi : 0;
    if (ratio >= c_.opt.guard) break;
    ratio = 1;
    int weak = u.r.cols();  // second try: no redundant part
    if (tries == 0) {
      // The weak singular directions of A_RR go to the skeleton.
      std::vector<double> sv;
      Mat x, y;
      svd(rr, x, sv, y);
      weak = int(std::lower_bound(sv.begin(), sv.end(), std::max(2 * c_.opt.guard * hi, 1e-300)) - sv.begin());
      u.r = mul(u.r, x);
      v.r = mul(v.r, y);
    }
    u.move(weak);
    v.move(weak);
  }
  Pivot& p = piv_[b];
  const int k = u.s.cols();
  const Mat as = mul(a, v.s);
  Mat ss, tr = u.r.adjoint(), tc = std::move(v.r), hs(0, k), gs(k, 0);
  pdo(n > kSplit, {[&] { ss = mul(u.s, as, 'C'); },
                   [&] {
                     if (k == n) return;
                     hs = mul(u.r, as, 'C');
                     lu_left_lower(f, ip, hs);
                   },
                   [&] {
                     if (k == n) return;
                     gs = mul(u.s, ar, 'C');
                     lu_right_upper(f, gs);
                   },
                   [&] { if (k < n) lu_left_lower(f, ip, tr); },
                   [&] { if (k < n) lu_right_upper(f, tc); }});
  gemm('N', 'N', -1.0, gs, hs, 1.0, ss);
  a = std::move(ss);
  p.tr = std::move(tr), p.tc = std::move(tc), p.hs = std::move(hs), p.gs = std::move(gs);
  p.us = std::move(u.s);
  p.vs = std::move(v.s);
  const std::lock_guard<std::mutex> lock(mtx);
  k_[b] = k;
  added_ += u.added + v.added;
  guarded_ += tries > 0;
  min_pivot_ = std::min(min_pivot_, ratio);
}

// One colour round: Gram, pivot, panel, update; an exchange before each of the last 3.
void Rss::eliminate(Level& lv, const std::vector<int>& boxes) {
  const Owner& o = c_.owner;
  const Lists& ls = c_.lists;
  const int me = c_.rank;
  const bool wire = c_.procs > 1;
  CommStats& cs = c_.st.c_factor;
  double t0 = MPI_Wtime();
  const auto lap = [&](double& acc) {
    const double t = MPI_Wtime();
    acc += t - t0;
    t0 = t;
  };
  // Slots: the partners of all boxes in 1 array, row side (b, x) and column side (x, b).
  struct Slot {
    int b, x;
    bool row;
  };
  const auto owner = [&](const Slot& s) { return s.row ? o.own(s.b, s.x) : o.own(s.x, s.b); };
  const auto name = [&](Kind k, const Slot& s) { return s.row ? key(k, s.b, s.x) : key(k, s.x, s.b); };
  std::vector<Slot> ring, near;
  std::vector<std::size_t> r0{0}, n0{0};  // first slot of each box
  for (int b : boxes) {
    for (bool row : {true, false})
      for (int m : ls.ring[b]) ring.push_back({b, m, row});
    for (bool row : {true, false})
      for (int y : ls.near[b])
        if (y != b) near.push_back({b, y, row});
    r0.push_back(ring.size());
    n0.push_back(near.size());
  }

  // Fill Grams at the block owners.  A block below the threshold is not used (its bound: tau / 20).
  std::vector<Mat> gram(ring.size());
  pfor(std::int64_t(ring.size()), [&](std::int64_t i) {
    const Slot& s = ring[i];
    if (owner(s) != me) return;
    const Mat& f = fill_.at(name(Kind::Fill, s));
    if (f.empty() || f.norm() <= tau_ / 20) return;
    Mat g = s.row ? mul(f, f, 'N', 'C') : mul(f, f, 'C', 'N');
    gram[i] = c_.mine(s.b) ? std::move(g) : pack_herm(g);
  });
  BlockMap got;
  if (wire) {
    std::unordered_map<std::uint64_t, const Mat*> out;
    Exchange ex(c_.comm);
    for (std::size_t i = 0; i < ring.size(); i++) {
      const Slot& s = ring[i];
      const auto k = name(s.row ? Kind::GramR : Kind::GramC, s);
      const int own = owner(s), h = o.home(s.b);
      if (own == me && h != me) out[k] = &gram[i];
      ex.add(k, own, h);
    }
    ex.run([&](std::uint64_t k) -> const Mat& { return *out.at(k); }, got, cs);
  }
  lap(c_.st.t_gram);

  std::vector<std::size_t> mine;
  for (std::size_t q = 0; q < boxes.size(); q++)
    if (c_.mine(boxes[q])) mine.push_back(q);
  std::vector<Split> sp(2 * mine.size());
  pfor(std::int64_t(sp.size()), [&](std::int64_t i) {
    const std::size_t q = mine[i / 2], half = (r0[q + 1] - r0[q]) / 2, a = r0[q] + (i % 2) * half;
    std::vector<const Mat*> part;
    for (std::size_t j = a; j < a + half; j++) {
      const Slot& s = ring[j];
      const Mat& m = owner(s) == me ? gram[j] : got.at(name(s.row ? Kind::GramR : Kind::GramC, s));
      if (!m.empty()) part.push_back(&m);
    }
    const Mat g = part.empty() ? Mat() : sum_herm(n_[boxes[q]], part);
    for (std::size_t j = a; j < a + half; j++) gram[j] = Mat();
    sp[i] = extend(std::move((i % 2 ? vb_ : ub_)[boxes[q]]), g, tau_);
  });
  pfor(std::int64_t(mine.size()), [&](std::int64_t i) { pivot(boxes[mine[i]], sp[2 * i], sp[2 * i + 1]); });
  got.clear();
  gram.clear();
  lap(c_.st.t_pivot);

  // Pivot records to the owners of row b and column b.
  const auto rec = [&](Kind k, int b) -> const Mat& {
    if (!c_.mine(b)) return got.at(key(k, b));
    const Pivot& p = piv_[b];
    switch (k) {
      case Kind::Tr: return p.tr;
      case Kind::Us: return p.us;
      case Kind::Gs: return p.gs;
      case Kind::Tc: return p.tc;
      case Kind::Vs: return p.vs;
      default: return p.hs;
    }
  };
  if (wire) {
    Exchange ex(c_.comm);
    for (const Slot& s : near)
      for (Kind k : s.row ? std::array{Kind::Tr, Kind::Us, Kind::Gs} : std::array{Kind::Tc, Kind::Vs, Kind::Hs})
        ex.add(key(k, s.b), o.home(s.b), owner(s));
    for (const Slot& s : ring) ex.add(key(s.row ? Kind::Us : Kind::Vs, s.b), o.home(s.b), owner(s));
    ex.run([&](std::uint64_t k) -> const Mat& { return rec(kind(k), node(k)); }, got, cs);
  }
  pfor(std::int64_t(near.size() + ring.size()), [&](std::int64_t i) {
    const bool panel = i < std::int64_t(near.size());
    const Slot& s = panel ? near[i] : ring[i - near.size()];
    if (owner(s) != me) return;
    Mat& a = panel ? near_.at(name(Kind::Near, s)) : fill_.at(name(Kind::Fill, s));
    if (!panel && a.empty()) return;
    Mat r = s.row ? mul(rec(Kind::Us, s.b), a, 'C') : mul(a, rec(Kind::Vs, s.b));
    if (panel && s.row) {
      Mat& h = lv.h.at(name(Kind::H, s));
      h = mul(rec(Kind::Tr, s.b), a);
      gemm('N', 'N', -1.0, rec(Kind::Gs, s.b), h, 1.0, r);
    } else if (panel) {
      Mat& g = lv.g.at(name(Kind::G, s));
      g = mul(a, rec(Kind::Tc, s.b));
      gemm('N', 'N', -1.0, g, rec(Kind::Hs, s.b), 1.0, r);
    }
    a = std::move(r);
  });
  got.clear();
  lap(c_.st.t_panel);

  // Schur updates: only panels travel, each target block has 1 writer.
  if (wire) {
    Exchange ex(c_.comm);
    for (const Slot& s : near)
      for (int z : ls.near[s.b]) {
        if (z == s.b) continue;
        ex.add(name(s.row ? Kind::H : Kind::G, s), owner(s), s.row ? o.own(z, s.x) : o.own(s.x, z));
      }
    ex.run([&](std::uint64_t k) -> const Mat& { return (kind(k) == Kind::H ? lv.h : lv.g).at(k); }, got, cs);
  }
  struct Panel {
    const Mat* m = nullptr;
    double norm = 0;
  };
  std::vector<Panel> pan(near.size());
  pfor(std::int64_t(near.size()), [&](std::int64_t i) {
    const auto k = name(near[i].row ? Kind::H : Kind::G, near[i]);
    const bool here = owner(near[i]) == me;
    const BlockMap& from = here ? (near[i].row ? lv.h : lv.g) : got;
    const auto it = from.find(k);
    if (it != from.end()) pan[i] = {&it->second, it->second.norm()};
  });
  // Screen: a product with |G| |H| below tau / screen changes no digit that the tolerance keeps.
  const double cut = c_.opt.screen > 0 ? tau_ / c_.opt.screen : -1;
  std::vector<std::size_t> rows, first;
  for (std::size_t q = 0; q < boxes.size(); q++)
    for (std::size_t i = (n0[q] + n0[q + 1]) / 2; i < n0[q + 1]; i++)
      if (o.in_group(me, near[i].x)) rows.push_back(i), first.push_back(n0[q]);
  std::vector<std::array<int, 2>> done(rows.size());
  std::vector<std::vector<std::array<int, 3>>> log(c_.opt.trace ? rows.size() : 0);
  pfor(std::int64_t(rows.size()), [&](std::int64_t i) {
    const Panel& g = pan[rows[i]];
    const int b = near[rows[i]].b, x = near[rows[i]].x;
    std::vector<std::function<void()>> todo;
    for (std::size_t j = first[i]; j < near.size() && near[j].b == b && near[j].row; j++) {
      const int y = near[j].x;
      if (o.own(x, y) != me) continue;
      const Panel& h = pan[j];
      const bool skip = g.norm * h.norm <= cut;
      done[i][skip]++;
      if (skip) continue;
      todo.push_back([&, x, y] {
        Mat& a = ls.is_near(x, y) ? near_.at(key(Kind::Near, x, y)) : fill_.at(key(Kind::Fill, x, y));
        if (a.empty()) a = Mat(g.m->rows(), h.m->cols());
        gemm('N', 'N', -1.0, *g.m, *h.m, 1.0, a);
      });
      if (c_.opt.trace) log[i].push_back({b, x, y});
    }
    pdo(n_[b] > kSplit, todo);
  });
  for (const auto& d : done) c_.st.updates += d[0], c_.st.skipped += d[1];
  for (const auto& v : log) trace_.insert(trace_.end(), v.begin(), v.end());
  lap(c_.st.t_update);
}

// S x S content of a child pair: near remainder, or padded coupling plus fill; empty if it is 0.
// Each child block has 1 reader, thus it moves out.
Mat Rss::child_block(int x, int y) {
  if (c_.lists.is_near(x, y)) return std::move(near_.at(key(Kind::Near, x, y)));
  Mat m;
  const auto f = fill_.find(key(Kind::Fill, x, y));
  if (f != fill_.end()) m = std::move(f->second);
  // A far pair of an admissible parent pair is in the parent coupling, not here.
  const auto s = h_.coup.find(key(Kind::Coup, x, y));
  if (s != h_.coup.end() && !s->second.empty()) {
    if (m.empty()) m = Mat(k_[x], k_[y]);
    m.add(0, 0, s->second);
    if (!c_.opt.keep_h2) s->second = Mat();
  }
  return m;
}

void Rss::assemble_parent(int l) {
  const double t0 = MPI_Wtime();
  const Owner& o = c_.owner;
  const Lists& ls = c_.lists;
  const int f = c_.tree.first(l);
  for (int x = f; x < 2 * f; x++) n_[x] = k_[2 * x] + k_[2 * x + 1];
  struct Job {
    int x, y;
    Mat* out;
  };
  std::vector<Job> jobs, send;
  BlockMap near, fill, part, got;
  Exchange ex(c_.comm);
  for (int x : c_.groups(l))
    for (const auto* v : {&ls.near[x], &ls.ring[x]})
      for (int y : *v) {
        const int dst = o.own(x, y);
        if (dst == c_.rank)
          jobs.push_back({x, y, v == &ls.near[x] ? &near[key(Kind::Near, x, y)] : &fill[key(Kind::Fill, x, y)]});
        if (c_.procs == 1) continue;
        for (int a : {2 * x, 2 * x + 1})
          for (int b : {2 * y, 2 * y + 1}) {
            const auto k = key(Kind::Aux, a, b);
            const int src = o.own(a, b);
            if (src == dst) continue;
            if (src == c_.rank) send.push_back({a, b, &part[k]});
            ex.add(k, src, dst);
          }
      }
  pfor(std::int64_t(send.size()), [&](std::int64_t i) { *send[i].out = child_block(send[i].x, send[i].y); });
  ex.run([&](std::uint64_t k) -> const Mat& { return part.at(k); }, got, c_.st.c_factor, &part);
  pfor(std::int64_t(jobs.size()), [&](std::int64_t i) {
    const auto [x, y, out] = jobs[i];
    if (ls.is_near(x, y)) *out = Mat(n_[x], n_[y]);
    for (int a : {0, 1})
      for (int b : {0, 1}) {
        const int p = 2 * x + a, q = 2 * y + b;
        const Mat m = o.own(p, q) == c_.rank ? child_block(p, q) : std::move(got.at(key(Kind::Aux, p, q)));
        if (m.empty()) continue;
        if (out->empty()) *out = Mat(n_[x], n_[y]);
        out->set(a ? k_[2 * x] : 0, b ? k_[2 * y] : 0, m);
      }
  });
  near_ = std::move(near);
  fill_ = std::move(fill);
  c_.st.t_level += MPI_Wtime() - t0;
}

void Rss::assemble_root(int l) {
  const Owner& o = c_.owner;
  const int f = c_.tree.first(l);
  root_off_.assign(f + 1, 0);
  for (int i = 0; i < f; i++) root_off_[i + 1] = root_off_[i] + k_[f + i];
  root_ = std::make_unique<RootLu>(c_.comm, root_off_[f], c_.opt.root_tile);
  Exchange ex(c_.comm);
  BlockMap part;
  std::vector<std::uint64_t> own;
  std::vector<std::vector<std::uint64_t>> use(f);  // blocks per box column: columns are independent
  for (int x = f; x < 2 * f; x++)
    for (int y = f; y < 2 * f; y++) {
      const auto k = key(Kind::Aux, x, y);
      if (o.own(x, y) == c_.rank) own.push_back(k), part[k];
      if (k_[x] == 0 || k_[y] == 0) continue;
      bool here = false;
      for (int q = root_->tile_of(root_off_[y - f]); q <= root_->tile_of(root_off_[y - f + 1] - 1); q++) {
        ex.add(k, o.own(x, y), root_->home(q));
        here = here || root_->home(q) == c_.rank;
      }
      if (here) use[y - f].push_back(k);
    }
  pfor(std::int64_t(own.size()), [&](std::int64_t i) { part.at(own[i]) = child_block(node(own[i]), other(own[i])); });
  ex.run([&](std::uint64_t k) -> const Mat& { return part.at(k); }, part, c_.st.c_factor);
  pfor(f, [&](std::int64_t j) {
    for (auto k : use[j]) {
      root_->add(root_off_[node(k) - f], root_off_[j], part.at(k));
      part.at(k) = Mat();
    }
  });
  near_.clear();
  fill_.clear();
}

// Products of the off-diagonal panels at the block owners, then the sums at the home of the target.
// Forward: x(q) -= G(q, p) y(p).  Backward: y(p) -= H(p, q) x(q).  p is a box of the colour, q a neighbour.
void Rss::panels(Level& lv, const std::vector<int>& boxes, bool fwd, std::vector<Mat>& x, std::vector<Mat>& yr) {
  const Owner& o = c_.owner;
  struct Job {
    int p, q;
    Mat out;
  };
  std::vector<Job> jobs;
  std::vector<std::array<std::size_t, 2>> sums;  // jobs with the same target
  BlockMap in, got;
  Exchange e1(c_.comm), e2(c_.comm);
  for (int p : boxes) {
    const std::size_t a = jobs.size();
    for (int q : c_.lists.near[p]) {
      if (q == p) continue;
      const int own = fwd ? o.own(q, p) : o.own(p, q), src = fwd ? p : q, dst = fwd ? q : p;
      if (own == c_.rank || c_.mine(dst)) {
        if (fwd && c_.mine(dst)) sums.push_back({jobs.size(), jobs.size() + 1});
        jobs.push_back({p, q, {}});
      }
      e1.add(key(Kind::Vec, src), o.home(src), own);
      e2.add(key(Kind::Aux, q, p), own, o.home(dst));
    }
    if (!fwd && c_.mine(p)) sums.push_back({a, jobs.size()});
  }
  std::unordered_map<std::uint64_t, const Mat*> out;
  if (c_.procs > 1) {
    for (const Job& j : jobs) out[key(Kind::Aux, j.q, j.p)] = &j.out;
    e1.run([&](std::uint64_t k) -> const Mat& { return (fwd ? yr : x)[node(k)]; }, in, c_.st.c_solve);
  }
  pfor(std::int64_t(jobs.size()), [&](std::int64_t i) {
    Job& j = jobs[i];
    if ((fwd ? o.own(j.q, j.p) : o.own(j.p, j.q)) != c_.rank) return;
    const int s = fwd ? j.p : j.q;
    const Mat& v = c_.mine(s) ? (fwd ? yr : x)[s] : in.at(key(Kind::Vec, s));
    j.out = mul(fwd ? lv.g.at(key(Kind::G, j.q, j.p)) : lv.h.at(key(Kind::H, j.p, j.q)), v);
  });
  e2.run([&](std::uint64_t k) -> const Mat& { return *out.at(k); }, got, c_.st.c_solve);
  pfor(std::int64_t(sums.size()), [&](std::int64_t i) {
    for (std::size_t a = sums[i][0]; a < sums[i][1]; a++) {
      const Job& j = jobs[a];
      const bool here = (fwd ? o.own(j.q, j.p) : o.own(j.p, j.q)) == c_.rank;
      const Mat& v = here ? j.out : got.at(key(Kind::Aux, j.q, j.p));
      Mat& d = fwd ? x[j.q] : yr[j.p];
      for (std::int64_t e = 0; e < d.size(); e++) d.data()[e] -= v.data()[e];
    }
  });
}

void Rss::solve(Mat& b) {
  const Tree& t = c_.tree;
  const Owner& o = c_.owner;
  const int nr = b.cols(), off = c_.local_range().first;
  const double t0 = MPI_Wtime();
  CommStats& cs = c_.st.c_solve;
  std::vector<Mat> x(t.nodes()), yr(t.nodes());  // current segment, redundant part; at home
  for (int p : c_.homes(t.depth)) x[p] = b.block(t.beg[p] - off, 0, t.size(p), nr);
  const auto my = [&](const std::vector<int>& boxes) {
    std::vector<int> v;
    for (int p : boxes) if (c_.mine(p)) v.push_back(p);
    return v;
  };

  for (Level& lv : levels_) {
    if (lv.level < t.depth) {
      Exchange ex(c_.comm);
      BlockMap got;
      for (int p : c_.groups(lv.level))
        for (int ch : {2 * p, 2 * p + 1}) ex.add(key(Kind::Vec, ch), o.home(ch), o.home(p));
      ex.run([&](std::uint64_t k) -> const Mat& { return x[node(k)]; }, got, cs);
      const auto in = [&](int ch) -> const Mat& { return c_.mine(ch) ? x[ch] : got.at(key(Kind::Vec, ch)); };
      for (int p : c_.homes(lv.level)) x[p] = vcat(in(2 * p), in(2 * p + 1));
    }
    for (const auto& boxes : lv.colours) {
      const auto v = my(boxes);
      pfor(std::int64_t(v.size()), [&](std::int64_t i) {
        const Pivot& p = piv_[v[i]];
        yr[v[i]] = mul(p.tr, x[v[i]]);
        Mat s = mul(p.us, x[v[i]], 'C');
        gemm('N', 'N', -1.0, p.gs, yr[v[i]], 1.0, s);
        x[v[i]] = std::move(s);
      });
      panels(lv, boxes, true, x, yr);
    }
  }

  // Root: every process holds the full root vector.
  const int f = t.first(root_level_);
  Mat rb(root_->size(), nr);
  for (int p : c_.homes(root_level_)) rb.set(root_off_[p - f], 0, x[p]);
  share_sum(c_.comm, rb);
  root_->solve(rb, cs);
  for (int p : c_.homes(root_level_)) x[p] = rb.block(root_off_[p - f], 0, k_[p], nr);

  for (auto lv = levels_.rbegin(); lv != levels_.rend(); ++lv) {
    for (auto boxes = lv->colours.rbegin(); boxes != lv->colours.rend(); ++boxes) {
      const auto v = my(*boxes);
      pfor(std::int64_t(v.size()), [&](std::int64_t i) { gemm('N', 'N', -1.0, piv_[v[i]].hs, x[v[i]], 1.0, yr[v[i]]); });
      panels(*lv, *boxes, false, x, yr);
      pfor(std::int64_t(v.size()), [&](std::int64_t i) {
        const Pivot& p = piv_[v[i]];
        Mat s = mul(p.vs, x[v[i]]);
        gemm('N', 'N', 1.0, p.tc, yr[v[i]], 1.0, s);
        x[v[i]] = std::move(s);
      });
    }
    if (lv->level < t.depth) {
      Exchange ex(c_.comm);
      BlockMap got, src;
      for (int p : c_.groups(lv->level))
        for (int ch : {2 * p, 2 * p + 1}) {
          if (c_.mine(p)) src[key(Kind::Vec, ch)] = x[p].block(ch & 1 ? k_[2 * p] : 0, 0, k_[ch], nr);
          ex.add(key(Kind::Vec, ch), o.home(p), o.home(ch));
        }
      ex.run([&](std::uint64_t k) -> const Mat& { return src.at(k); }, src, cs);
      for (int ch : c_.homes(lv->level + 1)) x[ch] = std::move(src.at(key(Kind::Vec, ch)));
    }
  }
  for (int p : c_.homes(t.depth)) b.set(t.beg[p] - off, 0, x[p]);
  c_.st.t_solve += MPI_Wtime() - t0;
}

}  // namespace ph2
