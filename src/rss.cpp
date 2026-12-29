#include "rss.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <numeric>

namespace ph2 {

namespace {
constexpr int kSplit = 64;  // a box with more rows than this is split into parallel tasks
}  // namespace

void Rss::Split::move(int n) {  // the first n columns of r go to s
  s = hcat(s, r.block(0, 0, r.rows(), n));
  r = r.block(0, n, r.rows(), r.cols() - n);
}

// Basis extension: complement directions, sorted by fill energy; those above tau^2 go to the skeleton.  (sec:extension)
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
  std::vector<int> order(m);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return std::abs(lam[i]) > std::abs(lam[j]); });
  Mat d(m, m, false);
  for (int j = 0; j < m; j++) {
    d.set(0, j, w.block(0, order[j], m, 1));
    q.added += std::abs(lam[order[j]]) > tau * tau;
  }
  q.r = mul(q.r, d);
  q.move(q.added);
  return q;
}

// (alg:rss)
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
      // Stacked transfers, zero rows for the extension and pad coordinates of the children.  (eq:parentbasis)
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

// Local work of the pivot box: unitary change, LU of the redundant block, generators.  (alg:pivot)
void Rss::pivot(int b, Split& u, Split& v) {
  static std::mutex mtx;
  const int n = n_[b];
  Mat& a = at(near_, key(Kind::Near, b, b));
  // The rounding error of A_RR is relative to the full block, and the fill of the other blocks is relative to
  // the matrix scale (a diagonal block can be tiny): so is the pivot ratio.  (eq:guard)
  const double size = a.norm(), ref = std::max(size / std::sqrt(std::max(1.0, double(n))), c_.st.scale);
  if (!std::isfinite(size)) throw std::runtime_error("RS-S: entries of box " + std::to_string(b) + " are not finite");
  // Order of the S coordinates: basis, extension, pad.  Couplings then need no write.
  const int k0 = std::max(u.s.cols(), v.s.cols());
  u.move(k0 - u.s.cols());
  v.move(k0 - v.s.cols());
  Mat f, ar;  // f: A_RR, then its LU.  ar: A_BB V_perp.  (eq:twosided)
  std::vector<int> ip;
  double ratio = 1;
  int tries = 0;
  for (; u.r.cols() > 0; tries++) {
    ar = mul(a, v.r);
    f = mul(u.r, ar, 'C');
    const Mat rr = tries == 0 ? f : Mat();  // A_RR for the SVD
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
  // Factors and Schur complement of A_SS.  (eq:records, eq:twosided)
  Pivot& p = piv_[b];
  const int k = u.s.cols();
  const Mat as = mul(a, v.s);  // A_BB V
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

// Block (b, x) or (x, b) of the pivot box b.
struct Rss::Slot {
  int b, x;
  bool row;  // (b, x)
  int own;   // owner of the block
  std::uint64_t key(Kind k) const { return row ? ph2::key(k, b, x) : ph2::key(k, x, b); }
};
// The blocks of a colour round.  Each box has first its row slots, then as many column slots.
struct Rss::Round {
  const std::vector<int>& boxes;    // pivot boxes of 1 colour that touch this process
  BlockMap &g, &h;                  // panels of the level
  std::vector<Slot> ring, near;     // partners x in D2(b); in N(b) without b
  std::vector<std::size_t> r0, n0;  // first slot of each box in ring, in near; then the end
};
// Panel of a near slot; no matrix if this process does not have it.
struct Rss::Panel {
  const Mat* m = nullptr;
  double norm = 0;
};

// 1 colour round: steps K0 to K3, message waves W1 to W3.  (fig:round, tab:messages)
void Rss::eliminate(Level& lv, const std::vector<int>& boxes) {
  double t0 = MPI_Wtime();
  const auto lap = [&](double& acc) {
    const double t = MPI_Wtime();
    acc += t - t0;
    t0 = t;
  };
  const Owner& o = c_.owner;
  const auto slot = [&](int b, int x, bool row) { return Slot{b, x, row, row ? o.own(b, x) : o.own(x, b)}; };
  Round r{boxes, lv.g, lv.h, {}, {}, {0}, {0}};
  for (int b : boxes) {
    for (bool row : {true, false}) {
      for (int x : c_.lists.ring[b]) r.ring.push_back(slot(b, x, row));
      for (int x : c_.lists.near[b])
        if (x != b) r.near.push_back(slot(b, x, row));
    }
    r.r0.push_back(r.ring.size());
    r.n0.push_back(r.near.size());
  }
  std::vector<Mat> gram = fill_grams(r);
  lap(c_.st.t_gram);
  extend_and_pivot(r, std::move(gram));
  lap(c_.st.t_pivot);
  panels(r);
  lap(c_.st.t_panel);
  updates(r);
  lap(c_.st.t_update);
}

// K0: terms of the fill Grams at the block owners (eq:fillgram).  W1: terms to home(b), packed.
// Result: 1 term for each ring slot of a box with home here; empty if the block is below tau / 20.
std::vector<Mat> Rss::fill_grams(const Round& r) {
  std::vector<Mat> gram(r.ring.size());
  pfor(std::int64_t(gram.size()), [&](std::int64_t i) {
    const Slot& s = r.ring[i];
    if (s.own != c_.rank) return;
    const Mat& f = at(fill_, s.key(Kind::Fill));
    if (f.empty() || f.norm() <= tau_ / 20) return;
    Mat g = s.row ? mul(f, f, 'N', 'C') : mul(f, f, 'C', 'N');
    gram[i] = c_.mine(s.b) ? std::move(g) : pack_herm(g);
  });
  if (c_.procs == 1) return gram;
  const auto name = [](const Slot& s) { return s.key(s.row ? Kind::GramR : Kind::GramC); };
  Exchange ex(c_.comm);
  BlockMap out, got;
  for (std::size_t i = 0; i < gram.size(); i++) {
    const Slot& s = r.ring[i];
    ex.add(name(s), s.own, c_.owner.home(s.b));
    if (s.own == c_.rank && !c_.mine(s.b)) out[name(s)] = std::move(gram[i]);
  }
  ex.run([&](std::uint64_t k) -> const Mat& { return at(out, k); }, got, c_.st.c_factor, &out);
  for (std::size_t i = 0; i < gram.size(); i++)
    if (r.ring[i].own != c_.rank && c_.mine(r.ring[i].b)) gram[i] = std::move(at(got, name(r.ring[i])));
  return gram;
}

// K1: basis extension and pivot at home(b).
void Rss::extend_and_pivot(const Round& r, std::vector<Mat> gram) {
  std::vector<std::size_t> mine;
  for (std::size_t q = 0; q < r.boxes.size(); q++)
    if (c_.mine(r.boxes[q])) mine.push_back(q);
  std::vector<Split> sp(2 * mine.size());  // row basis, column basis of each box
  pfor(std::int64_t(sp.size()), [&](std::int64_t i) {
    const std::size_t q = mine[i / 2], half = (r.r0[q + 1] - r.r0[q]) / 2, a = r.r0[q] + (i % 2) * half;
    const int b = r.boxes[q];
    std::vector<const Mat*> part;
    for (std::size_t j = a; j < a + half; j++)
      if (!gram[j].empty()) part.push_back(&gram[j]);
    const Mat g = part.empty() ? Mat() : sum_herm(n_[b], part);
    for (std::size_t j = a; j < a + half; j++) gram[j] = Mat();
    sp[i] = extend(std::move((i % 2 ? vb_ : ub_)[b]), g, tau_);
  });
  pfor(std::int64_t(mine.size()), [&](std::int64_t i) { pivot(r.boxes[mine[i]], sp[2 * i], sp[2 * i + 1]); });
}

const Mat& Rss::Pivot::get(Kind k) const {
  switch (k) {
    case Kind::Tr: return tr;
    case Kind::Us: return us;
    case Kind::Gs: return gs;
    case Kind::Tc: return tc;
    case Kind::Vs: return vs;
    default: return hs;
  }
}

// W2: pivot records to the owners of row b and column b.
// K2: panels (eq:panels), projection of the near and fill blocks to the skeleton (eq:schur-skeleton).
void Rss::panels(const Round& r) {
  BlockMap got;
  if (c_.procs > 1) {
    Exchange ex(c_.comm);
    for (const Slot& s : r.near)
      for (Kind k : s.row ? std::array{Kind::Tr, Kind::Us, Kind::Gs} : std::array{Kind::Tc, Kind::Vs, Kind::Hs})
        ex.add(key(k, s.b), c_.owner.home(s.b), s.own);
    for (const Slot& s : r.ring) ex.add(key(s.row ? Kind::Us : Kind::Vs, s.b), c_.owner.home(s.b), s.own);
    ex.run([&](std::uint64_t k) -> const Mat& { return piv_[x_of(k)].get(kind_of(k)); }, got, c_.st.c_factor);
  }
  const auto rec = [&](Kind k, int b) -> const Mat& { return c_.mine(b) ? piv_[b].get(k) : at(got, key(k, b)); };
  const auto near_block = [&](const Slot& s) {
    Mat& a = at(near_, s.key(Kind::Near));
    Mat p;
    if (s.row) {  // H = T^r A,  A <- U^* A - G_S H
      Mat& h = at(r.h, s.key(Kind::H));
      h = mul(rec(Kind::Tr, s.b), a);
      p = mul(rec(Kind::Us, s.b), a, 'C');
      gemm('N', 'N', -1.0, rec(Kind::Gs, s.b), h, 1.0, p);
    } else {  // G = A T^c,  A <- A V - G H_S
      Mat& g = at(r.g, s.key(Kind::G));
      g = mul(a, rec(Kind::Tc, s.b));
      p = mul(a, rec(Kind::Vs, s.b));
      gemm('N', 'N', -1.0, g, rec(Kind::Hs, s.b), 1.0, p);
    }
    a = std::move(p);
  };
  const auto fill_block = [&](const Slot& s) {  // F <- U^* F  or  F V
    Mat& f = at(fill_, s.key(Kind::Fill));
    if (!f.empty()) f = s.row ? mul(rec(Kind::Us, s.b), f, 'C') : mul(f, rec(Kind::Vs, s.b));
  };
  const std::int64_t n = std::int64_t(r.near.size());
  pfor(n + std::int64_t(r.ring.size()), [&](std::int64_t i) {
    const Slot& s = i < n ? r.near[i] : r.ring[i - n];
    if (s.own == c_.rank) i < n ? near_block(s) : fill_block(s);
  });
}

// W3: panels to the owners of the targets; only panels travel, no products.  Result: 1 panel for each near slot.
std::vector<Rss::Panel> Rss::send_panels(const Round& r, BlockMap& got) {
  const auto name = [](const Slot& s) { return s.key(s.row ? Kind::H : Kind::G); };
  if (c_.procs > 1) {
    Exchange ex(c_.comm);
    for (const Slot& s : r.near)
      for (int z : c_.lists.near[s.b])
        if (z != s.b) ex.add(name(s), s.own, s.row ? c_.owner.own(z, s.x) : c_.owner.own(s.x, z));
    const auto get = [&](std::uint64_t k) -> const Mat& { return at(kind_of(k) == Kind::H ? r.h : r.g, k); };
    ex.run(get, got, c_.st.c_factor);
  }
  std::vector<Panel> pan(r.near.size());
  pfor(std::int64_t(pan.size()), [&](std::int64_t i) {
    const Slot& s = r.near[i];
    const BlockMap& from = s.own != c_.rank ? got : s.row ? r.h : r.g;
    const auto it = from.find(name(s));
    if (it != from.end()) pan[i] = {&it->second, it->second.norm()};
  });
  return pan;
}

// K3: Schur updates A(x, y) -= G(x, b) H(b, y) of near and fill blocks (eq:schur); each target has 1 writer.
void Rss::updates(const Round& r) {
  const Lists& ls = c_.lists;
  BlockMap got;
  const std::vector<Panel> pan = send_panels(r, got);
  // 1 task for each panel G(x, b): slot g; its partners H(b, y) are the slots h0 to h1 - 1.
  struct Task {
    std::size_t g, h0, h1;
    std::int64_t done = 0, skipped = 0;
    std::vector<std::array<int, 3>> log;
  };
  std::vector<Task> tasks;
  for (std::size_t q = 0; q < r.boxes.size(); q++) {
    const std::size_t h0 = r.n0[q], h1 = (h0 + r.n0[q + 1]) / 2;
    for (std::size_t g = h1; g < r.n0[q + 1]; g++)
      if (c_.owner.in_group(c_.rank, r.near[g].x)) tasks.push_back({g, h0, h1, 0, 0, {}});
  }
  // Screen: a product with |G| |H| below tau / screen changes no digit that the tolerance keeps.  (eq:screen)
  const double cut = c_.opt.screen > 0 ? tau_ / c_.opt.screen : -1;
  pfor(std::int64_t(tasks.size()), [&](std::int64_t i) {
    Task& t = tasks[i];
    const Panel& g = pan[t.g];
    const int b = r.near[t.g].b, x = r.near[t.g].x;
    std::vector<std::function<void()>> todo;
    for (std::size_t j = t.h0; j < t.h1; j++) {
      const int y = r.near[j].x;
      const Panel& h = pan[j];
      if (c_.owner.own(x, y) != c_.rank) continue;
      if (g.norm * h.norm <= cut) {
        t.skipped++;
        continue;
      }
      t.done++;
      if (c_.opt.trace) t.log.push_back({b, x, y});
      todo.push_back([&, x, y] {
        Mat& a = ls.is_near(x, y) ? at(near_, key(Kind::Near, x, y)) : at(fill_, key(Kind::Fill, x, y));
        if (a.empty()) a = Mat(g.m->rows(), h.m->cols());
        gemm('N', 'N', -1.0, *g.m, *h.m, 1.0, a);
      });
    }
    pdo(n_[b] > kSplit, todo);
  });
  for (const Task& t : tasks) {
    c_.st.updates += t.done, c_.st.skipped += t.skipped;
    trace_.insert(trace_.end(), t.log.begin(), t.log.end());
  }
}

// S x S content of a child pair: near remainder, or padded coupling plus fill; empty if it is 0.  (eq:pad)
// Each child block has 1 reader, thus it moves out.
Mat Rss::child_block(int x, int y) {
  if (c_.lists.is_near(x, y)) return std::move(at(near_, key(Kind::Near, x, y)));
  Mat m;
  const auto f = fill_.find(key(Kind::Fill, x, y));
  if (f != fill_.end()) m = std::move(f->second);
  if (!c_.lists.is_far(x, y)) return m;  // the coupling is in the block of an ancestor pair
  Mat& s = at(h_.coup, key(Kind::Coup, x, y));
  if (s.empty()) return m;
  if (m.empty()) m = Mat(k_[x], k_[y]);
  m.add(0, 0, s);
  if (!c_.opt.keep_h2) s = Mat();
  return m;
}

// (eq:parentnear, eq:parentfill)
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
  ex.run([&](std::uint64_t k) -> const Mat& { return at(part, k); }, got, c_.st.c_factor, &part);
  pfor(std::int64_t(jobs.size()), [&](std::int64_t i) {
    const auto [x, y, out] = jobs[i];
    if (ls.is_near(x, y)) *out = Mat(n_[x], n_[y]);
    for (int a : {0, 1})
      for (int b : {0, 1}) {
        const int p = 2 * x + a, q = 2 * y + b;
        const Mat m = o.own(p, q) == c_.rank ? child_block(p, q) : std::move(at(got, key(Kind::Aux, p, q)));
        if (m.empty()) continue;
        if (out->empty()) *out = Mat(n_[x], n_[y]);
        out->set(a ? k_[2 * x] : 0, b ? k_[2 * y] : 0, m);
      }
  });
  near_ = std::move(near);
  fill_ = std::move(fill);
  c_.st.t_level += MPI_Wtime() - t0;
}

// (sec:root)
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
  pfor(std::int64_t(own.size()), [&](std::int64_t i) { at(part, own[i]) = child_block(x_of(own[i]), y_of(own[i])); });
  ex.run([&](std::uint64_t k) -> const Mat& { return at(part, k); }, part, c_.st.c_factor);
  pfor(f, [&](std::int64_t j) {
    for (auto k : use[j]) {
      root_->add(root_off_[x_of(k) - f], root_off_[j], at(part, k));
      at(part, k) = Mat();
    }
  });
  near_.clear();
  fill_.clear();
}

// Products of the off-diagonal panels at the block owners, then the sums at the home of the target.
// Forward: x(q) -= G(q, p) y(p).  Backward: y(p) -= H(p, q) x(q).  p is a box of the colour, q a neighbour.
void Rss::apply_panels(Level& lv, const std::vector<int>& boxes, bool fwd, std::vector<Mat>& x, std::vector<Mat>& yr) {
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
    e1.run([&](std::uint64_t k) -> const Mat& { return (fwd ? yr : x)[x_of(k)]; }, in, c_.st.c_solve);
  }
  pfor(std::int64_t(jobs.size()), [&](std::int64_t i) {
    Job& j = jobs[i];
    if ((fwd ? o.own(j.q, j.p) : o.own(j.p, j.q)) != c_.rank) return;
    const int s = fwd ? j.p : j.q;
    const Mat& v = c_.mine(s) ? (fwd ? yr : x)[s] : at(in, key(Kind::Vec, s));
    j.out = mul(fwd ? at(lv.g, key(Kind::G, j.q, j.p)) : at(lv.h, key(Kind::H, j.p, j.q)), v);
  });
  e2.run([&](std::uint64_t k) -> const Mat& { return *out.at(k); }, got, c_.st.c_solve);
  pfor(std::int64_t(sums.size()), [&](std::int64_t i) {
    for (std::size_t a = sums[i][0]; a < sums[i][1]; a++) {
      const Job& j = jobs[a];
      const bool here = (fwd ? o.own(j.q, j.p) : o.own(j.p, j.q)) == c_.rank;
      const Mat& v = here ? j.out : at(got, key(Kind::Aux, j.q, j.p));
      Mat& d = fwd ? x[j.q] : yr[j.p];
      for (std::int64_t e = 0; e < d.size(); e++) d.data()[e] -= v.data()[e];
    }
  });
}

// (alg:solve, eq:forward, eq:backward-sweep)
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
      ex.run([&](std::uint64_t k) -> const Mat& { return x[x_of(k)]; }, got, cs);
      const auto in = [&](int ch) -> const Mat& { return c_.mine(ch) ? x[ch] : at(got, key(Kind::Vec, ch)); };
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
      apply_panels(lv, boxes, true, x, yr);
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
      apply_panels(*lv, *boxes, false, x, yr);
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
      ex.run([&](std::uint64_t k) -> const Mat& { return at(src, k); }, src, cs);
      for (int ch : c_.homes(lv->level + 1)) x[ch] = std::move(at(src, key(Kind::Vec, ch)));
    }
  }
  for (int p : c_.homes(t.depth)) b.set(t.beg[p] - off, 0, x[p]);
  c_.st.t_solve += MPI_Wtime() - t0;
}

}  // namespace ph2
