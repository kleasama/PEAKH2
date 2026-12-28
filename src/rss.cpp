#include "rss.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>

namespace ph2 {

namespace {
const Mat& at(const BlockMap& m, std::uint64_t k) {
  const auto it = m.find(k);
  if (it == m.end()) throw std::logic_error("block " + std::to_string(k) + " is missing");
  return it->second;
}
int node(std::uint64_t k) { return int((k >> 29) & 0x1fffffff); }
int other(std::uint64_t k) { return int(k & 0x1fffffff); }
Kind kind(std::uint64_t k) { return Kind(k >> 58); }

// Orthonormal split of the box space: skeleton basis s, complement r.
struct Split {
  Mat s, r;
  void move(int n) {  // the first n columns of r go to s
    s = hcat(s, r.block(0, 0, r.rows(), n));
    r = r.block(0, n, r.rows(), r.cols() - n);
  }
};

// Basis extension: complement directions, sorted by fill energy; those above tau^2 go to the skeleton.
Split extend(const Mat& u, const Mat& gram, double tau) {
  Split q{u, complement(u)};
  const int m = q.r.cols();
  if (gram.empty() || m == 0) return q;
  const Mat g = mul(q.r, mul(gram, q.r), 'C');
  double trace = 0;
  for (int i = 0; i < m; i++) trace += g(i, i).real();
  if (trace <= tau * tau) return q;
  std::vector<double> lam;
  Mat w;
  herm_eig(g, lam, w);
  Mat d(m, m, false);
  int k = 0;
  for (int j = 0; j < m; j++) {
    d.set(0, j, w.block(0, m - 1 - j, m, 1));
    k += lam[m - 1 - j] > tau * tau;
  }
  q.r = mul(q.r, d);
  q.move(k);
  return q;
}

// Directions of b that are not in span(a): sine above tol.
Mat missing(const Mat& a, const Mat& b, double tol) {
  Mat z = b;
  gemm('N', 'N', -1.0, a, mul(a, b, 'C'), 1.0, z);
  std::vector<double> lam;
  Mat w;
  herm_eig(mul(z, z, 'N', 'C'), lam, w);
  const int n = int(lam.size());
  int k = 0;
  while (k < n - a.cols() && lam[n - 1 - k] > tol * tol) k++;
  Mat d(n, k, false);
  for (int j = 0; j < k; j++) d.set(0, j, w.block(0, n - 1 - j, n, 1));
  return d;
}
}  // namespace

Rss::Rss(Context& c, H2& h) : c_(c), h_(h) {
  const Tree& t = c.tree;
  const double t0 = MPI_Wtime();
  n_.assign(t.nodes(), 0);
  k_.assign(t.nodes(), 0);
  piv_.resize(t.nodes());
  ub_.resize(t.nodes());
  vb_.resize(t.nodes());
  for (int x = t.first(t.depth); x < t.nodes(); x++) n_[x] = t.size(x);

  // Scale of the matrix: the largest 2-norm of a leaf diagonal block (equal for any process count).
  const auto leaves = c.homes(t.depth);
  std::vector<double> nrm(leaves.size());
  pfor(std::int64_t(leaves.size()),
       [&](std::int64_t i) { nrm[i] = norm2(at(h.near, key(Kind::Near, leaves[i], leaves[i]))); });
  for (double v : nrm) c.st.scale = std::max(c.st.scale, v);
  MPI_Allreduce(MPI_IN_PLACE, &c.st.scale, 1, MPI_DOUBLE, MPI_MAX, c.comm);
  tau_ = c.opt.eps * c.st.scale;

  if (c.opt.keep_h2) near_ = h.near; else near_ = std::move(h.near);
  const int top = c.lists.top;
  for (int l = t.depth; l >= top; l--) {
    if (l < t.depth) assemble_parent(l);
    levels_.push_back({l, {}, {}, {}});
    Level& lv = levels_.back();
    for (int x : c.homes(l)) {
      if (l == t.depth) {
        ub_[x] = h.u[x];
        vb_[x] = h.v[x];
        continue;
      }
      // Stacked transfers, zero rows for the extension and pad coordinates of the children.
      const int k0 = k_[2 * x], n = n_[x];
      for (int s : {0, 1}) {
        const Mat& e = (s ? h.v : h.u)[x];
        const int r0 = (s ? h.rv : h.ru)[2 * x];
        Mat b(n, e.cols());
        b.set(0, 0, e.block(0, 0, r0, e.cols()));
        b.set(k0, 0, e.block(r0, 0, e.rows() - r0, e.cols()));
        (s ? vb_ : ub_)[x] = std::move(b);
      }
    }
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
  c.st.t_root = MPI_Wtime() - t1;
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
  c.st.t_factor = MPI_Wtime() - t0;
}

// Local work of the pivot box: extended bases, unitary change, LU of the redundant block.
void Rss::pivot(int b, const Mat* gr, const Mat* gc) {
  static std::mutex mtx;
  const int n = n_[b];
  Mat& a = near_.at(key(Kind::Near, b, b));
  Split u = extend(ub_[b], *gr, tau_), v = extend(vb_[b], *gc, tau_);
  const int add = u.s.cols() + v.s.cols() - ub_[b].cols() - vb_[b].cols();
  Mat f;
  std::vector<int> ip;
  double ratio = 1;
  int tries = 0;
  for (;; tries++) {
    // Order of the S coordinates: basis, extension, pad.  Couplings then need no write.
    const int k = std::max(u.s.cols(), v.s.cols());
    u.move(k - u.s.cols());
    v.move(k - v.s.cols());
    f = mul(mul(u.r, a, 'C'), v.r);
    lu(f, ip);
    double lo = 1e300, hi = 0;
    for (int i = 0; i < n - k; i++) {
      lo = std::min(lo, std::abs(f(i, i)));
      hi = std::max(hi, std::abs(f(i, i)));
    }
    ratio = n == k ? 1 : hi > 0 ? lo / hi : 0;
    if (ratio >= c_.opt.guard) break;
    if (tries == 0) {
      // Common skeleton space: the angles between the row and column spaces cause the small pivots.
      const Mat du = missing(u.s, v.s, 0.1), dv = missing(v.s, u.s, 0.1);
      u.s = hcat(u.s, du);
      v.s = hcat(v.s, dv);
      u.r = complement(u.s);
      v.r = complement(v.s);
    } else {  // last resort: no redundant part
      u.move(u.r.cols());
      v.move(v.r.cols());
    }
  }
  Pivot& p = piv_[b];
  const int k = u.s.cols();
  p.tr = u.r.adjoint();
  lu_left_lower(f, ip, p.tr);
  p.tc = std::move(v.r);
  lu_right_upper(f, p.tc);
  p.hs = mul(mul(p.tr, a), v.s);
  p.gs = mul(u.s, mul(a, p.tc), 'C');
  Mat s = mul(mul(u.s, a, 'C'), v.s);
  gemm('N', 'N', -1.0, p.gs, p.hs, 1.0, s);
  a = std::move(s);
  p.us = std::move(u.s);
  p.vs = std::move(v.s);
  const std::lock_guard<std::mutex> lock(mtx);
  k_[b] = k;
  added_ += add;
  guarded_ += tries > 0;
  min_pivot_ = std::min(min_pivot_, ratio);
}

// One colour round: Gram, pivot, panel, update; an exchange before each of the last 3.
void Rss::eliminate(Level& lv, const std::vector<int>& boxes) {
  const Owner& o = c_.owner;
  const Lists& ls = c_.lists;
  const int me = c_.rank;
  CommStats& cs = c_.st.c_factor;
  BlockMap tmp;
  double t0 = MPI_Wtime();
  const auto lap = [&](double& acc) {
    const double t = MPI_Wtime();
    acc += t - t0;
    t0 = t;
  };

  // Fill Grams at the block owners.  A block below the threshold is not used (its bound: tau / 20).
  struct GramJob {
    const Mat* f;
    bool row;
    Mat* out;
  };
  std::vector<GramJob> gj;
  Exchange e1(c_.comm);
  for (int b : boxes)
    for (int m : ls.ring[b]) {
      const auto kr = key(Kind::GramR, b, m), kc = key(Kind::GramC, m, b);
      for (bool row : {true, false}) {
        const int own = row ? o.own(b, m) : o.own(m, b);
        e1.add(row ? kr : kc, own, o.home(b));
        if (own != me) continue;
        Mat& out = tmp[row ? kr : kc];
        const auto it = fill_.find(row ? key(Kind::Fill, b, m) : key(Kind::Fill, m, b));
        if (it != fill_.end()) gj.push_back({&it->second, row, &out});
      }
    }
  pfor(std::int64_t(gj.size()), [&](std::int64_t i) {
    const GramJob& g = gj[i];
    if (g.f->norm() > tau_ / 20) *g.out = g.row ? mul(*g.f, *g.f, 'N', 'C') : mul(*g.f, *g.f, 'C', 'N');
  });
  e1.run([&](std::uint64_t k) -> const Mat& { return at(tmp, k); }, tmp, cs);
  lap(c_.st.t_gram);

  std::vector<int> mine;
  for (int b : boxes)
    if (c_.mine(b)) mine.push_back(b);
  pfor(std::int64_t(mine.size()), [&](std::int64_t i) {
    const int b = mine[i];
    Mat gr, gc;
    for (int m : ls.ring[b]) {
      const Mat &r = at(tmp, key(Kind::GramR, b, m)), &q = at(tmp, key(Kind::GramC, m, b));
      if (!r.empty()) { if (gr.empty()) gr = r; else gr.add(0, 0, r); }
      if (!q.empty()) { if (gc.empty()) gc = q; else gc.add(0, 0, q); }
    }
    pivot(b, &gr, &gc);
  });
  tmp.clear();
  lap(c_.st.t_pivot);

  // Pivot records to the owners of row b and column b.
  Exchange e2(c_.comm);
  for (int b : boxes) {
    const int h = o.home(b);
    for (int y : ls.near[b]) {
      if (y == b) continue;
      for (Kind k : {Kind::Tr, Kind::Us, Kind::Gs}) e2.add(key(k, b), h, o.own(b, y));
      for (Kind k : {Kind::Tc, Kind::Vs, Kind::Hs}) e2.add(key(k, b), h, o.own(y, b));
    }
    for (int m : ls.ring[b]) {
      e2.add(key(Kind::Us, b), h, o.own(b, m));
      e2.add(key(Kind::Vs, b), h, o.own(m, b));
    }
  }
  const auto rec = [&](Kind k, int b) -> const Mat& {
    if (!c_.mine(b)) return at(tmp, key(k, b));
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
  e2.run([&](std::uint64_t k) -> const Mat& { return rec(kind(k), node(k)); }, tmp, cs);
  struct PanelJob {
    int b;
    Mat *a, *out;
    bool row;
  };
  std::vector<PanelJob> pj;
  Exchange e3(c_.comm);
  for (int b : boxes) {
    for (int y : ls.near[b]) {
      if (y == b) continue;
      if (o.own(b, y) == me) pj.push_back({b, &near_.at(key(Kind::Near, b, y)), &lv.h[key(Kind::H, b, y)], true});
      if (o.own(y, b) == me) pj.push_back({b, &near_.at(key(Kind::Near, y, b)), &lv.g[key(Kind::G, y, b)], false});
      for (int x : ls.near[b]) {
        if (x == b) continue;
        e3.add(key(Kind::H, b, y), o.own(b, y), o.own(x, y));
        e3.add(key(Kind::G, y, b), o.own(y, b), o.own(y, x));
      }
    }
    for (int m : ls.ring[b])
      for (bool row : {true, false}) {
        const auto it = fill_.find(row ? key(Kind::Fill, b, m) : key(Kind::Fill, m, b));
        if (it != fill_.end()) pj.push_back({b, &it->second, nullptr, row});
      }
  }
  pfor(std::int64_t(pj.size()), [&](std::int64_t i) {
    const PanelJob& j = pj[i];
    if (j.row) {
      Mat s = mul(rec(Kind::Us, j.b), *j.a, 'C');
      if (j.out) {
        *j.out = mul(rec(Kind::Tr, j.b), *j.a);
        gemm('N', 'N', -1.0, rec(Kind::Gs, j.b), *j.out, 1.0, s);
      }
      *j.a = std::move(s);
    } else {
      Mat s = mul(*j.a, rec(Kind::Vs, j.b));
      if (j.out) {
        *j.out = mul(*j.a, rec(Kind::Tc, j.b));
        gemm('N', 'N', -1.0, *j.out, rec(Kind::Hs, j.b), 1.0, s);
      }
      *j.a = std::move(s);
    }
  });
  tmp.clear();
  lap(c_.st.t_panel);

  // Schur updates: only panels travel, each target block has 1 writer.
  e3.run([&](std::uint64_t k) -> const Mat& { return at(kind(k) == Kind::H ? lv.h : lv.g, k); }, tmp, cs);
  struct UpdateJob {
    const Mat *g, *h;
    std::uint64_t k;
    int b;
    Mat* a;
  };
  std::vector<UpdateJob> uj;
  std::unordered_map<const Mat*, double> nrm;
  for (int b : boxes)
    for (int x : ls.near[b]) {
      if (x == b || !o.in_group(me, x)) continue;
      const Mat* g = nullptr;
      for (int y : ls.near[b]) {
        if (y == b || o.own(x, y) != me) continue;
        if (!g) g = &at(o.own(x, b) == me ? lv.g : tmp, key(Kind::G, x, b));
        const Mat* h = &at(o.own(b, y) == me ? lv.h : tmp, key(Kind::H, b, y));
        uj.push_back({g, h, key(ls.is_near(x, y) ? Kind::Near : Kind::Fill, x, y), b, nullptr});
        nrm[g] = nrm[h] = 0;
      }
    }
  // Screen: a product with |G| |H| below tau / screen changes no digit that the tolerance keeps.
  if (c_.opt.screen > 0) {
    std::vector<std::pair<const Mat*, double*>> v;
    for (auto& e : nrm) v.emplace_back(e.first, &e.second);
    pfor(std::int64_t(v.size()), [&](std::int64_t i) { *v[i].second = v[i].first->norm(); });
    const double cut = tau_ / c_.opt.screen;
    c_.st.skipped += std::int64_t(std::erase_if(uj, [&](const UpdateJob& j) { return nrm[j.g] * nrm[j.h] <= cut; }));
  }
  c_.st.updates += std::int64_t(uj.size());
  if (c_.opt.trace)
    for (const UpdateJob& j : uj) trace_.push_back({j.b, node(j.k), other(j.k)});
  for (UpdateJob& j : uj) j.a = kind(j.k) == Kind::Near ? &near_.at(j.k) : &fill_[j.k];
  pfor(std::int64_t(uj.size()), [&](std::int64_t i) {
    const UpdateJob& j = uj[i];
    if (j.a->empty()) *j.a = Mat(j.g->rows(), j.h->cols());
    gemm('N', 'N', -1.0, *j.g, *j.h, 1.0, *j.a);
  });
  lap(c_.st.t_update);
}

// S x S content of a child pair: near remainder, or padded coupling plus fill.
Mat Rss::child_block(int x, int y) {
  if (c_.lists.is_near(x, y)) return std::move(near_.at(key(Kind::Near, x, y)));
  Mat m;
  const auto f = fill_.find(key(Kind::Fill, x, y));
  if (f != fill_.end()) m = std::move(f->second);
  const auto s = h_.coup.find(key(Kind::Coup, x, y));
  // A far pair of an admissible parent pair is in the parent coupling, not here.
  if (s != h_.coup.end()) {
    if (m.rows() != k_[x] || m.cols() != k_[y]) m = Mat(k_[x], k_[y]);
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
  Exchange ex(c_.comm);
  BlockMap part;
  struct Job {
    int x, y;
    Mat* out;
  };
  std::vector<Job> jobs;
  for (int x : c_.groups(l))
    for (const auto* v : {&ls.near[x], &ls.ring[x]})
      for (int y : *v) {
        const int dst = o.own(x, y);
        if (dst == c_.rank) jobs.push_back({x, y, v == &ls.near[x] ? &near_[key(Kind::Near, x, y)] : &fill_[key(Kind::Fill, x, y)]});
        for (int a : {2 * x, 2 * x + 1})
          for (int b : {2 * y, 2 * y + 1}) {
            const auto k = key(Kind::Aux, a, b);
            if (o.own(a, b) == c_.rank) part[k] = child_block(a, b);
            ex.add(k, o.own(a, b), dst);
          }
      }
  ex.run([&](std::uint64_t k) -> const Mat& { return at(part, k); }, part, c_.st.c_factor);
  const auto old = [&](std::uint64_t k) { return level_of(node(k)) != l; };
  pfor(std::int64_t(jobs.size()), [&](std::int64_t i) {
    const Job& j = jobs[i];
    bool any = ls.is_near(j.x, j.y);
    for (int a : {0, 1})
      for (int b : {0, 1}) any = any || !at(part, key(Kind::Aux, 2 * j.x + a, 2 * j.y + b)).empty();
    if (!any) return;
    Mat m(n_[j.x], n_[j.y]);
    for (int a : {0, 1})
      for (int b : {0, 1})
        m.set(a ? k_[2 * j.x] : 0, b ? k_[2 * j.y] : 0, at(part, key(Kind::Aux, 2 * j.x + a, 2 * j.y + b)));
    *j.out = std::move(m);
  });
  std::erase_if(near_, [&](const auto& e) { return old(e.first); });
  std::erase_if(fill_, [&](const auto& e) { return old(e.first) || e.second.empty(); });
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
  std::vector<std::uint64_t> use;
  for (int x = f; x < 2 * f; x++)
    for (int y = f; y < 2 * f; y++) {
      const auto k = key(Kind::Aux, x, y);
      if (o.own(x, y) == c_.rank) part[k] = child_block(x, y);
      if (k_[x] == 0 || k_[y] == 0) continue;
      bool here = false;
      for (int q = root_->tile_of(root_off_[y - f]); q <= root_->tile_of(root_off_[y - f + 1] - 1); q++) {
        ex.add(k, o.own(x, y), root_->home(q));
        here = here || root_->home(q) == c_.rank;
      }
      if (here) use.push_back(k);
    }
  ex.run([&](std::uint64_t k) -> const Mat& { return at(part, k); }, part, c_.st.c_factor);
  for (auto k : use) root_->add(root_off_[node(k) - f], root_off_[other(k) - f], at(part, k));
  near_.clear();
  fill_.clear();
}

void Rss::solve(Mat& b) {
  const Tree& t = c_.tree;
  const Owner& o = c_.owner;
  const Lists& ls = c_.lists;
  const int nr = b.cols(), me = c_.rank, off = c_.local_range().first;
  const double t0 = MPI_Wtime();
  CommStats& cs = c_.st.c_solve;
  std::vector<Mat> x(t.nodes()), yr(t.nodes());  // current segment, redundant part; at home
  for (int p : c_.homes(t.depth)) x[p] = b.block(t.beg[p] - off, 0, t.size(p), nr);
  struct Job {
    int x, b;
    Mat* out;
  };
  // Products of the off-diagonal panels at the block owners, then the sums at the segment home.
  const auto panels = [&](Level& lv, const std::vector<int>& boxes, bool fwd) {
    BlockMap in, out;
    Exchange e1(c_.comm), e2(c_.comm);
    std::vector<Job> jobs, sums;
    std::vector<int> tgt;
    for (int p : boxes)
      for (int q : ls.near[p]) {
        if (q == p) continue;
        // Forward: segment q gets -G(q, p) y(p).  Backward: segment p gets -H(p, q) x(q).
        const int own = fwd ? o.own(q, p) : o.own(p, q), src = fwd ? p : q, dst = fwd ? q : p;
        e1.add(key(Kind::Vec, src), o.home(src), own);
        e2.add(key(Kind::Aux, q, p), own, o.home(dst));
        if (own == me) jobs.push_back({q, p, &out[key(Kind::Aux, q, p)]});
        if (o.home(dst) == me) sums.push_back({q, p, nullptr});
      }
    e1.run([&](std::uint64_t k) -> const Mat& { return fwd ? yr[node(k)] : x[node(k)]; }, in, cs);
    pfor(std::int64_t(jobs.size()), [&](std::int64_t i) {
      const Job& j = jobs[i];
      const int s = fwd ? j.b : j.x;
      const Mat& v = c_.mine(s) ? (fwd ? yr : x)[s] : at(in, key(Kind::Vec, s));
      *j.out = mul(fwd ? at(lv.g, key(Kind::G, j.x, j.b)) : at(lv.h, key(Kind::H, j.b, j.x)), v);
    });
    e2.run([&](std::uint64_t k) -> const Mat& { return at(out, k); }, out, cs);
    for (const Job& s : sums) {
      Mat& d = fwd ? x[s.x] : yr[s.b];
      const Mat& v = at(out, key(Kind::Aux, s.x, s.b));
      for (std::int64_t i = 0; i < d.size(); i++) d.data()[i] -= v.data()[i];
    }
  };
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
      panels(lv, boxes, true);
    }
  }

  // Root: every process holds the full root vector.
  const int f = t.first(root_level_);
  Mat rb(root_->size(), nr);
  for (int p : c_.homes(root_level_)) rb.set(root_off_[p - f], 0, x[p]);
  MPI_Allreduce(MPI_IN_PLACE, rb.data(), int(2 * rb.size()), MPI_DOUBLE, MPI_SUM, c_.comm);
  root_->solve(rb, cs);
  for (int p : c_.homes(root_level_)) x[p] = rb.block(root_off_[p - f], 0, k_[p], nr);

  for (auto lv = levels_.rbegin(); lv != levels_.rend(); ++lv) {
    for (auto boxes = lv->colours.rbegin(); boxes != lv->colours.rend(); ++boxes) {
      const auto v = my(*boxes);
      for (int p : v) gemm('N', 'N', -1.0, piv_[p].hs, x[p], 1.0, yr[p]);
      panels(*lv, *boxes, false);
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
      for (int ch : c_.homes(lv->level + 1)) x[ch] = std::move(src.at(key(Kind::Vec, ch)));
    }
  }
  for (int p : c_.homes(t.depth)) b.set(t.beg[p] - off, 0, x[p]);
  c_.st.t_solve += MPI_Wtime() - t0;
}

}  // namespace ph2
