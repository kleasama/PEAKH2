// Elimination phase of the RS-S LU: levels, colour rounds, parent blocks, root.  (alg:rss)
#include <algorithm>
#include <cmath>

#include "rss.hpp"
#include "threads.hpp"

namespace ph2 {

namespace {
enum Side { kRow, kCol };  // of a pivot box b: its blocks (b, x), its blocks (x, b)
// Block (b, x) or (x, b) of the pivot box b.
struct Slot {
  int b, x;
  Side side;
  int own;  // owner of the block
  std::uint64_t key(Kind k) const { return side == kRow ? ph2::key(k, b, x) : ph2::key(k, x, b); }
};
struct Range {
  std::size_t begin, end;
};
// The blocks of a colour round.
struct Round {
  struct Box {
    int b;
    std::array<Range, 2> ring, near;  // [side]: its slots
  };
  BlockMap &g, &h;               // panels of the level
  std::vector<Box> boxes;        // pivot boxes of 1 colour that touch this process
  std::vector<Slot> ring, near;  // partners x in D2(b); in N(b) without b
};
// Panel of a near slot; no matrix if this process does not have it.
struct Panel {
  const Mat* m = nullptr;
  double norm = 0;
};

const Mat& record(const Pivot& p, Kind k) {
  switch (k) {
    case Kind::Tr: return p.tr;
    case Kind::Us: return p.us;
    case Kind::Gs: return p.gs;
    case Kind::Tc: return p.tc;
    case Kind::Vs: return p.vs;
    default: return p.hs;
  }
}

// The working state of the LU.  It dies when the factors are complete.
class Elimination {
 public:
  Elimination(Context& c, H2& h);
  Factors run();

 private:
  void open_level(int level);
  void take_bases(int level);
  std::vector<int> touching(const std::vector<int>& boxes) const;
  Round make_round(Factors::Level& lv) const;                      // of the last colour of lv
  void eliminate(const Round& r);                                  // 1 colour: K0 to K3
  std::vector<Mat> fill_grams(const Round& r);                     // K0, W1
  void extend_and_pivot(const Round& r, std::vector<Mat> gram);    // K1
  void panels(const Round& r);                                     // W2, K2
  std::vector<Panel> send_panels(const Round& r, BlockMap& got);   // W3
  void updates(const Round& r);                                    // W3, K3
  Mat child_block(int x, int y);
  void assemble_parent(int level);  // near and fill blocks of a level, each from its 4 child blocks
  void assemble_root(int level);    // dense root from all blocks of the level

  Context& c_;
  H2& h_;
  const double tau_;                       // absolute fill threshold eps * s
  std::array<std::vector<Mat>, 2> basis_;  // [side][box]: bases in active coordinates, at home
  BlockMap near_, fill_;                   // working blocks of the current level
  Factors f_;
};

Elimination::Elimination(Context& c, H2& h) : c_(c), h_(h), tau_(c.opt.eps * c.norm) {
  const Tree& t = c.tree;
  f_.n.assign(t.nodes(), 0);
  f_.k.assign(t.nodes(), 0);
  f_.pivot.resize(t.nodes());
  for (auto& v : basis_) v.resize(t.nodes());
  for (int x = t.first(t.depth); x < t.nodes(); x++) f_.n[x] = t.size(x);
  near_ = c.opt.keep_h2 ? BlockMap(h.near) : std::move(h.near);
}

Factors Elimination::run() {
  const Tree& t = c_.tree;
  const int top = c_.lists.top;
  for (int l = t.depth; l >= top; l--) {
    if (l < t.depth) assemble_parent(l);
    open_level(l);
    take_bases(l);
    Factors::Level& lv = f_.levels.back();
    for (const auto& colour : colour_level(t, c_.lists, l)) {
      lv.colours.push_back(touching(colour));
      eliminate(make_round(lv));
    }
    share_max(c_.comm, f_.k);
  }
  f_.root_level = std::min(top, t.depth);
  if (top > t.depth)  // no far block: the root is the whole matrix
    for (int x = t.first(t.depth); x < t.nodes(); x++) f_.k[x] = f_.n[x];
  const Timer timer{c_.st.t_root};
  assemble_root(f_.root_level);
  f_.root->factor(c_.st.c_factor);
  return std::move(f_);
}

// Map entries of a level: later loops only look them up, so that threads can do it.
void Elimination::open_level(int l) {
  f_.levels.push_back({l, {}, {}, {}});
  Factors::Level& lv = f_.levels.back();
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

void Elimination::take_bases(int l) {
  const auto boxes = c_.homes(l);
  const bool keep = c_.opt.keep_h2;
  pfor(2 * std::int64_t(boxes.size()), [&](std::int64_t i) {
    const int x = boxes[i / 2];
    const Side side = Side(i % 2);
    Mat &from = (side == kRow ? h_.u : h_.v)[x], &to = basis_[side][x];
    if (l == c_.tree.depth) {
      to = keep ? Mat(from) : std::move(from);
      return;
    }
    // Stacked transfers, zero rows for the extension and pad coordinates of the children.  (eq:parentbasis)
    const int rows = (side == kRow ? h_.ru : h_.rv)[2 * x];
    to = Mat(f_.n[x], from.cols());
    to.set(0, 0, from.block(0, 0, rows, from.cols()));
    to.set(f_.k[2 * x], 0, from.block(rows, 0, from.rows() - rows, from.cols()));
    if (!keep) from = Mat();
  });
}

// The boxes with a near or ring partner in the group of this process.
std::vector<int> Elimination::touching(const std::vector<int>& boxes) const {
  const auto here = [&](int x) { return c_.owner.in_group(c_.rank, x); };
  std::vector<int> v;
  for (int b : boxes) {
    const auto &near = c_.lists.near[b], &ring = c_.lists.ring[b];
    if (std::any_of(near.begin(), near.end(), here) || std::any_of(ring.begin(), ring.end(), here)) v.push_back(b);
  }
  return v;
}

// 1 colour round: steps K0 to K3, message waves W1 to W3.  (fig:round, tab:messages)
void Elimination::eliminate(const Round& r) {
  extend_and_pivot(r, fill_grams(r));
  panels(r);
  updates(r);
}

Round Elimination::make_round(Factors::Level& lv) const {
  const auto append = [&](std::vector<Slot>& slots, const std::vector<int>& partners, int b, Side side) {
    const std::size_t begin = slots.size();
    for (int x : partners)
      if (x != b) slots.push_back({b, x, side, side == kRow ? c_.owner.own(b, x) : c_.owner.own(x, b)});
    return Range{begin, slots.size()};
  };
  Round r{lv.g, lv.h, {}, {}, {}};
  for (int b : lv.colours.back()) {
    const auto &ring = c_.lists.ring[b], &near = c_.lists.near[b];
    r.boxes.push_back({b,
                       {append(r.ring, ring, b, kRow), append(r.ring, ring, b, kCol)},
                       {append(r.near, near, b, kRow), append(r.near, near, b, kCol)}});
  }
  return r;
}

// K0: terms of the fill Grams at the block owners (eq:fillgram).  W1: terms to home(b), packed.
// Result: 1 term for each ring slot of a box with home here; empty if the block is below tau / 20.
std::vector<Mat> Elimination::fill_grams(const Round& r) {
  const Timer timer{c_.st.t_gram};
  std::vector<Mat> gram(r.ring.size());
  pfor(std::int64_t(gram.size()), [&](std::int64_t i) {
    const Slot& s = r.ring[i];
    if (s.own != c_.rank) return;
    const Mat& f = at(fill_, s.key(Kind::Fill));
    if (f.empty() || f.norm() <= tau_ / 20) return;
    Mat g = s.side == kRow ? mul(f, f, 'N', 'C') : mul(f, f, 'C', 'N');
    gram[i] = c_.mine(s.b) ? std::move(g) : pack_herm(g);
  });
  if (c_.procs == 1) return gram;
  const auto name = [](const Slot& s) { return s.key(s.side == kRow ? Kind::GramR : Kind::GramC); };
  Exchange ex(c_.comm);
  BlockMap out, got;
  for (std::size_t i = 0; i < gram.size(); i++) {
    const Slot& s = r.ring[i];
    ex.add(name(s), s.own, c_.owner.home(s.b));
    if (s.own == c_.rank && !c_.mine(s.b)) out[name(s)] = std::move(gram[i]);
  }
  ex.run(out, got, c_.st.c_factor, &out);
  for (std::size_t i = 0; i < gram.size(); i++)
    if (r.ring[i].own != c_.rank && c_.mine(r.ring[i].b)) gram[i] = std::move(at(got, name(r.ring[i])));
  return gram;
}

// K1: basis extension and pivot at home(b).
void Elimination::extend_and_pivot(const Round& r, std::vector<Mat> gram) {
  const Timer timer{c_.st.t_pivot};
  std::vector<const Round::Box*> mine;
  for (const Round::Box& box : r.boxes)
    if (c_.mine(box.b)) mine.push_back(&box);
  std::vector<std::array<Split, 2>> basis(mine.size());  // [box][side]
  pfor(2 * std::int64_t(mine.size()), [&](std::int64_t i) {
    const Side side = Side(i % 2);
    const int b = mine[i / 2]->b;
    const auto [begin, end] = mine[i / 2]->ring[side];
    std::vector<const Mat*> part;
    for (std::size_t j = begin; j < end; j++)
      if (!gram[j].empty()) part.push_back(&gram[j]);
    const Mat g = part.empty() ? Mat() : sum_herm(f_.n[b], part);
    for (std::size_t j = begin; j < end; j++) gram[j] = Mat();
    basis[i / 2][side] = extend(std::move(basis_[side][b]), g, tau_);
  });
  pfor(std::int64_t(mine.size()), [&](std::int64_t i) {
    const int b = mine[i]->b;
    Mat& a = at(near_, key(Kind::Near, b, b));
    if (!std::isfinite(a.norm()))
      throw std::runtime_error("RS-S: entries of box " + std::to_string(b) + " are not finite");
    f_.pivot[b] = eliminate_box(a, std::move(basis[i][kRow]), std::move(basis[i][kCol]), c_.norm, c_.opt.guard);
    f_.k[b] = f_.pivot[b].us.cols();
  });
}

// W2: pivot records to the owners of row b and column b.
// K2: panels (eq:panels), projection of the near and fill blocks to the skeleton (eq:schur-skeleton).
void Elimination::panels(const Round& r) {
  const Timer timer{c_.st.t_panel};
  BlockMap got;
  if (c_.procs > 1) {
    Exchange ex(c_.comm);
    for (const Slot& s : r.near)
      for (Kind k : s.side == kRow ? std::array{Kind::Tr, Kind::Us, Kind::Gs}
                                   : std::array{Kind::Tc, Kind::Vs, Kind::Hs})
        ex.add(key(k, s.b), c_.owner.home(s.b), s.own);
    for (const Slot& s : r.ring) ex.add(key(s.side == kRow ? Kind::Us : Kind::Vs, s.b), c_.owner.home(s.b), s.own);
    ex.run([&](std::uint64_t k) -> const Mat& { return record(f_.pivot[x_of(k)], kind_of(k)); }, got, c_.st.c_factor);
  }
  const auto rec = [&](Kind k, int b) -> const Mat& {
    return c_.mine(b) ? record(f_.pivot[b], k) : at(got, key(k, b));
  };
  const auto near_block = [&](const Slot& s) {
    Mat& a = at(near_, s.key(Kind::Near));
    Mat p;
    if (s.side == kRow) {  // H = T^r A,  A <- U^* A - G_S H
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
    if (!f.empty()) f = s.side == kRow ? mul(rec(Kind::Us, s.b), f, 'C') : mul(f, rec(Kind::Vs, s.b));
  };
  const std::int64_t n = std::int64_t(r.near.size());
  pfor(n + std::int64_t(r.ring.size()), [&](std::int64_t i) {
    const Slot& s = i < n ? r.near[i] : r.ring[i - n];
    if (s.own == c_.rank) i < n ? near_block(s) : fill_block(s);
  });
}

// W3: panels to the owners of the targets; only panels travel, no products.  Result: 1 panel for each near slot.
std::vector<Panel> Elimination::send_panels(const Round& r, BlockMap& got) {
  const auto name = [](const Slot& s) { return s.key(s.side == kRow ? Kind::H : Kind::G); };
  if (c_.procs > 1) {
    Exchange ex(c_.comm);
    for (const Slot& s : r.near)
      for (int z : c_.lists.near[s.b])
        if (z != s.b) ex.add(name(s), s.own, s.side == kRow ? c_.owner.own(z, s.x) : c_.owner.own(s.x, z));
    const auto get = [&](std::uint64_t k) -> const Mat& { return at(kind_of(k) == Kind::H ? r.h : r.g, k); };
    ex.run(get, got, c_.st.c_factor);
  }
  std::vector<Panel> pan(r.near.size());
  pfor(std::int64_t(pan.size()), [&](std::int64_t i) {
    const Slot& s = r.near[i];
    const BlockMap& from = s.own != c_.rank ? got : s.side == kRow ? r.h : r.g;
    const auto it = from.find(name(s));
    if (it != from.end()) pan[i] = {&it->second, it->second.norm()};
  });
  return pan;
}

// K3: Schur updates A(x, y) -= G(x, b) H(b, y) of near and fill blocks (eq:schur); each target has 1 writer.
void Elimination::updates(const Round& r) {
  const Timer timer{c_.st.t_update};
  const Lists& ls = c_.lists;
  BlockMap got;
  const std::vector<Panel> pan = send_panels(r, got);
  struct Task {  // 1 panel G(x, b) with all H(b, y)
    std::size_t g;  // slot of G
    Range h;        // slots of the H
    std::int64_t done = 0, skipped = 0;
    std::vector<std::array<int, 3>> log;
  };
  std::vector<Task> tasks;
  for (const Round::Box& box : r.boxes)
    for (std::size_t g = box.near[kCol].begin; g < box.near[kCol].end; g++)
      if (c_.owner.in_group(c_.rank, r.near[g].x)) tasks.push_back({g, box.near[kRow], 0, 0, {}});
  // Screen: a product with |G| |H| below tau / screen changes no digit that the tolerance keeps.  (eq:screen)
  const double cut = c_.opt.screen > 0 ? tau_ / c_.opt.screen : -1;
  pfor_each(tasks, [&](Task& t) {
    const Panel& g = pan[t.g];
    const int b = r.near[t.g].b, x = r.near[t.g].x;
    std::vector<std::function<void()>> todo;
    for (std::size_t j = t.h.begin; j < t.h.end; j++) {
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
    pdo(f_.n[b] > kSplit, todo);
  });
  for (const Task& t : tasks) {
    c_.st.updates += t.done, c_.st.skipped += t.skipped;
    f_.trace.insert(f_.trace.end(), t.log.begin(), t.log.end());
  }
}

// S x S content of a child pair: near remainder, or padded coupling plus fill; empty if it is 0.  (eq:pad)
// Each child block has 1 reader, thus it moves out.
Mat Elimination::child_block(int x, int y) {
  if (c_.lists.is_near(x, y)) return std::move(at(near_, key(Kind::Near, x, y)));
  Mat m;
  const auto f = fill_.find(key(Kind::Fill, x, y));
  if (f != fill_.end()) m = std::move(f->second);
  if (!c_.lists.is_far(x, y)) return m;  // the coupling is in the block of an ancestor pair
  Mat& s = at(h_.coup, key(Kind::Coup, x, y));
  if (s.empty()) return m;
  if (m.empty()) m = Mat(f_.k[x], f_.k[y]);
  m.add(0, 0, s);
  if (!c_.opt.keep_h2) s = Mat();
  return m;
}

// (eq:parentnear, eq:parentfill)
void Elimination::assemble_parent(int l) {
  const Timer timer{c_.st.t_level};
  const Owner& o = c_.owner;
  const Lists& ls = c_.lists;
  const int f = c_.tree.first(l);
  for (int x = f; x < 2 * f; x++) f_.n[x] = f_.k[2 * x] + f_.k[2 * x + 1];
  std::vector<BlockTask> jobs, send;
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
  pfor_each(send, [&](const BlockTask& j) { *j.out = child_block(j.x, j.y); });
  ex.run(part, got, c_.st.c_factor, &part);
  pfor_each(jobs, [&](const BlockTask& job) {
    const auto [x, y, out] = job;
    if (ls.is_near(x, y)) *out = Mat(f_.n[x], f_.n[y]);
    for (int a : {0, 1})
      for (int b : {0, 1}) {
        const int p = 2 * x + a, q = 2 * y + b;
        const Mat m = o.own(p, q) == c_.rank ? child_block(p, q) : std::move(at(got, key(Kind::Aux, p, q)));
        if (m.empty()) continue;
        if (out->empty()) *out = Mat(f_.n[x], f_.n[y]);
        out->set(a ? f_.k[2 * x] : 0, b ? f_.k[2 * y] : 0, m);
      }
  });
  near_ = std::move(near);
  fill_ = std::move(fill);
}

// (sec:root)
void Elimination::assemble_root(int l) {
  const Owner& o = c_.owner;
  const int f = c_.tree.first(l);
  f_.root_begin.assign(f + 1, 0);
  for (int i = 0; i < f; i++) f_.root_begin[i + 1] = f_.root_begin[i] + f_.k[f + i];
  f_.root = std::make_unique<RootLu>(c_.comm, f_.root_begin[f], c_.opt.root_tile);
  Exchange ex(c_.comm);
  BlockMap part;
  std::vector<std::uint64_t> own;
  std::vector<std::vector<std::uint64_t>> use(f);  // blocks per box column: columns are independent
  for (int x = f; x < 2 * f; x++)
    for (int y = f; y < 2 * f; y++) {
      const auto k = key(Kind::Aux, x, y);
      if (o.own(x, y) == c_.rank) own.push_back(k), part[k];
      if (f_.k[x] == 0 || f_.k[y] == 0) continue;
      bool here = false;
      for (int q = f_.root->tile_of(f_.root_begin[y - f]); q <= f_.root->tile_of(f_.root_begin[y - f + 1] - 1); q++) {
        ex.add(k, o.own(x, y), f_.root->home(q));
        here = here || f_.root->home(q) == c_.rank;
      }
      if (here) use[y - f].push_back(k);
    }
  pfor_each(own, [&](std::uint64_t k) { at(part, k) = child_block(x_of(k), y_of(k)); });
  ex.run(part, part, c_.st.c_factor);
  pfor(f, [&](std::int64_t j) {
    for (auto k : use[j]) {
      f_.root->add(f_.root_begin[x_of(k) - f], f_.root_begin[j], at(part, k));
      at(part, k) = Mat();
    }
  });
  near_.clear();
  fill_.clear();
}
}  // namespace

std::int64_t Factors::bytes() const {
  std::int64_t b = root->bytes() / std::int64_t(sizeof(cplx));
  for (const Pivot& p : pivot)
    for (const Mat* m : {&p.tr, &p.us, &p.gs, &p.tc, &p.vs, &p.hs}) b += m->size();
  for (const Level& lv : levels)
    for (const auto* m : {&lv.g, &lv.h})
      for (const auto& e : *m) b += e.second.size();
  return b * std::int64_t(sizeof(cplx));
}

Factors factorise(Context& c, H2& h) {
  Stats& st = c.st;
  const Timer timer{st.t_factor};
  Factors f = Elimination(c, h).run();
  st.b_factor = f.bytes();
  st.root_size = f.root->size();
  st.root_pivot = f.root->pivot_ratio();
  std::int64_t count[2] = {0, 0};  // guarded boxes, directions added
  double least = 1;
  for (const Pivot& p : f.pivot) {
    count[0] += p.guarded;
    count[1] += p.added;
    least = std::min(least, p.ratio);
  }
  MPI_Allreduce(MPI_IN_PLACE, count, 2, MPI_INT64_T, MPI_SUM, c.comm);
  MPI_Allreduce(&least, &st.min_pivot, 1, MPI_DOUBLE, MPI_MIN, c.comm);
  st.guarded = int(count[0]);
  st.fill_added = int(count[1]);
  return f;
}

}  // namespace ph2
