// Elimination phase of the RS-S LU: levels, colour rounds, level change, root.  (alg:rss)
#include <algorithm>
#include <cmath>

#include "rss.hpp"
#include "threads.hpp"

namespace ph2 {

namespace {
enum Side { kRow, kCol };  // of a pivot box b: its blocks (b, x), its blocks (x, b)

struct Slot {  // block (b, x) or (x, b) of the pivot box b
  int b, x;
  Side side;
  int own;  // owner of the block
  std::uint64_t key(Kind k) const { return side == kRow ? ph2::key(k, b, x) : ph2::key(k, x, b); }
  std::uint64_t gram_key() const { return key(side == kRow ? Kind::GramR : Kind::GramC); }
  std::uint64_t panel_key() const { return key(side == kRow ? Kind::H : Kind::G); }
};
struct Range {
  std::size_t begin, end;
};
struct Round {  // the blocks of 1 colour round
  struct Box {
    int b;
    std::array<Range, 2> ring, near;  // [side]: its slots
  };
  BlockMap &g, &h;               // panels of the level
  std::vector<Box> boxes;        // pivot boxes that touch this process
  std::vector<Slot> ring, near;  // partners x in D2(b); in N(b) without b
};
struct Panel {  // of a near slot; no matrix if this process does not need it
  const Mat* m = nullptr;
  double norm = 0;
};
struct UpdateRow {  // the targets (x, y) of 1 panel G(x, b) with all panels H(b, y)
  std::size_t g;    // slot of G(x, b)
  Range h;          // slots of H(b, y)
  std::int64_t done, skipped;
  std::vector<std::array<int, 3>> trace;
};

// Parts of a pivot record that a near block of each side needs; a fill block needs the basis.  (eq:records)
constexpr std::array<Kind, 3> kRecord[] = {{Kind::Tr, Kind::Us, Kind::Gs}, {Kind::Tc, Kind::Vs, Kind::Hs}};
constexpr Kind kBasis[] = {Kind::Us, Kind::Vs};
const Mat& part_of(const Pivot& p, Kind k) {
  switch (k) {
    case Kind::Tr: return p.tr;
    case Kind::Us: return p.us;
    case Kind::Gs: return p.gs;
    case Kind::Tc: return p.tc;
    case Kind::Vs: return p.vs;
    default: return p.hs;
  }
}

// Sum of the terms of some slots in ascending order, empty if all are empty.  Frees the terms.
Mat take_sum(int n, std::vector<Mat>& term, Range slots) {
  std::vector<const Mat*> part;
  for (std::size_t i = slots.begin; i < slots.end; i++)
    if (!term[i].empty()) part.push_back(&term[i]);
  Mat sum = part.empty() ? Mat() : sum_herm(n, part);
  for (std::size_t i = slots.begin; i < slots.end; i++) term[i] = Mat();
  return sum;
}

std::array<std::array<int, 2>, 4> child_pairs(int x, int y) {
  return {{{2 * x, 2 * y}, {2 * x, 2 * y + 1}, {2 * x + 1, 2 * y}, {2 * x + 1, 2 * y + 1}}};
}

// The working state of the LU.  It dies when the factors are complete.
class Elimination {
 public:
  Elimination(Context& c, H2& h);
  Factors run();

 private:
  // Start of a level, start of a colour round.
  void open_level(int level);
  void take_bases(int level);
  Round open_round(const std::vector<int>& colour);
  bool touches(int b) const;

  // 1 colour round: the compute steps K0 to K3 and the message waves W1 to W3.
  void eliminate(const Round& r);
  std::vector<Mat> form_grams(const Round& r);                         // K0
  std::vector<Mat> send_grams(const Round& r, std::vector<Mat> gram);  // W1
  void extend_and_pivot(const Round& r, std::vector<Mat> gram);        // K1
  BlockMap send_records(const Round& r);                               // W2
  void form_panels(const Round& r, const BlockMap& records);           // K2
  void project_near(const Round& r, const Slot& s, const BlockMap& records);
  void project_fill(const Slot& s, const BlockMap& records);
  const Mat& record(Kind k, int b, const BlockMap& records) const;
  BlockMap send_panels(const Round& r);                                // W3
  void schur_update(const Round& r, const BlockMap& panels);           // K3
  std::vector<Panel> find_panels(const Round& r, const BlockMap& panels) const;
  void update_row(const Round& r, const std::vector<Panel>& panel, UpdateRow& row);

  // Level change, root.
  void assemble_parents(int level);
  BlockMap send_child_blocks(int level);
  Mat parent_block(int x, int y, BlockMap& received);
  Mat child_block(int x, int y);
  void assemble_root();

  bool owns(int x, int y) const { return c_.owner.own(x, y) == c_.rank; }

  Context& c_;
  H2& h_;
  const double tau_;                       // absolute fill threshold eps * s
  const double cut_;                       // a product with |G| |H| <= cut_ is skipped  (eq:screen)
  std::array<std::vector<Mat>, 2> basis_;  // [side][box]: bases in active coordinates, at home
  BlockMap near_, fill_;                   // working blocks of the current level
  Factors f_;
};

Elimination::Elimination(Context& c, H2& h)
    : c_(c), h_(h), tau_(c.opt.eps * c.norm), cut_(c.opt.screen > 0 ? tau_ / c.opt.screen : -1) {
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
    open_level(l);
    take_bases(l);
    for (const auto& colour : colour_level(t, c_.lists, l)) eliminate(open_round(colour));
    share_max(c_.comm, f_.k);
    if (l > top) assemble_parents(l - 1);
  }
  f_.root_level = std::min(top, t.depth);
  if (top > t.depth)  // no far block: the root is the whole matrix
    for (int x = t.first(t.depth); x < t.nodes(); x++) f_.k[x] = f_.n[x];
  const Timer timer{c_.st.t_root};
  assemble_root();
  f_.root->factor(c_.st.c_factor);
  return std::move(f_);
}

// Map entries of a level: later loops only look them up, so that threads can do it.
void Elimination::open_level(int l) {
  f_.levels.push_back({l, {}, {}, {}});
  Factors::Level& lv = f_.levels.back();
  for (int x : c_.groups(l)) {
    for (int y : c_.lists.near[x]) {
      if (y == x || !owns(x, y)) continue;
      lv.g[key(Kind::G, x, y)];
      lv.h[key(Kind::H, x, y)];
    }
    for (int y : c_.lists.ring[x])
      if (owns(x, y)) fill_[key(Kind::Fill, x, y)];
  }
}

// Bases of a level in active coordinates.  Above the leaves: the transfers of the 2 children, with zero rows for
// the extension and pad coordinates of the children.  (eq:parentbasis)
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
    const int rows = (side == kRow ? h_.ru : h_.rv)[2 * x];
    to = Mat(f_.n[x], from.cols());
    to.set(0, 0, from.block(0, 0, rows, from.cols()));
    to.set(f_.k[2 * x], 0, from.block(rows, 0, from.rows() - rows, from.cols()));
    if (!keep) from = Mat();
  });
}

// True if a block of the round of b can be here: a near or ring partner has this process in its group.
bool Elimination::touches(int b) const {
  const auto here = [&](int x) { return c_.owner.in_group(c_.rank, x); };
  const auto &near = c_.lists.near[b], &ring = c_.lists.ring[b];
  return std::any_of(near.begin(), near.end(), here) || std::any_of(ring.begin(), ring.end(), here);
}

// The boxes of the colour that touch this process, and the slots of their blocks.
Round Elimination::open_round(const std::vector<int>& colour) {
  Factors::Level& lv = f_.levels.back();
  Round r{lv.g, lv.h, {}, {}, {}};
  const auto append = [&](std::vector<Slot>& slots, const std::vector<int>& partners, int b, Side side) {
    const std::size_t begin = slots.size();
    for (int x : partners)
      if (x != b) slots.push_back({b, x, side, side == kRow ? c_.owner.own(b, x) : c_.owner.own(x, b)});
    return Range{begin, slots.size()};
  };
  std::vector<int>& boxes = lv.colours.emplace_back();
  for (int b : colour) {
    if (!touches(b)) continue;
    boxes.push_back(b);
    const auto &ring = c_.lists.ring[b], &near = c_.lists.near[b];
    r.boxes.push_back({b,
                       {append(r.ring, ring, b, kRow), append(r.ring, ring, b, kCol)},
                       {append(r.near, near, b, kRow), append(r.near, near, b, kCol)}});
  }
  return r;
}

// Eliminates the redundant unknowns of all boxes of 1 colour.  The blocks that a wave receives are free after the
// step that follows it.  (fig:round, tab:messages)
void Elimination::eliminate(const Round& r) {
  extend_and_pivot(r, send_grams(r, form_grams(r)));
  form_panels(r, send_records(r));
  schur_update(r, send_panels(r));
}

// K0 at the owners of the fill blocks: 1 term of a fill Gram for each own ring slot (eq:fillgram), packed if it goes
// to another process, empty if the block is below tau / 20.
std::vector<Mat> Elimination::form_grams(const Round& r) {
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
  return gram;
}

// W1: the terms go to home(b).  Result: 1 term for each ring slot of a box with home here.
std::vector<Mat> Elimination::send_grams(const Round& r, std::vector<Mat> gram) {
  if (c_.procs == 1) return gram;
  const Timer timer{c_.st.t_gram};
  Exchange ex(c_.comm);
  BlockMap sent, received;
  for (std::size_t i = 0; i < gram.size(); i++) {
    const Slot& s = r.ring[i];
    ex.add(s.gram_key(), s.own, c_.owner.home(s.b));
    if (s.own == c_.rank && !c_.mine(s.b)) sent[s.gram_key()] = std::move(gram[i]);
  }
  ex.run(sent, received, c_.st.c_factor, &sent);
  for (std::size_t i = 0; i < gram.size(); i++) {
    const Slot& s = r.ring[i];
    if (s.own != c_.rank && c_.mine(s.b)) gram[i] = std::move(at(received, s.gram_key()));
  }
  return gram;
}

// K1 at home(b): the fill extends both bases, then the LU of the redundant part.  (sec:extension, alg:pivot)
void Elimination::extend_and_pivot(const Round& r, std::vector<Mat> gram) {
  const Timer timer{c_.st.t_pivot};
  std::vector<const Round::Box*> boxes;  // with home here
  for (const Round::Box& box : r.boxes)
    if (c_.mine(box.b)) boxes.push_back(&box);
  std::vector<std::array<Split, 2>> split(boxes.size());  // [box][side]
  pfor(2 * std::int64_t(boxes.size()), [&](std::int64_t i) {
    const Round::Box& box = *boxes[i / 2];
    const Side side = Side(i % 2);
    const Mat g = take_sum(f_.n[box.b], gram, box.ring[side]);
    split[i / 2][side] = extend(std::move(basis_[side][box.b]), g, tau_);
  });
  pfor(std::int64_t(boxes.size()), [&](std::int64_t i) {
    const int b = boxes[i]->b;
    Mat& a = at(near_, key(Kind::Near, b, b));
    if (!std::isfinite(a.norm()))
      throw std::runtime_error("RS-S: entries of box " + std::to_string(b) + " are not finite");
    f_.pivot[b] = eliminate_box(a, std::move(split[i][kRow]), std::move(split[i][kCol]), c_.norm, c_.opt.guard);
    f_.k[b] = f_.pivot[b].us.cols();
  });
}

// W2: the pivot records go from home(b) to the owners of the blocks in row b and column b.
BlockMap Elimination::send_records(const Round& r) {
  BlockMap received;
  if (c_.procs == 1) return received;
  const Timer timer{c_.st.t_panel};
  Exchange ex(c_.comm);
  for (const Slot& s : r.near)
    for (Kind k : kRecord[s.side]) ex.add(key(k, s.b), c_.owner.home(s.b), s.own);
  for (const Slot& s : r.ring) ex.add(key(kBasis[s.side], s.b), c_.owner.home(s.b), s.own);
  const auto get = [&](std::uint64_t k) -> const Mat& { return part_of(f_.pivot[x_of(k)], kind_of(k)); };
  ex.run(get, received, c_.st.c_factor);
  return received;
}

const Mat& Elimination::record(Kind k, int b, const BlockMap& records) const {
  return c_.mine(b) ? part_of(f_.pivot[b], k) : at(records, key(k, b));
}

// K2 at the owners of the blocks in row b and column b: the panels, and all blocks in skeleton coordinates of b.
void Elimination::form_panels(const Round& r, const BlockMap& records) {
  const Timer timer{c_.st.t_panel};
  const std::int64_t near = std::int64_t(r.near.size());
  pfor(near + std::int64_t(r.ring.size()), [&](std::int64_t i) {
    const Slot& s = i < near ? r.near[i] : r.ring[i - near];
    if (s.own != c_.rank) return;
    if (i < near) project_near(r, s, records);
    else project_fill(s, records);
  });
}

// (eq:panels, eq:schur-skeleton)
void Elimination::project_near(const Round& r, const Slot& s, const BlockMap& records) {
  const auto rec = [&](Kind k) -> const Mat& { return record(k, s.b, records); };
  Mat& a = at(near_, s.key(Kind::Near));
  Mat p;
  if (s.side == kRow) {  // H = T^r A,  A <- U^* A - G_S H
    Mat& h = at(r.h, s.panel_key());
    h = mul(rec(Kind::Tr), a);
    p = mul(rec(Kind::Us), a, 'C');
    gemm('N', 'N', -1.0, rec(Kind::Gs), h, 1.0, p);
  } else {  // G = A T^c,  A <- A V - G H_S
    Mat& g = at(r.g, s.panel_key());
    g = mul(a, rec(Kind::Tc));
    p = mul(a, rec(Kind::Vs));
    gemm('N', 'N', -1.0, g, rec(Kind::Hs), 1.0, p);
  }
  a = std::move(p);
}

// F <- U^* F  or  F V.  This drops the redundant part of the fill; the extension bounds its norm.  (eq:dropped)
void Elimination::project_fill(const Slot& s, const BlockMap& records) {
  Mat& f = at(fill_, s.key(Kind::Fill));
  if (f.empty()) return;
  const Mat& basis = record(kBasis[s.side], s.b, records);
  f = s.side == kRow ? mul(basis, f, 'C') : mul(f, basis);
}

// W3: the panels H(b, x) and G(x, b) go to the owners of all targets in column x and row x.  Only panels travel, no
// products.
BlockMap Elimination::send_panels(const Round& r) {
  BlockMap received;
  if (c_.procs == 1) return received;
  const Timer timer{c_.st.t_update};
  Exchange ex(c_.comm);
  for (const Slot& s : r.near)
    for (int z : c_.lists.near[s.b])
      if (z != s.b) ex.add(s.panel_key(), s.own, s.side == kRow ? c_.owner.own(z, s.x) : c_.owner.own(s.x, z));
  const auto get = [&](std::uint64_t k) -> const Mat& { return at(kind_of(k) == Kind::H ? r.h : r.g, k); };
  ex.run(get, received, c_.st.c_factor);
  return received;
}

// K3 at the owners of the targets: A(x, y) -= G(x, b) H(b, y) for near and fill blocks.  (eq:schur)
void Elimination::schur_update(const Round& r, const BlockMap& panels) {
  const Timer timer{c_.st.t_update};
  const std::vector<Panel> panel = find_panels(r, panels);
  std::vector<UpdateRow> rows;
  for (const Round::Box& box : r.boxes)
    for (std::size_t g = box.near[kCol].begin; g < box.near[kCol].end; g++)
      if (c_.owner.in_group(c_.rank, r.near[g].x)) rows.push_back({g, box.near[kRow], 0, 0, {}});
  pfor_each(rows, [&](UpdateRow& row) { update_row(r, panel, row); });
  for (const UpdateRow& row : rows) {
    c_.st.updates += row.done;
    c_.st.skipped += row.skipped;
    f_.trace.insert(f_.trace.end(), row.trace.begin(), row.trace.end());
  }
}

// The own or received panel of each near slot, with its norm for the screen.
std::vector<Panel> Elimination::find_panels(const Round& r, const BlockMap& panels) const {
  std::vector<Panel> panel(r.near.size());
  pfor(std::int64_t(panel.size()), [&](std::int64_t i) {
    const Slot& s = r.near[i];
    const BlockMap& from = s.own != c_.rank ? panels : s.side == kRow ? r.h : r.g;
    const auto it = from.find(s.panel_key());
    if (it != from.end()) panel[i] = {&it->second, it->second.norm()};
  });
  return panel;
}

// A target gets at most 1 product in a round, so it has 1 writer.  (prop:writer)
void Elimination::update_row(const Round& r, const std::vector<Panel>& panel, UpdateRow& row) {
  const Panel& g = panel[row.g];
  const int b = r.near[row.g].b, x = r.near[row.g].x;
  std::vector<std::function<void()>> products;
  for (std::size_t i = row.h.begin; i < row.h.end; i++) {
    const Panel& h = panel[i];
    const int y = r.near[i].x;
    if (!owns(x, y)) continue;
    if (g.norm * h.norm <= cut_) {
      row.skipped++;
      continue;
    }
    row.done++;
    if (c_.opt.trace) row.trace.push_back({b, x, y});
    products.push_back([&, x, y] {
      Mat& a = c_.lists.is_near(x, y) ? at(near_, key(Kind::Near, x, y)) : at(fill_, key(Kind::Fill, x, y));
      if (a.empty()) a = Mat(g.m->rows(), h.m->cols());
      gemm('N', 'N', -1.0, *g.m, *h.m, 1.0, a);
    });
  }
  pdo(f_.n[b] > kSplit, products);
}

// Level change: the near and fill blocks of a level replace those of the child level.  (sec:level)
void Elimination::assemble_parents(int l) {
  const Timer timer{c_.st.t_level};
  for (int x = c_.tree.first(l); x < 2 * c_.tree.first(l); x++) f_.n[x] = f_.k[2 * x] + f_.k[2 * x + 1];
  BlockMap received = send_child_blocks(l), near, fill;
  std::vector<BlockTask> tasks;
  for (int x : c_.groups(l)) {
    for (int y : c_.lists.near[x])
      if (owns(x, y)) tasks.push_back({x, y, &near[key(Kind::Near, x, y)]});
    for (int y : c_.lists.ring[x])
      if (owns(x, y)) tasks.push_back({x, y, &fill[key(Kind::Fill, x, y)]});
  }
  pfor_each(tasks, [&](const BlockTask& t) { *t.out = parent_block(t.x, t.y, received); });
  near_ = std::move(near);
  fill_ = std::move(fill);
}

// Message: child blocks go to the owners of the parent blocks of a level.  Key (Aux, x, y).
BlockMap Elimination::send_child_blocks(int l) {
  BlockMap sent, received;
  if (c_.procs == 1) return received;
  Exchange ex(c_.comm);
  std::vector<BlockTask> tasks;
  const auto add = [&](int x, int y) {
    for (const auto [a, b] : child_pairs(x, y)) {
      const auto k = key(Kind::Aux, a, b);
      ex.add(k, c_.owner.own(a, b), c_.owner.own(x, y));
      if (owns(a, b) && !owns(x, y)) tasks.push_back({a, b, &sent[k]});
    }
  };
  for (int x : c_.groups(l)) {
    for (int y : c_.lists.near[x]) add(x, y);
    for (int y : c_.lists.ring[x]) add(x, y);
  }
  pfor_each(tasks, [&](const BlockTask& t) { *t.out = child_block(t.x, t.y); });
  ex.run(sent, received, c_.st.c_factor, &sent);
  return received;
}

// Block (x, y) from its 4 child blocks.  A fill block is empty if they are.  (eq:parentnear, eq:parentfill)
Mat Elimination::parent_block(int x, int y, BlockMap& received) {
  const std::vector<int>&n = f_.n, &k = f_.k;
  Mat m;
  if (c_.lists.is_near(x, y)) m = Mat(n[x], n[y]);
  for (const auto [a, b] : child_pairs(x, y)) {
    const Mat part = owns(a, b) ? child_block(a, b) : std::move(at(received, key(Kind::Aux, a, b)));
    if (part.empty()) continue;
    if (m.empty()) m = Mat(n[x], n[y]);
    m.set(a == 2 * x ? 0 : k[2 * x], b == 2 * y ? 0 : k[2 * y], part);
  }
  return m;
}

// Block (x, y) in skeleton coordinates: the near block, or fill plus padded coupling, empty if both are 0.  It moves
// out, because each child block has 1 reader.  (eq:pad)
Mat Elimination::child_block(int x, int y) {
  if (c_.lists.is_near(x, y)) return std::move(at(near_, key(Kind::Near, x, y)));
  Mat m;
  const auto f = fill_.find(key(Kind::Fill, x, y));
  if (f != fill_.end()) m = std::move(f->second);
  if (!c_.lists.is_far(x, y)) return m;  // the coupling is in the block of an ancestor pair
  Mat& coupling = at(h_.coup, key(Kind::Coup, x, y));
  if (coupling.empty()) return m;
  if (m.empty()) m = Mat(f_.k[x], f_.k[y]);
  m.add(0, 0, coupling);
  if (!c_.opt.keep_h2) coupling = Mat();
  return m;
}

// Dense matrix of all blocks of the root level, at the owners of its column tiles.  (sec:root)
void Elimination::assemble_root() {
  const int f = c_.tree.first(f_.root_level);
  std::vector<int>& begin = f_.root_begin;
  begin.assign(f + 1, 0);
  for (int i = 0; i < f; i++) begin[i + 1] = begin[i] + f_.k[f + i];
  f_.root = std::make_unique<RootLu>(c_.comm, begin[f], c_.opt.root_tile);
  RootLu& root = *f_.root;
  const auto tile_owners = [&](int y) {  // of all tiles with a column of box y
    std::vector<int> v;
    if (f_.k[y] == 0) return v;
    for (int q = root.tile_of(begin[y - f]); q <= root.tile_of(begin[y - f + 1] - 1); q++) v.push_back(root.home(q));
    return v;
  };
  Exchange ex(c_.comm);
  BlockMap block;
  std::vector<BlockTask> tasks;
  std::vector<std::vector<int>> use(f);  // [column box]: row boxes of the blocks for the tiles of this process
  for (int y = f; y < 2 * f; y++) {
    const std::vector<int> to = tile_owners(y);
    const bool here = std::count(to.begin(), to.end(), c_.rank) > 0;
    for (int x = f; x < 2 * f; x++) {
      const auto k = key(Kind::Aux, x, y);
      if (owns(x, y)) tasks.push_back({x, y, &block[k]});
      if (f_.k[x] == 0) continue;
      for (int p : to) ex.add(k, c_.owner.own(x, y), p);
      if (here) use[y - f].push_back(x);
    }
  }
  pfor_each(tasks, [&](const BlockTask& t) { *t.out = child_block(t.x, t.y); });
  ex.run(block, block, c_.st.c_factor);
  pfor(f, [&](std::int64_t j) {
    for (int x : use[j]) {
      Mat& b = at(block, key(Kind::Aux, x, f + int(j)));
      root.add(begin[x - f], begin[j], b);
      b = Mat();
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
