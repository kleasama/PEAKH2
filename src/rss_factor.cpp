// Elimination phase of the RS-S LU: levels, colour rounds, level change, root.  (alg:rss)
#include <algorithm>
#include <cmath>
#include <iterator>
#include <unordered_map>

#include "rss.hpp"
#include "threads.hpp"

namespace ph2 {

namespace {
struct Slot {  // block (b, x), side kRow, or (x, b), side kCol, of the pivot box b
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
struct Round {  // the blocks of some boxes of 1 colour
  struct Box {
    int b;
    std::array<Range, 2> ring, near;  // [side]: its slots
  };
  BlockMap<double> &g, &h;               // panels of the level
  std::vector<Box> boxes;        // pivot boxes that touch this process
  std::vector<Slot> ring, near;  // partners x in D2(b); in N(b) without b
};
struct Panel {  // of a near slot; no matrix if this process does not have the panel
  const Mat* m = nullptr;
  double norm = 0;
};
struct UpdateRow {     // the targets (x, y) of 1 panel G(x, b) with all panels H(b, y)
  std::size_t g_slot;  // of G(x, b)
  Range h_slots;       // of H(b, y)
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

// The pairs of the children of x with the children of y.
std::array<std::array<int, 2>, 4> child_pairs(int x, int y) {
  return {{{2 * x, 2 * y}, {2 * x, 2 * y + 1}, {2 * x + 1, 2 * y}, {2 * x + 1, 2 * y + 1}}};
}

// The working state of the LU.  It dies when the factors are complete.
class Elimination {
 public:
  Elimination(Context& c, H2<double>& h);
  Factors run();

 private:
  void open_level(int level);
  void take_bases(int level);
  void eliminate_level(const std::vector<std::vector<int>>& colours);
  bool has_late_panels(int x, int y) const;
  Round open_round(const std::vector<int>& boxes);

  // 1 colour round: the compute steps K0 to K3 and the message waves W1 to W3.
  void eliminate(const Round& r);
  void form_fill(const Round& r);                                      // the late products
  std::vector<Mat> form_grams(const Round& r);                         // K0
  std::vector<Mat> send_grams(const Round& r, std::vector<Mat> gram);  // W1
  void extend_and_pivot(const Round& r, std::vector<Mat> gram);        // K1
  BlockMap<double> send_records(const Round& r);                               // W2
  void form_panels(const Round& r, const BlockMap<double>& received);          // K2
  void project_near(const Round& r, const Slot& s, const BlockMap<double>& received);
  void project_fill(const Slot& s, const BlockMap<double>& received);
  const Mat& record(Kind k, int b, const BlockMap<double>& received) const;
  BlockMap<double> send_panels(const Round& r);                                // W3
  void schur_update(const Round& r, const BlockMap<double>& received);         // K3
  std::vector<Panel> find_panels(const Round& r, const BlockMap<double>& received) const;
  void subtract(int x, int b, int y, const Mat& g, const Mat& h);  // A(x, y) -= G(x, b) H(b, y)

  // Level change, root.
  void assemble_parents(int level);
  BlockMap<double> send_child_blocks(int level);
  Mat assemble_block(int x, int y, BlockMap<double>& received);
  Mat take_block(int x, int y);
  void assemble_root();

  bool owns(int x, int y) const { return c_.owner.own(x, y) == c_.rank; }

  Context& c_;
  H2<double>& h_;
  const double tau_;                       // absolute fill threshold: LU tolerance * s  (eq:lutol)
  const double screen_;                    // a product with |G| |H| <= screen_ is skipped  (eq:screen)
  std::array<std::vector<Mat>, 2> basis_;  // [side][box]: bases in active coordinates, at home
  BlockMap<double> near_, fill_;                   // working blocks of the current level
  // [box]: 1 if a block of its round can be here, because this process is in the group of a near or ring partner.
  std::vector<char> touches_;
  std::vector<int> colour_;                                   // [box]
  struct Late { bool possible; std::vector<int> boxes; };     // boxes whose products wait, in their order
  std::unordered_map<std::uint64_t, Late> late_;              // [own fill block]
  Factors f_;
};

Elimination::Elimination(Context& c, H2<double>& h)
    : c_(c),
      h_(h),
      tau_(c.opt.eps / c.opt.lu_factor * c.scale),
      screen_(c.opt.screen > 0 ? tau_ / c.opt.screen : -1) {
  const Tree& t = c.tree;
  f_.active.assign(t.nodes(), 0);
  f_.kept.assign(t.nodes(), 0);
  f_.pivot.resize(t.nodes());
  for (auto& v : basis_) v.resize(t.nodes());
  for (int x = t.first(t.depth); x < t.nodes(); x++) f_.active[x] = t.size(x);
  near_ = c.opt.keep_h2 ? BlockMap<double>(h.near) : std::move(h.near);
}

Factors Elimination::run() {
  const Tree& t = c_.tree;
  const int top = c_.lists.top;
  for (int l = t.depth; l >= top; l--) {
    open_level(l);
    take_bases(l);
    eliminate_level(colour_level(t, c_.lists, l));
    share_max(c_.comm, f_.kept);
    if (l > top) assemble_parents(l - 1);
  }
  f_.root_level = std::min(top, t.depth);
  if (top > t.depth)  // no far block: the root is the whole matrix
    for (int x = t.first(t.depth); x < t.nodes(); x++) f_.kept[x] = f_.active[x];
  const Timer timer{c_.st.t_root};
  assemble_root();
  f_.root->factor(c_.st.c_factor);
  return std::move(f_);
}

// Map entries of a level: later loops only look them up, so that threads can do it.
void Elimination::open_level(int l) {
  f_.levels.push_back({l, {}, {}, {}});
  Factors::Level& lv = f_.levels.back();
  touches_.assign(c_.tree.nodes(), 0);
  late_.clear();
  for (int x : c_.groups(l)) {
    for (const auto* partners : {&c_.lists.near[x], &c_.lists.ring[x]})
      for (int b : *partners) touches_[b] = 1;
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
  const bool keep = c_.opt.keep_h2;
  for_sides(c_, l, [&](int x, Side side) {
    Mat &from = h_.basis[side][x], &to = basis_[side][x];
    if (l == c_.tree.depth) {
      to = keep ? Mat(from) : std::move(from);
      return;
    }
    const int rows = h_.rank[side][2 * x];
    to = Mat(f_.active[x], from.cols());
    to.set(0, 0, from.block(0, 0, rows, from.cols()));
    to.set(f_.kept[2 * x], 0, from.block(rows, 0, from.rows() - rows, from.cols()));
    if (!keep) from = Mat();
  });
}

// Several processes: colour by colour, because the blocks of a colour travel together.  1 process: a box waits only for
// its near and ring partners of a lower colour.  Other boxes have no common block with it: equal bits.  (sec:boxgraph)
void Elimination::eliminate_level(const std::vector<std::vector<int>>& colours) {
  colour_.assign(c_.tree.nodes(), 0);
  for (std::size_t i = 0; i < colours.size(); i++)
    for (int b : colours[i]) colour_[b] = int(i);
  for (const auto& [k, m] : fill_) late_[k].possible = has_late_panels(x_of(k), y_of(k));
  const std::ptrdiff_t old = std::ssize(f_.trace);
  std::vector<int> order, place(c_.tree.nodes());  // 1 process: the boxes of the level; [box]: its index in order
  for (const auto& colour : colours) {
    std::vector<int>& boxes = f_.levels.back().colours.emplace_back();
    std::copy_if(colour.begin(), colour.end(), std::back_inserter(boxes), [&](int b) { return touches_[b]; });
    if (c_.procs > 1) eliminate(open_round(boxes));
    else for (int b : boxes) place[b] = int(order.size()), order.push_back(b);
  }
  std::vector<std::vector<int>> before(order.size());
  for (int i = 0; i < int(order.size()); i++)
    for (const auto* partners : {&c_.lists.near[order[i]], &c_.lists.ring[order[i]]})
      for (int x : *partners)
        if (place[x] < i) before[i].push_back(place[x]);
  pgraph(before, [&](int i) { eliminate(open_round({order[i]})); });
  // The trace has 1 order for all P and t: late products go back to the colour of their box.
  std::sort(f_.trace.begin() + old, f_.trace.end(), [&](const auto& u, const auto& v) {
    return std::tuple(colour_[u[0]], u) < std::tuple(colour_[v[0]], v);
  });
}

// True if this process has all panels of the products G(x, b) H(b, y) for the fill block (x, y) with b before x and y.
bool Elimination::has_late_panels(int x, int y) const {
  if (c_.procs == 1) return true;
  for (int b : c_.lists.near[x])
    if (colour_[b] < std::min(colour_[x], colour_[y]) && c_.lists.is_near(b, y) && !(owns(x, b) && owns(b, y)))
      return false;
  return true;
}

// The slots of the blocks of some boxes of 1 colour.
Round Elimination::open_round(const std::vector<int>& boxes) {
  Factors::Level& lv = f_.levels.back();
  Round r{lv.g, lv.h, {}, {}, {}};
  const auto append = [&](std::vector<Slot>& slots, const std::vector<int>& partners, int b, Side side) {
    const std::size_t begin = slots.size();
    for (int x : partners)
      if (x != b) slots.push_back({b, x, side, side == kRow ? c_.owner.own(b, x) : c_.owner.own(x, b)});
    return Range{begin, slots.size()};
  };
  for (int b : boxes) {
    const auto &ring = c_.lists.ring[b], &near = c_.lists.near[b];
    r.boxes.push_back({b,
                       {append(r.ring, ring, b, kRow), append(r.ring, ring, b, kCol)},
                       {append(r.near, near, b, kRow), append(r.near, near, b, kCol)}});
  }
  return r;
}

// Eliminates the redundant unknowns of some boxes of 1 colour.  The blocks that a wave receives are free after the
// step that follows it.  (fig:round, tab:messages)
void Elimination::eliminate(const Round& r) {
  form_fill(r);
  extend_and_pivot(r, send_grams(r, form_grams(r)));  // K0, W1, K1
  form_panels(r, send_records(r));                    // W2, K2
  schur_update(r, send_panels(r));                    // W3, K3
}

// A fill block (x, y) has its full size until x or y is eliminated.  Its products need only the factors, so they wait
// until the first of the 2 boxes is the pivot box: few fill blocks have the full size at the same time.  (sec:cost)
void Elimination::form_fill(const Round& r) {
  const Timer timer{c_.st.t_update};
  const Factors::Level& lv = f_.levels.back();
  pfor(std::int64_t(r.ring.size()), [&](std::int64_t i) {
    const Slot& s = r.ring[i];
    if (s.own != c_.rank || colour_[s.x] < colour_[s.b]) return;
    const auto [x, y] = s.side == kRow ? std::pair(s.b, s.x) : std::pair(s.x, s.b);
    for (int b : late_.at(s.key(Kind::Fill)).boxes)
      subtract(x, b, y, at(lv.g, key(Kind::G, x, b)), at(lv.h, key(Kind::H, b, y)));
  });
}

// K0 at the owners of the fill blocks: 1 packed term of a fill Gram for each own ring slot (eq:fillgram), empty if the
// block is below tau / 20.
std::vector<Mat> Elimination::form_grams(const Round& r) {
  const Timer timer{c_.st.t_gram};
  std::vector<Mat> gram(r.ring.size());
  pfor(std::int64_t(gram.size()), [&](std::int64_t i) {
    const Slot& s = r.ring[i];
    if (s.own != c_.rank) return;
    const Mat& f = at(fill_, s.key(Kind::Fill));
    if (f.empty() || f.norm() <= tau_ / 20) return;
    gram[i] = pack_herm(s.side == kRow ? mul(f, f, 'N', 'C') : mul(f, f, 'C', 'N'));
  });
  return gram;
}

// W1: the terms go to home(b).  Result: 1 term for each ring slot of a box with home here.
std::vector<Mat> Elimination::send_grams(const Round& r, std::vector<Mat> gram) {
  if (c_.procs == 1) return gram;
  const Timer timer{c_.st.t_gram};
  Exchange ex(c_.comm);
  BlockMap<double> sent, received;
  for (std::size_t i = 0; i < gram.size(); i++) {
    const Slot& s = r.ring[i];
    ex.add(s.gram_key(), s.own, c_.owner.home(s.b));
    if (s.own == c_.rank && !c_.mine(s.b)) sent[s.gram_key()] = std::move(gram[i]);
  }
  ex.run(std::move(sent), received, c_.st.c_factor);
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
    const Mat g = take_sum(f_.active[box.b], gram, box.ring[side]);
    split[i / 2][side] = extend(std::move(basis_[side][box.b]), g, tau_);
  });
  pfor(std::int64_t(boxes.size()), [&](std::int64_t i) {
    const int b = boxes[i]->b;
    Mat& a = at(near_, key(Kind::Near, b, b));
    if (!std::isfinite(a.norm()))
      throw std::runtime_error("RS-S: entries of box " + std::to_string(b) + " are not finite");
    f_.pivot[b] = eliminate_box(a, std::move(split[i][kRow]), std::move(split[i][kCol]), c_.scale, c_.opt.guard);
    f_.kept[b] = f_.pivot[b].us.cols();
  });
}

// W2: the pivot records go from home(b) to the owners of the blocks in row b and column b.
BlockMap<double> Elimination::send_records(const Round& r) {
  BlockMap<double> received;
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

// Part k of the record of box b, own or received.
const Mat& Elimination::record(Kind k, int b, const BlockMap<double>& received) const {
  return c_.mine(b) ? part_of(f_.pivot[b], k) : at(received, key(k, b));
}

// K2 at the owners of the blocks in row b and column b: the panels, and all blocks in skeleton coordinates of b.
void Elimination::form_panels(const Round& r, const BlockMap<double>& received) {
  const Timer timer{c_.st.t_panel};
  const std::int64_t near = std::int64_t(r.near.size());
  pfor(near + std::int64_t(r.ring.size()), [&](std::int64_t i) {
    const Slot& s = i < near ? r.near[i] : r.ring[i - near];
    if (s.own != c_.rank) return;
    if (i < near) project_near(r, s, received);
    else project_fill(s, received);
  });
}

// (eq:panels, eq:schur-skeleton)
void Elimination::project_near(const Round& r, const Slot& s, const BlockMap<double>& received) {
  const auto rec = [&](Kind k) -> const Mat& { return record(k, s.b, received); };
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
void Elimination::project_fill(const Slot& s, const BlockMap<double>& received) {
  Mat& f = at(fill_, s.key(Kind::Fill));
  if (f.empty()) return;
  const Mat& basis = record(kBasis[s.side], s.b, received);
  f = s.side == kRow ? mul(basis, f, 'C') : mul(f, basis);
}

// W3: the panels H(b, x) and G(x, b) go to the owners of all targets in column x and row x, never a product.
BlockMap<double> Elimination::send_panels(const Round& r) {
  BlockMap<double> received;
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

// K3 at the owners of the targets: A(x, y) -= G(x, b) H(b, y) for near and fill blocks, but not the late products.  A
// target gets at most 1 product in a round, so it has 1 writer.  (eq:schur, prop:writer)
void Elimination::schur_update(const Round& r, const BlockMap<double>& received) {
  const Timer timer{c_.st.t_update};
  const std::vector<Panel> panel = find_panels(r, received);
  std::vector<UpdateRow> rows;
  for (const Round::Box& box : r.boxes)
    for (std::size_t g = box.near[kCol].begin; g < box.near[kCol].end; g++)
      if (c_.owner.in_group(c_.rank, r.near[g].x)) rows.push_back({g, box.near[kRow]});
  pfor_each(rows, [&](const UpdateRow& row) {
    const int b = r.near[row.g_slot].b, x = r.near[row.g_slot].x;
    std::int64_t done = 0, skipped = 0;
    std::vector<std::function<void()>> products;
    for (std::size_t i = row.h_slots.begin; i < row.h_slots.end; i++) {
      const int y = r.near[i].x;
      if (!owns(x, y)) continue;
      if (panel[row.g_slot].norm * panel[i].norm <= screen_) {
        skipped++;
        continue;
      }
      done++;
      if (colour_[b] < std::min(colour_[x], colour_[y]))
        if (const auto late = late_.find(key(Kind::Fill, x, y)); late != late_.end() && late->second.possible) {
          late->second.boxes.push_back(b);
          continue;
        }
      products.push_back([&, x, y, b, i] { subtract(x, b, y, *panel[row.g_slot].m, *panel[i].m); });
    }
#pragma omp atomic
    c_.st.updates += done;
#pragma omp atomic
    c_.st.skipped += skipped;
    pdo(f_.active[b], products);
  });
}

// The own or received panel of each near slot, with its norm for the screen.
std::vector<Panel> Elimination::find_panels(const Round& r, const BlockMap<double>& received) const {
  std::vector<Panel> panel(r.near.size());
  pfor(std::int64_t(panel.size()), [&](std::int64_t i) {
    const Slot& s = r.near[i];
    const BlockMap<double>& from = s.own != c_.rank ? received : s.side == kRow ? r.h : r.g;
    const auto it = from.find(s.panel_key());
    if (it != from.end()) panel[i] = {&it->second, it->second.norm()};
  });
  return panel;
}

void Elimination::subtract(int x, int b, int y, const Mat& g, const Mat& h) {
  if (c_.opt.trace) {
#pragma omp critical(ph2_trace)
    f_.trace.push_back({b, x, y});
  }
  Mat& a = c_.lists.is_near(x, y) ? at(near_, key(Kind::Near, x, y)) : at(fill_, key(Kind::Fill, x, y));
  if (a.empty()) a = Mat(g.rows(), h.cols());
  gemm('N', 'N', -1.0, g, h, 1.0, a);
}

// Level change: the near and fill blocks of a level replace those of the child level.  (sec:level)
void Elimination::assemble_parents(int l) {
  const Timer timer{c_.st.t_level};
  for (int x = c_.tree.first(l); x < 2 * c_.tree.first(l); x++) f_.active[x] = f_.kept[2 * x] + f_.kept[2 * x + 1];
  BlockMap<double> received = send_child_blocks(l), near, fill;
  std::vector<BlockTask<double>> tasks;
  for (int x : c_.groups(l)) {
    for (int y : c_.lists.near[x])
      if (owns(x, y)) tasks.push_back({x, y, &near[key(Kind::Near, x, y)]});
    for (int y : c_.lists.ring[x])
      if (owns(x, y)) tasks.push_back({x, y, &fill[key(Kind::Fill, x, y)]});
  }
  // The factors stay between the child blocks: the parent blocks do not fit into the holes of these.  (sec:cost)
  std::int64_t bytes = 0;
  for (const BlockTask<double>& t : tasks) bytes += std::int64_t(sizeof(cplx)) * f_.active[t.x] * f_.active[t.y];
  mem::make_room(bytes);
  pfor_each(tasks, [&](const BlockTask<double>& t) { *t.out = assemble_block(t.x, t.y, received); });
  near_ = std::move(near);
  fill_ = std::move(fill);
}

// Message: child blocks go to the owners of the parent blocks of a level.  Key (Aux, x, y).
BlockMap<double> Elimination::send_child_blocks(int l) {
  BlockMap<double> sent, received;
  if (c_.procs == 1) return received;
  Exchange ex(c_.comm);
  std::vector<BlockTask<double>> tasks;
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
  pfor_each(tasks, [&](const BlockTask<double>& t) { *t.out = take_block(t.x, t.y); });
  ex.run(std::move(sent), received, c_.st.c_factor);
  return received;
}

// Block (x, y) from its 4 child blocks.  A fill block is empty if they are.  (eq:parentnear, eq:parentfill)
Mat Elimination::assemble_block(int x, int y, BlockMap<double>& received) {
  const std::vector<int>&n = f_.active, &k = f_.kept;
  Mat m;
  if (c_.lists.is_near(x, y)) m = Mat(n[x], n[y]);
  for (const auto [a, b] : child_pairs(x, y)) {
    const Mat part = owns(a, b) ? take_block(a, b) : std::move(at(received, key(Kind::Aux, a, b)));
    if (part.empty()) continue;
    if (m.empty()) m = Mat(n[x], n[y]);
    m.set(a == 2 * x ? 0 : k[2 * x], b == 2 * y ? 0 : k[2 * y], part);
  }
  return m;
}

// Moves out block (x, y) in skeleton coordinates: the near block, or fill plus padded coupling, empty if both are 0.
// Each block has 1 reader.  (eq:pad)
Mat Elimination::take_block(int x, int y) {
  if (c_.lists.is_near(x, y)) return std::move(at(near_, key(Kind::Near, x, y)));
  Mat m;
  const auto f = fill_.find(key(Kind::Fill, x, y));
  if (f != fill_.end()) m = std::move(f->second);
  if (!c_.lists.is_far(x, y)) return m;  // the coupling is in the block of an ancestor pair
  Mat& coupling = at(h_.coup, key(Kind::Coup, x, y));
  if (coupling.empty()) return m;
  if (m.empty()) m = Mat(f_.kept[x], f_.kept[y]);
  m.add(0, 0, coupling);
  if (!c_.opt.keep_h2) coupling = Mat();
  return m;
}

// Dense matrix of all blocks of the root level, at the owners of its column tiles.  (sec:root)
void Elimination::assemble_root() {
  const int first = c_.tree.first(f_.root_level), boxes = c_.tree.count(f_.root_level);
  std::vector<int>& begin = f_.root_begin;
  begin.assign(boxes + 1, 0);
  for (int i = 0; i < boxes; i++) begin[i + 1] = begin[i] + f_.kept[first + i];
  f_.root = std::make_unique<RootLu>(c_.comm, begin[boxes], c_.opt.root_tile);
  RootLu& root = *f_.root;
  Exchange ex(c_.comm);
  BlockMap<double> block;
  std::vector<BlockTask<double>> tasks;
  std::vector<std::vector<int>> use(boxes);  // [column box]: row boxes of the blocks for the tiles of this process
  for (int y = first; y < first + boxes; y++) {
    const std::vector<int> to = root.processes_of(begin[y - first], f_.kept[y]);
    const bool here = std::count(to.begin(), to.end(), c_.rank) > 0;
    for (int x = first; x < first + boxes; x++) {
      const auto k = key(Kind::Aux, x, y);
      if (owns(x, y)) tasks.push_back({x, y, &block[k]});
      if (f_.kept[x] == 0) continue;
      for (int p : to) ex.add(k, c_.owner.own(x, y), p);
      if (here) use[y - first].push_back(x);
    }
  }
  pfor_each(tasks, [&](const BlockTask<double>& t) { *t.out = take_block(t.x, t.y); });
  ex.run(block, block, c_.st.c_factor);
  pfor(boxes, [&](std::int64_t j) {
    for (int x : use[j]) root.add(begin[x - first], begin[j], at(block, key(Kind::Aux, x, first + int(j))));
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

Factors factorise(Context& c, H2<double>& h) {
  Stats& st = c.st;
  const Timer timer{st.t_factor};
  Factors f = Elimination(c, h).run();
  st.b_factor = f.bytes();
  st.root_size = f.root->size();
  std::int64_t count[2] = {0, 0};  // boxes with weak pivots, directions added
  double least = 1;
  for (const Pivot& p : f.pivot) {
    count[0] += p.weak;
    count[1] += p.added;
    least = std::min(least, p.ratio);
  }
  MPI_Allreduce(MPI_IN_PLACE, count, 2, MPI_INT64_T, MPI_SUM, c.comm);
  MPI_Allreduce(&least, &st.min_pivot, 1, MPI_DOUBLE, MPI_MIN, c.comm);
  st.weak_pivots = int(count[0]);
  st.fill_added = int(count[1]);
  return f;
}

}  // namespace ph2
