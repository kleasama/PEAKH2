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
struct Box {  // pivot box
  int b;
  std::array<Range, 2> ring, near;  // [side]: its slots
};
template <Precision T>
struct Round {  // the blocks of some boxes of 1 colour
  BlockMap<T> &g, &h;            // panels of the level
  std::vector<Box> boxes;        // pivot boxes that touch this process
  std::vector<Slot> ring, near;  // partners x in D2(b); in N(b) without b
};
template <Precision T>
struct Panel {  // of a near slot; no matrix if this process does not have the panel
  const Matrix<T>* m = nullptr;
  double norm = 0;
};
struct UpdateRow {     // the targets (x, y) of 1 panel G(x, b) with all panels H(b, y)
  std::size_t g_slot;  // of G(x, b)
  Range h_slots;       // of H(b, y)
};

// Parts of a pivot record that a near block of each side needs; a fill block needs the basis.  (eq:records)
constexpr std::array<Kind, 3> kRecord[] = {{Kind::Tr, Kind::Us, Kind::Gs}, {Kind::Tc, Kind::Vs, Kind::Hs}};
constexpr Kind kBasis[] = {Kind::Us, Kind::Vs};
template <Precision T> const Matrix<T>& part_of(const Pivot<T>& p, Kind k) {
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
Gram take_sum(int n, std::vector<Mat>& term, Range slots) {
  std::vector<const Mat*> part;
  for (std::size_t i = slots.begin; i < slots.end; i++)
    if (!term[i].empty()) part.push_back(&term[i]);
  Gram sum = part.empty() ? Gram() : sum_herm(n, part);
  for (std::size_t i = slots.begin; i < slots.end; i++) term[i] = Mat();
  return sum;
}

// The pairs of the children of x with the children of y.
std::array<std::array<int, 2>, 4> child_pairs(int x, int y) {
  return {{{2 * x, 2 * y}, {2 * x, 2 * y + 1}, {2 * x + 1, 2 * y}, {2 * x + 1, 2 * y + 1}}};
}

// The working state of the LU.  It dies when the factors are complete.
template <Precision T>
class Elimination {
 public:
  Elimination(Context& c, H2<T>& h);
  Factors<T> run();

 private:
  using Level = typename Factors<T>::Level;
  void open_level(int level);
  void take_bases(int level);
  void eliminate_level(const std::vector<std::vector<int>>& colours);
  bool has_late_panels(int x, int y) const;
  Round<T> open_round(const std::vector<int>& boxes);

  // 1 colour round: the compute steps K0 to K3 and the message waves W1 to W3.
  void eliminate(const Round<T>& r);
  void form_fill(const Round<T>& r);                                         // the late products
  std::vector<Mat> form_grams(const Round<T>& r);                            // K0
  std::vector<Mat> send_grams(const Round<T>& r, std::vector<Mat> term);     // W1
  void extend_and_pivot(const Round<T>& r, std::vector<Mat> term);           // K1
  BlockMap<T> send_records(const Round<T>& r);                               // W2
  void form_panels(const Round<T>& r, const BlockMap<T>& received);          // K2
  void project_near(const Round<T>& r, const Slot& s, const BlockMap<T>& received);
  void project_fill(const Slot& s, const BlockMap<T>& received);
  const Matrix<T>& record(Kind k, int b, const BlockMap<T>& received) const;
  BlockMap<T> send_panels(const Round<T>& r);                                // W3
  void schur_update(const Round<T>& r, const BlockMap<T>& received);         // K3
  std::vector<Panel<T>> find_panels(const Round<T>& r, const BlockMap<T>& received) const;
  void subtract(int x, int b, int y, const Matrix<T>& g, const Matrix<T>& h);  // A(x, y) -= G(x, b) H(b, y)

  // Level change, root.
  void assemble_parents(int level);
  BlockMap<T> send_child_blocks(int level);
  Matrix<T> assemble_block(int x, int y, BlockMap<T>& received);
  Matrix<T> take_block(int x, int y);
  void assemble_root();

  bool owns(int x, int y) const { return c_.owner.own(x, y) == c_.rank; }

  Context& c_;
  H2<T>& h_;
  const double tau_;                       // absolute fill threshold: LU tolerance * s  (eq:lutol)
  const double screen_;                    // a product with |G| |H| <= screen_ is skipped  (eq:screen)
  std::array<std::vector<Matrix<T>>, 2> basis_;  // [side][box]: bases in active coordinates, at home
  BlockMap<T> near_, fill_;                // working blocks of the current level
  // [box]: 1 if a block of its round can be here, because this process is in the group of a near or ring partner.
  std::vector<char> touches_;
  std::vector<int> colour_;                                   // [box]
  struct Late { bool possible; std::vector<int> boxes; };     // boxes whose products wait, in their order
  std::unordered_map<std::uint64_t, Late> late_;              // [own fill block]
  Factors<T> f_;
};

template <Precision T> Elimination<T>::Elimination(Context& c, H2<T>& h)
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
  near_ = c.opt.keep_h2 ? BlockMap<T>(h.near) : std::move(h.near);
}

template <Precision T> Factors<T> Elimination<T>::run() {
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
template <Precision T> void Elimination<T>::open_level(int l) {
  f_.levels.push_back({l, {}, {}, {}});
  Level& lv = f_.levels.back();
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
template <Precision T> void Elimination<T>::take_bases(int l) {
  const bool keep = c_.opt.keep_h2;
  for_sides(c_, l, [&](int x, Side side) {
    Matrix<T> &from = h_.basis[side][x], &to = basis_[side][x];
    if (l == c_.tree.depth) {
      to = keep ? Matrix<T>(from) : std::move(from);
      return;
    }
    const int rows = h_.rank[side][2 * x];
    to = Matrix<T>(f_.active[x], from.cols());
    to.set(0, 0, from.block(0, 0, rows, from.cols()));
    to.set(f_.kept[2 * x], 0, from.block(rows, 0, from.rows() - rows, from.cols()));
    if (!keep) from = Matrix<T>();
  });
}

// Several processes: colour by colour, because the blocks of a colour travel together.  1 process: a box waits only for
// its near and ring partners of a lower colour.  Other boxes have no common block with it: equal bits.  (sec:boxgraph)
template <Precision T> void Elimination<T>::eliminate_level(const std::vector<std::vector<int>>& colours) {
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
template <Precision T> bool Elimination<T>::has_late_panels(int x, int y) const {
  if (c_.procs == 1) return true;
  for (int b : c_.lists.near[x])
    if (colour_[b] < std::min(colour_[x], colour_[y]) && c_.lists.is_near(b, y) && !(owns(x, b) && owns(b, y)))
      return false;
  return true;
}

// The slots of the blocks of some boxes of 1 colour.
template <Precision T> Round<T> Elimination<T>::open_round(const std::vector<int>& boxes) {
  Level& lv = f_.levels.back();
  Round<T> r{lv.g, lv.h, {}, {}, {}};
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
template <Precision T> void Elimination<T>::eliminate(const Round<T>& r) {
  form_fill(r);
  extend_and_pivot(r, send_grams(r, form_grams(r)));  // K0, W1, K1
  form_panels(r, send_records(r));                    // W2, K2
  schur_update(r, send_panels(r));                    // W3, K3
}

// A fill block (x, y) has its full size until x or y is eliminated.  Its products need only the factors, so they wait
// until the first of the 2 boxes is the pivot box: few fill blocks have the full size at the same time.  (sec:cost)
template <Precision T> void Elimination<T>::form_fill(const Round<T>& r) {
  const Timer timer{c_.st.t_update};
  const Level& lv = f_.levels.back();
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
template <Precision T> std::vector<Mat> Elimination<T>::form_grams(const Round<T>& r) {
  const Timer timer{c_.st.t_gram};
  std::vector<Mat> term(r.ring.size());
  pfor(std::int64_t(term.size()), [&](std::int64_t i) {
    const Slot& s = r.ring[i];
    if (s.own != c_.rank) return;
    const Matrix<T>& f = at(fill_, s.key(Kind::Fill));
    if (f.empty() || f.norm() <= tau_ / 20) return;
    term[i] = pack_herm(gram(f, s.side == kRow ? 'N' : 'C'));
  });
  return term;
}

// W1: the terms go to home(b).  Result: 1 term for each ring slot of a box with home here.
template <Precision T> std::vector<Mat> Elimination<T>::send_grams(const Round<T>& r, std::vector<Mat> term) {
  if (c_.procs == 1) return term;
  const Timer timer{c_.st.t_gram};
  Exchange ex(c_.comm);
  BlockMap<double> sent, received;
  for (std::size_t i = 0; i < term.size(); i++) {
    const Slot& s = r.ring[i];
    ex.add(s.gram_key(), s.own, c_.owner.home(s.b));
    if (s.own == c_.rank && !c_.mine(s.b)) sent[s.gram_key()] = std::move(term[i]);
  }
  ex.run(std::move(sent), received, c_.st.c_factor);
  for (std::size_t i = 0; i < term.size(); i++) {
    const Slot& s = r.ring[i];
    if (s.own != c_.rank && c_.mine(s.b)) term[i] = std::move(at(received, s.gram_key()));
  }
  return term;
}

// K1 at home(b): the fill extends both bases, then the LU of the redundant part.  (sec:extension, alg:pivot)
template <Precision T> void Elimination<T>::extend_and_pivot(const Round<T>& r, std::vector<Mat> term) {
  const Timer timer{c_.st.t_pivot};
  std::vector<const Box*> boxes;  // with home here
  for (const Box& box : r.boxes)
    if (c_.mine(box.b)) boxes.push_back(&box);
  std::vector<std::array<Split, 2>> split(boxes.size());  // [box][side]
  pfor(2 * std::int64_t(boxes.size()), [&](std::int64_t i) {
    const Box& box = *boxes[i / 2];
    const Side side = Side(i % 2);
    const Gram g = take_sum(f_.active[box.b], term, box.ring[side]);
    split[i / 2][side] = extend(in_double(std::move(basis_[side][box.b])), g, tau_);
    basis_[side][box.b] = {};
  });
  pfor(std::int64_t(boxes.size()), [&](std::int64_t i) {
    const int b = boxes[i]->b;
    Matrix<T>& near = at(near_, key(Kind::Near, b, b));
    Mat a = in_double(std::move(near));
    if (!std::isfinite(a.norm()))
      throw std::runtime_error("RS-S: entries of box " + std::to_string(b) + " are not finite");
    f_.pivot[b] = eliminate_box<T>(a, std::move(split[i][kRow]), std::move(split[i][kCol]), c_.scale, c_.opt.guard);
    near = rounded<T>(std::move(a));
    f_.kept[b] = f_.pivot[b].us.cols();
  });
}

// W2: the pivot records go from home(b) to the owners of the blocks in row b and column b.
template <Precision T> BlockMap<T> Elimination<T>::send_records(const Round<T>& r) {
  BlockMap<T> received;
  if (c_.procs == 1) return received;
  const Timer timer{c_.st.t_panel};
  Exchange ex(c_.comm);
  for (const Slot& s : r.near)
    for (Kind k : kRecord[s.side]) ex.add(key(k, s.b), c_.owner.home(s.b), s.own);
  for (const Slot& s : r.ring) ex.add(key(kBasis[s.side], s.b), c_.owner.home(s.b), s.own);
  const auto get = [&](std::uint64_t k) -> const Matrix<T>& { return part_of(f_.pivot[x_of(k)], kind_of(k)); };
  ex.run(get, received, c_.st.c_factor);
  return received;
}

// Part k of the record of box b, own or received.
template <Precision T> const Matrix<T>& Elimination<T>::record(Kind k, int b, const BlockMap<T>& received) const {
  return c_.mine(b) ? part_of(f_.pivot[b], k) : at(received, key(k, b));
}

// K2 at the owners of the blocks in row b and column b: the panels, and all blocks in skeleton coordinates of b.
template <Precision T> void Elimination<T>::form_panels(const Round<T>& r, const BlockMap<T>& received) {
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
template <Precision T>
void Elimination<T>::project_near(const Round<T>& r, const Slot& s, const BlockMap<T>& received) {
  const auto rec = [&](Kind k) -> const Matrix<T>& { return record(k, s.b, received); };
  Matrix<T>& a = at(near_, s.key(Kind::Near));
  Matrix<T> p;
  if (s.side == kRow) {  // H = T^r A,  A <- U^* A - G_S H
    Matrix<T>& h = at(r.h, s.panel_key());
    h = mul(rec(Kind::Tr), a);
    p = mul(rec(Kind::Us), a, 'C');
    gemm('N', 'N', -1.0, rec(Kind::Gs), h, 1.0, p);
  } else {  // G = A T^c,  A <- A V - G H_S
    Matrix<T>& g = at(r.g, s.panel_key());
    g = mul(a, rec(Kind::Tc));
    p = mul(a, rec(Kind::Vs));
    gemm('N', 'N', -1.0, g, rec(Kind::Hs), 1.0, p);
  }
  a = std::move(p);
}

// F <- U^* F  or  F V.  This drops the redundant part of the fill; the extension bounds its norm.  (eq:dropped)
template <Precision T> void Elimination<T>::project_fill(const Slot& s, const BlockMap<T>& received) {
  Matrix<T>& f = at(fill_, s.key(Kind::Fill));
  if (f.empty()) return;
  const Matrix<T>& basis = record(kBasis[s.side], s.b, received);
  f = s.side == kRow ? mul(basis, f, 'C') : mul(f, basis);
}

// W3: the panels H(b, x) and G(x, b) go to the owners of all targets in column x and row x, never a product.
template <Precision T> BlockMap<T> Elimination<T>::send_panels(const Round<T>& r) {
  BlockMap<T> received;
  if (c_.procs == 1) return received;
  const Timer timer{c_.st.t_update};
  Exchange ex(c_.comm);
  for (const Slot& s : r.near)
    for (int z : c_.lists.near[s.b])
      if (z != s.b) ex.add(s.panel_key(), s.own, s.side == kRow ? c_.owner.own(z, s.x) : c_.owner.own(s.x, z));
  const auto get = [&](std::uint64_t k) -> const Matrix<T>& { return at(kind_of(k) == Kind::H ? r.h : r.g, k); };
  ex.run(get, received, c_.st.c_factor);
  return received;
}

// K3 at the owners of the targets: A(x, y) -= G(x, b) H(b, y) for near and fill blocks, but not the late products.  A
// target gets at most 1 product in a round, so it has 1 writer.  (eq:schur, prop:writer)
template <Precision T> void Elimination<T>::schur_update(const Round<T>& r, const BlockMap<T>& received) {
  const Timer timer{c_.st.t_update};
  const std::vector<Panel<T>> panel = find_panels(r, received);
  std::vector<UpdateRow> rows;
  for (const Box& box : r.boxes)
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
template <Precision T>
std::vector<Panel<T>> Elimination<T>::find_panels(const Round<T>& r, const BlockMap<T>& received) const {
  std::vector<Panel<T>> panel(r.near.size());
  pfor(std::int64_t(panel.size()), [&](std::int64_t i) {
    const Slot& s = r.near[i];
    const BlockMap<T>& from = s.own != c_.rank ? received : s.side == kRow ? r.h : r.g;
    const auto it = from.find(s.panel_key());
    if (it != from.end()) panel[i] = {&it->second, it->second.norm()};
  });
  return panel;
}

template <Precision T> void Elimination<T>::subtract(int x, int b, int y, const Matrix<T>& g, const Matrix<T>& h) {
  if (c_.opt.trace) {
#pragma omp critical(ph2_trace)
    f_.trace.push_back({b, x, y});
  }
  Matrix<T>& a = c_.lists.is_near(x, y) ? at(near_, key(Kind::Near, x, y)) : at(fill_, key(Kind::Fill, x, y));
  if (a.empty()) a = Matrix<T>(g.rows(), h.cols());
  gemm('N', 'N', -1.0, g, h, 1.0, a);
}

// Level change: the near and fill blocks of a level replace those of the child level.  (sec:level)
template <Precision T> void Elimination<T>::assemble_parents(int l) {
  const Timer timer{c_.st.t_level};
  for (int x = c_.tree.first(l); x < 2 * c_.tree.first(l); x++) f_.active[x] = f_.kept[2 * x] + f_.kept[2 * x + 1];
  BlockMap<T> received = send_child_blocks(l), near, fill;
  std::vector<BlockTask<T>> tasks;
  for (int x : c_.groups(l)) {
    for (int y : c_.lists.near[x])
      if (owns(x, y)) tasks.push_back({x, y, &near[key(Kind::Near, x, y)]});
    for (int y : c_.lists.ring[x])
      if (owns(x, y)) tasks.push_back({x, y, &fill[key(Kind::Fill, x, y)]});
  }
  // The factors stay between the child blocks: the parent blocks do not fit into the holes of these.  (sec:cost)
  std::int64_t bytes = 0;
  for (const BlockTask<T>& t : tasks) bytes += std::int64_t(sizeof(std::complex<T>)) * f_.active[t.x] * f_.active[t.y];
  mem::make_room(bytes);
  pfor_each(tasks, [&](const BlockTask<T>& t) { *t.out = assemble_block(t.x, t.y, received); });
  near_ = std::move(near);
  fill_ = std::move(fill);
}

// Message: child blocks go to the owners of the parent blocks of a level.  Key (Aux, x, y).
template <Precision T> BlockMap<T> Elimination<T>::send_child_blocks(int l) {
  BlockMap<T> sent, received;
  if (c_.procs == 1) return received;
  Exchange ex(c_.comm);
  std::vector<BlockTask<T>> tasks;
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
  pfor_each(tasks, [&](const BlockTask<T>& t) { *t.out = take_block(t.x, t.y); });
  ex.run(std::move(sent), received, c_.st.c_factor);
  return received;
}

// Block (x, y) from its 4 child blocks.  A fill block is empty if they are.  (eq:parentnear, eq:parentfill)
template <Precision T> Matrix<T> Elimination<T>::assemble_block(int x, int y, BlockMap<T>& received) {
  const std::vector<int>&n = f_.active, &k = f_.kept;
  Matrix<T> m;
  if (c_.lists.is_near(x, y)) m = Matrix<T>(n[x], n[y]);
  for (const auto [a, b] : child_pairs(x, y)) {
    const Matrix<T> part = owns(a, b) ? take_block(a, b) : std::move(at(received, key(Kind::Aux, a, b)));
    if (part.empty()) continue;
    if (m.empty()) m = Matrix<T>(n[x], n[y]);
    m.set(a == 2 * x ? 0 : k[2 * x], b == 2 * y ? 0 : k[2 * y], part);
  }
  return m;
}

// Moves out block (x, y) in skeleton coordinates: the near block, or fill plus padded coupling, empty if both are 0.
// Each block has 1 reader.  (eq:pad)
template <Precision T> Matrix<T> Elimination<T>::take_block(int x, int y) {
  if (c_.lists.is_near(x, y)) return std::move(at(near_, key(Kind::Near, x, y)));
  Matrix<T> m;
  const auto f = fill_.find(key(Kind::Fill, x, y));
  if (f != fill_.end()) m = std::move(f->second);
  if (!c_.lists.is_far(x, y)) return m;  // the coupling is in the block of an ancestor pair
  Matrix<T>& coupling = at(h_.coup, key(Kind::Coup, x, y));
  if (coupling.empty()) return m;
  if (m.empty()) m = Matrix<T>(f_.kept[x], f_.kept[y]);
  m.add(0, 0, coupling);
  if (!c_.opt.keep_h2) coupling = Matrix<T>();
  return m;
}

// Dense matrix of all blocks of the root level, at the owners of its column tiles.  (sec:root)
template <Precision T> void Elimination<T>::assemble_root() {
  const int first = c_.tree.first(f_.root_level), boxes = c_.tree.count(f_.root_level);
  std::vector<int>& begin = f_.root_begin;
  begin.assign(boxes + 1, 0);
  for (int i = 0; i < boxes; i++) begin[i + 1] = begin[i] + f_.kept[first + i];
  f_.root = std::make_unique<RootLu<T>>(c_.comm, begin[boxes], c_.opt.root_tile);
  RootLu<T>& root = *f_.root;
  Exchange ex(c_.comm);
  BlockMap<T> block;
  std::vector<BlockTask<T>> tasks;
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
  pfor_each(tasks, [&](const BlockTask<T>& t) { *t.out = take_block(t.x, t.y); });
  ex.run(block, block, c_.st.c_factor);
  pfor(boxes, [&](std::int64_t j) {
    for (int x : use[j]) root.add(begin[x - first], begin[j], at(block, key(Kind::Aux, x, first + int(j))));
  });
  near_.clear();
  fill_.clear();
}
}  // namespace

template <Precision T> std::int64_t Factors<T>::bytes() const {
  std::int64_t b = root->bytes() / std::int64_t(sizeof(std::complex<T>));
  for (const Pivot<T>& p : pivot)
    for (const Matrix<T>* m : {&p.tr, &p.us, &p.gs, &p.tc, &p.vs, &p.hs}) b += m->size();
  for (const Level& lv : levels)
    for (const auto* m : {&lv.g, &lv.h})
      for (const auto& e : *m) b += e.second.size();
  return b * std::int64_t(sizeof(std::complex<T>));
}

template <Precision T> Factors<T> factorise(Context& c, H2<T>& h) {
  Stats& st = c.st;
  const Timer timer{st.t_factor};
  Factors<T> f = Elimination<T>(c, h).run();
  st.b_factor = f.bytes();
  st.root_size = f.root->size();
  std::int64_t count[2] = {0, 0};  // boxes with weak pivots, directions added
  double least = 1;
  for (const Pivot<T>& p : f.pivot) {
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

#define PH2_INSTANTIATE(T)   \
  template struct Factors<T>; \
  template Factors<T> factorise(Context&, H2<T>&);
PH2_INSTANTIATE(float)
PH2_INSTANTIATE(double)

}  // namespace ph2
