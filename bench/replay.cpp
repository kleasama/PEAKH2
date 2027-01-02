// Scaling model of build, LU and solve for P processes with t threads, from 1 run with P = 1, t = 1.
// 1. record: the run, its measured times and the sizes of its blocks.  2. fit: 1 rate for each phase.
// 3. replay: the tasks and the messages of the solver on the clocks of P processes.
// Not in the model: memory bandwidth, network load.  (sec:replay, tab:replaycost)
#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "args.hpp"
#include "cases.hpp"
#include "clock.hpp"
#include "solver.hpp"

using namespace ph2;
using namespace bench;

namespace {
const std::vector<args::Option> kOptions = {
    {"case", "ellipsoid", "a case of ph2_run with the default weight and distance"},
    {"n", "64000", "size of the case, as in ph2_run"},
    {"k", "1", "wave number (1/m)"},
    {"pmax", "256", "largest number of processes P: rows for 1, 2, 4, ..., pmax"},
    {"threads", "1", "largest number of threads t of 1 process: rows for 1, 2, 4, ..., threads"},
    {"alpha", "2e-6", "latency: time of a message without data (s)"},
    {"beta", "1e-10", "time of 1 byte (s)"},
    {"entry", "0", "> 0: time of 1 matrix entry (s), for a kernel that is no case; 0: the measured time"},
};

// Run with P = 1, t = 1: all that the replay reads.
struct Record {
  Problem problem;
  std::unique_ptr<Kernel> kernel;
  std::unique_ptr<Solver<>> solver;
  double t_build = 0, t_solve = 0;
  std::vector<int> active, kept;                         // as in Factors
  std::array<std::vector<int>, 2> id, rank;              // [side]: sizes of the bases after ID and recompression
  std::array<std::vector<int>, 2> sample, upper;         // [side]: columns of the sample; those for the parent
  // [side][x][i]: columns of the sample in box i of the far list of x; those in its skeleton of the other side.
  std::array<std::vector<std::vector<std::array<int, 2>>>, 2> known;
  std::vector<std::vector<std::vector<int>>> rounds;     // boxes of each level and colour
  std::vector<int> colour;                               // of each box
  std::vector<std::vector<std::array<int, 3>>> updates;  // {B, X, Y} of each pivot box B
  const Context& context() const { return solver->context(); }
};

// Least time of 3 solves with 1 right-hand side.
double solve_time(const Solver<>& s, int n) {
  Local b{Mat(n, 1)};
  for (int i = 0; i < n; i++) b.m(i, 0) = 1;
  double best = 1e300;
  for (int i = 0; i < 3; i++) {
    const double t0 = MPI_Wtime();
    s.solve(b);
    best = std::min(best, MPI_Wtime() - t0);
  }
  return best;
}

Record record(const Problem& problem, Options o) {
  o.trace = true;
  omp_set_num_threads(1);
  Record r;
  r.problem = problem;
  r.kernel = make_kernel(problem);
  const double t0 = MPI_Wtime();
  r.solver = std::make_unique<Solver<>>(*r.kernel, o, MPI_COMM_SELF);
  r.solver->build();
  r.t_build = MPI_Wtime() - t0;
  r.solver->factor();
  r.t_solve = solve_time(*r.solver, r.kernel->size());
  const Factors<double>& f = r.solver->rss().factors();
  const H2<double>& h = r.solver->h2();
  const Context& c = r.context();
  r.active = f.active, r.kept = f.kept;
  for (Side s : {kRow, kCol})
    for (const auto& v : h.skeleton[s]) r.id[s].push_back(int(v.size()));
  r.rank = h.rank;
  for (Side s : {kRow, kCol}) {
    r.sample[s].resize(c.tree.nodes()), r.upper[s].resize(c.tree.nodes()), r.known[s].resize(c.tree.nodes());
    for (int x = c.tree.first(c.lists.top); x < c.tree.nodes(); x++) {
      const std::vector<int>& columns = h.columns[s][x];
      r.sample[s][x] = r.upper[s][x] = int(columns.size());
      for (int y : c.lists.far[x]) {
        const auto& skel = h.skeleton[1 - s][y];
        std::array<int, 2> n{};
        for (int j : columns)
          if (c.tree.beg[y] <= j && j < c.tree.end[y]) n[0]++, n[1] += std::count(skel.begin(), skel.end(), j) > 0;
        r.upper[s][x] -= n[0];
        r.known[s][x].push_back(n);
      }
    }
  }
  r.rounds.resize(c.tree.depth + 1);
  r.colour.resize(c.tree.nodes());
  for (int l = c.lists.top; l <= c.tree.depth; l++) {
    r.rounds[l] = colour_level(c.tree, c.lists, l);
    for (std::size_t q = 0; q < r.rounds[l].size(); q++)
      for (int b : r.rounds[l][q]) r.colour[b] = int(q);
  }
  r.updates.resize(c.tree.nodes());
  for (const auto& u : f.trace) r.updates[u[0]].push_back(u);
  return r;
}

// Replay of 1 pair P x t with the tasks and items of the solver.  A step of the build or the LU has the name of the
// solver function; the wave before or after it is in the same function.
class Replay {
 public:
  Replay(const Record& r, int procs, const Machine& m)
      : r_(r), t_(r.context().tree), ls_(r.context().lists), procs_(procs), o_(build_owner(t_, ls_, procs)),
        clock_(procs, m) {}
  Result build();
  Result factor();
  Result solve();

 private:
  // f(x) for the boxes of a level.
  template <class F>
  void for_boxes(int l, const F& f) const {
    for (int x = t_.first(l); x < 2 * t_.first(l); x++) f(x);
  }
  // f(x, y, owner) for the coupling blocks of a level.
  template <class F>
  void for_couplings(int l, const F& f) const {
    for_boxes(l, [&](int x) { for (int y : ls_.far[x]) f(x, y, o_.own(x, y)); });
  }
  // f(x, side, owner) for the blocks (b, x) and (x, b) of a pivot box b, as Slot of rss_factor.cpp.
  template <class F>
  void for_slots(const std::vector<int>& partners, int b, const F& f) const {
    for (int x : partners)
      if (x != b) f(x, kRow, o_.own(b, x)), f(x, kCol, o_.own(x, b));
  }
  using Words = std::function<double(int box, Side side)>;
  void near_blocks(bool diagonal);
  void id_level(int l);
  void couplings(int l);
  void from_children(int l, const Words& words);
  void add_to_owners(int l, const Words& words);
  void recompress();

  // The boxes of 1 colour.  Boxes of a lower colour have their skeleton size.
  struct Round {
    int level, colour;
  };
  const std::vector<int>& pivots(Round q) const { return r_.rounds[q.level][q.colour]; }
  double size(int x, Round q) const { return r_.colour[x] < q.colour ? r_.kept[x] : r_.active[x]; }
  double redundant(int b) const { return r_.active[b] - r_.kept[b]; }
  bool has_fill(int x, int y) const { return fill_.count(key(Kind::Fill, x, y)) > 0; }
  void form_grams(Round q);
  void extend_and_pivot(Round q);
  void form_panels(Round q);
  void schur_update(Round q);
  void assemble_parents(int l);
  void root();

  void segments(int l, bool forward);
  void solve_pivots(Round q);
  void solve_products(const std::vector<int>& from, bool back, bool known);
  void solve_root();

  const Record& r_;
  const Tree& t_;
  const Lists& ls_;
  int procs_;
  const Owner o_;
  Clock clock_;
  std::unordered_set<std::uint64_t> fill_;  // fill blocks of the level that exist
};

// Build without tree, lists and owner map.  (sec:buildorder)
Result Replay::build() {
  for (int i = 0; i < 2; i++) clock_.to_all(3 * sizeof(double) * double(t_.n));  // points: constructor, ID
  near_blocks(true);
  const int steps = r_.context().opt.equilibrate ? kScalingSteps : 0;
  for (int i = 0; i < steps; i++) clock_.reduce(sizeof(double) * double(t_.n));
  for (int l = t_.depth; l >= ls_.top; l--) id_level(l), couplings(l);
  recompress();
  near_blocks(false);
  return clock_.result();
}

void Replay::near_blocks(bool diagonal) {
  for_boxes(t_.depth, [&](int x) {
    for (int y : ls_.near[x])
      if ((x == y) == diagonal) clock_.work(o_.own(x, y), kBlock, double(t_.size(x)) * t_.size(y));
  });
  clock_.run();
}

// Skeletons and known entries of the children up, tiles of the samples to the home, ID at home.  (alg:id)
void Replay::id_level(int l) {
  if (l < t_.depth)
    for_boxes(l, [&](int x) {
      const auto [a, b] = o_.group(x);
      for (int ch : {2 * x, 2 * x + 1})
        for (Side s : {kRow, kCol}) {
          const Kind skeleton = s == kRow ? Kind::SkelR : Kind::SkelC;
          clock_.send(key(Kind::Aux, ch, s), o_.home(ch), o_.home(x), (r_.id[s][ch] + 1.0) * r_.upper[s][ch]);
          for (int p = a; p <= b; p++) {
            clock_.send(key(skeleton, ch), o_.home(ch), p, r_.id[s][ch]);
            clock_.send(key(skeleton, ch, 1), o_.home(ch), p, r_.upper[s][ch]);
          }
        }
    });
  clock_.deliver();
  for_boxes(l, [&](int x) {
    const auto [a, b] = o_.group(x);
    for (Side s : {kRow, kCol}) {
      const std::vector<int>& tile = r_.solver->h2().tiles[s][x];
      for (int i = 0; i < int(tile.size()); i++) {
        if (tile[i] == 0) continue;  // only the other side needs this tile
        const int p = a + i % (b - a + 1);
        clock_.work(p, kSample, tile[i]);
        clock_.send(key(s == kRow ? Kind::WorkR : Kind::WorkC, x, i), p, o_.home(x), tile[i]);
      }
    }
  });
  clock_.run();
  clock_.deliver();
  for_boxes(l, [&](int x) {
    for (Side s : {kRow, kCol}) {
      const double candidates = l == t_.depth ? t_.size(x) : r_.id[s][2 * x] + r_.id[s][2 * x + 1];
      clock_.work(o_.home(x), kId, candidates * r_.sample[s][x] * r_.id[s][x]);
    }
  });
  clock_.run();
  clock_.reduce(sizeof(int) * 2.0 * t_.count(l));
}

void Replay::couplings(int l) {
  for_couplings(l, [&](int x, int y, int own) {
    const auto known = [&](Side s, int a, int b) {
      return r_.known[s][a][std::lower_bound(ls_.far[a].begin(), ls_.far[a].end(), b) - ls_.far[a].begin()];
    };
    const auto cols = known(kRow, x, y), rows = known(kCol, y, x);
    const int m = r_.id[kRow][x], n = r_.id[kCol][y];
    clock_.send(key(Kind::SkelR, x), o_.home(x), own, m);
    clock_.send(key(Kind::SkelC, y), o_.home(y), own, n);
    clock_.send(key(Kind::WorkR, x, y), o_.home(x), own, (m + 1.0) * cols[0]);
    clock_.send(key(Kind::WorkC, y, x), o_.home(y), own, (n + 1.0) * rows[0]);
    clock_.work(own, kBlock, double(m - rows[1]) * (n - cols[1]));
  });
  clock_.deliver();
  clock_.run();
}

// Matrices of the children to the homes of the boxes of a level.
void Replay::from_children(int l, const Words& words) {
  if (l == t_.depth) return;
  for_boxes(l, [&](int x) {
    for (int ch : {2 * x, 2 * x + 1})
      for (Side s : {kRow, kCol}) clock_.send(key(Kind::Aux, ch, s), o_.home(ch), o_.home(x), words(ch, s));
  });
  clock_.deliver();
}
// Matrices of the boxes of a level for the owners of their coupling blocks.
void Replay::add_to_owners(int l, const Words& words) {
  for_couplings(l, [&](int x, int y, int own) {
    clock_.send(key(Kind::Aux, x, kRow), o_.home(x), own, words(x, kRow));
    clock_.send(key(Kind::Aux, y, kCol), o_.home(y), own, words(y, kCol));
  });
}

// Grams up, weights down, new bases up, new couplings.  (alg:recompress, tab:buildmessages)
void Replay::recompress() {
  const auto id = [&](int x, Side s) { return double(r_.id[s][x]); };
  const auto full = [&](int x, Side s) { return id(x, s) * id(x, s); };
  const auto packed = [&](int x, Side s) { return id(x, s) * (id(x, s) + 1) / 2; };
  const auto change = [&](int x, Side s) { return r_.rank[s][x] * id(x, s); };
  for (int l = t_.depth; l >= ls_.top; l--) from_children(l, packed);
  for (int l = ls_.top; l <= t_.depth; l++) {
    add_to_owners(l, packed);
    clock_.deliver();
    for_couplings(l, [&](int x, int y, int own) {
      clock_.work(own, kRecomp, 8 * id(x, kRow) * id(y, kCol) * (id(x, kRow) + id(y, kCol)));
      clock_.send(key(Kind::WorkR, x, y), own, o_.home(x), packed(x, kRow));
      clock_.send(key(Kind::WorkC, x, y), own, o_.home(y), packed(y, kCol));
    });
    clock_.run();
    clock_.deliver();
    if (l == ls_.top) continue;
    for_boxes(l, [&](int x) {
      for (Side s : {kRow, kCol}) clock_.send(key(Kind::Aux, x, s), o_.home(x / 2), o_.home(x), full(x, s));
    });
    clock_.deliver();
  }
  for (int l = t_.depth; l >= ls_.top; l--) {
    from_children(l, change);
    for_boxes(l, [&](int x) {  // QR, eigenvalues, products
      for (Side s : {kRow, kCol}) clock_.work(o_.home(x), kRecomp, 100 * std::pow(id(x, s), 3));
    });
    clock_.run();
  }
  for (int l = ls_.top; l <= t_.depth; l++) add_to_owners(l, change);
  clock_.deliver();
}

// (alg:rss, fig:round, tab:messages)
Result Replay::factor() {
  for (int l = t_.depth; l >= ls_.top; l--) {
    if (l < t_.depth) assemble_parents(l);
    for (Round q{l, 0}; q.colour < int(r_.rounds[l].size()); q.colour++) {
      form_grams(q);
      extend_and_pivot(q);
      form_panels(q);
      schur_update(q);
    }
    clock_.reduce(sizeof(int) * double(t_.nodes()));
  }
  root();
  return clock_.result();
}

// K0, W1.  The solver sends a Gram below tau / 20 as an empty block; the record does not have its norm.
void Replay::form_grams(Round q) {
  for (int b : pivots(q))
    for_slots(ls_.ring[b], b, [&](int x, Side side, int own) {
      const double n = r_.active[b];
      const bool full = side == kRow ? has_fill(b, x) : has_fill(x, b);
      if (full) clock_.product(own, 8 * n * n * size(x, q));
      const auto k = side == kRow ? key(Kind::GramR, b, x) : key(Kind::GramC, x, b);
      clock_.send(k, own, o_.home(b), full ? n * (n + 1) / 2 : 0);
    });
  clock_.run();
  clock_.deliver();
}

// K1.  Chain of 1 box: measured, both bases in parallel; QR and eigenvalues are serial.  (eq:wave)
void Replay::extend_and_pivot(Round q) {
  for (int b : pivots(q)) {
    const double n = r_.active[b];
    clock_.work(o_.home(b), kPivot, n * n * n, std::min(0.6, 0.2 + 37.0 / n));
  }
  clock_.run();
}

// W2, K2
void Replay::form_panels(Round q) {
  for (int b : pivots(q)) {
    const double n = r_.active[b], k = r_.kept[b], r = redundant(b);
    const auto basis = [&](int, Side side, int own) {
      clock_.send(key(side == kRow ? Kind::Us : Kind::Vs, b), o_.home(b), own, n * k);
    };
    for_slots(ls_.ring[b], b, basis);
    for_slots(ls_.near[b], b, basis);
    for_slots(ls_.near[b], b, [&](int, Side side, int own) {
      clock_.send(key(side == kRow ? Kind::Tr : Kind::Tc, b), o_.home(b), own, n * r);
      clock_.send(key(side == kRow ? Kind::Gs : Kind::Hs, b), o_.home(b), own, k * r);
    });
  }
  clock_.deliver();
  for (int b : pivots(q)) {
    const double n = r_.active[b], k = r_.kept[b], r = redundant(b);
    for_slots(ls_.near[b], b, [&](int x, Side, int own) { clock_.product(own, 8 * size(x, q) * (n * n + k * r)); });
    for_slots(ls_.ring[b], b, [&](int x, Side side, int own) {
      if (side == kRow ? has_fill(b, x) : has_fill(x, b)) clock_.product(own, 8 * n * k * size(x, q));
    });
  }
  clock_.run();
}

// W3, K3
void Replay::schur_update(Round q) {
  for (int b : pivots(q))
    for_slots(ls_.near[b], b, [&](int x, Side side, int own) {
      const auto panel = side == kRow ? key(Kind::H, b, x) : key(Kind::G, x, b);
      for (int z : ls_.near[b])
        if (z != b) clock_.send(panel, own, side == kRow ? o_.own(z, x) : o_.own(x, z), redundant(b) * size(x, q));
    });
  clock_.deliver();
  for (int b : pivots(q))
    for (const auto& [pivot, x, y] : r_.updates[b]) {
      clock_.product(o_.own(x, y), 8 * size(x, q) * size(y, q) * redundant(b));
      if (!ls_.is_near(x, y)) fill_.insert(key(Kind::Fill, x, y));
    }
  clock_.run();
}

// Near and fill blocks of level l, each from its 4 child blocks.  (eq:parentnear, eq:parentfill)
void Replay::assemble_parents(int l) {
  std::unordered_set<std::uint64_t> fill;
  const auto exists = [&](int a, int b) {
    return ls_.is_near(a, b) || ls_.is_far(a, b) || has_fill(a, b);
  };
  for_boxes(l, [&](int x) {
    for (const auto* list : {&ls_.near[x], &ls_.ring[x]})
      for (int y : *list) {
        bool any = false;
        for (int a : {2 * x, 2 * x + 1})
          for (int b : {2 * y, 2 * y + 1}) {
            const bool full = exists(a, b);
            any = any || full;
            clock_.send(key(Kind::Aux, a, b), o_.own(a, b), o_.own(x, y), full ? double(r_.kept[a]) * r_.kept[b] : 0);
          }
        if (any) clock_.work(o_.own(x, y), kLevel, double(r_.active[x]) * r_.active[y]);
        if (any && list == &ls_.ring[x]) fill.insert(key(Kind::Fill, x, y));
      }
  });
  clock_.deliver();
  clock_.run();
  fill_.swap(fill);
}

// Blocks to the owners of the column tiles; then for each tile the panel, its broadcast and the updates.  (sec:root)
void Replay::root() {
  const int l = std::min(ls_.top, t_.depth), n = r_.context().st.root_size, tile = r_.context().opt.root_tile;
  int begin = 0;
  for_boxes(l, [&](int y) {
    for (int q = begin / tile; q * tile < begin + r_.kept[y]; q++)
      for_boxes(l, [&](int x) {
        const double words = double(r_.kept[x]) * r_.kept[y];
        if (r_.kept[x] > 0) clock_.send(key(Kind::Aux, x, y), o_.own(x, y), q % procs_, words);
      });
    begin += r_.kept[y];
  });
  clock_.deliver();
  for (int a = 0; a < n; a += tile) {
    const double rows = n - a, width = std::min(tile, n - a);
    clock_.work(a / tile % procs_, kRoot, 4 * width * width * (rows - width / 3));
    clock_.run();
    clock_.broadcast(rows * width);
    for (int j = a + tile; j < n; j += tile)
      clock_.work(j / tile % procs_, kRoot, 8 * width * std::min(tile, n - j) * (rows - width / 2));
    clock_.run();
  }
}

// 1 right-hand side.  (alg:solve)
Result Replay::solve() {
  for (int l = t_.depth; l >= ls_.top; l--) {
    if (l < t_.depth) segments(l, true);
    for (Round q{l, 0}; q.colour < int(r_.rounds[l].size()); q.colour++) {
      solve_pivots(q);
      solve_products(pivots(q), false, false);
    }
  }
  solve_root();
  for (int l = ls_.top; l <= t_.depth; l++) {
    std::vector<int> level;
    for_boxes(l, [&](int b) { level.push_back(b); });
    solve_products(level, true, true);
    for (Round q{l, int(r_.rounds[l].size()) - 1}; q.colour >= 0; q.colour--) {
      solve_pivots(q);
      solve_products(pivots(q), true, false);
    }
    if (l < t_.depth) segments(l, false);
  }
  return clock_.result();
}

// Segments of the vector from the children to the boxes of level l (forward) or back.
void Replay::segments(int l, bool forward) {
  for_boxes(l, [&](int x) {
    for (int ch : {2 * x, 2 * x + 1})
      clock_.send(key(Kind::Vec, ch), o_.home(forward ? ch : x), o_.home(forward ? x : ch), r_.kept[ch]);
  });
  clock_.deliver();
}

void Replay::solve_pivots(Round q) {
  for (int b : pivots(q))
    clock_.work(o_.home(b), kSolve, 8.0 * (r_.active[b] * double(r_.active[b]) + r_.kept[b] * redundant(b)));
  clock_.run();
}

// At the owners of the panels, for the neighbours y of the boxes b: G(y, b) x(b) forward, H(y, b) x(b) backward.
// Backward, known: b has a lower colour than y, its skeleton part is known from the parent level.
void Replay::solve_products(const std::vector<int>& from, bool back, bool known) {
  const auto panels = [&](const auto& f) {  // f(b, y, owner, rows, columns)
    for (int b : from)
      for (int y : ls_.near[b]) {
        if (y == b || (back && (r_.colour[b] < r_.colour[y]) != known)) continue;
        const double rows = back ? redundant(y) : r_.colour[y] < r_.colour[b] ? r_.kept[y] : r_.active[y];
        f(b, y, o_.own(y, b), rows, !back ? redundant(b) : known ? r_.kept[b] : r_.active[b]);
      }
  };
  panels([&](int b, int, int own, double, double cols) { clock_.send(key(Kind::Vec, b), o_.home(b), own, cols); });
  clock_.deliver();
  panels([&](int b, int y, int own, double rows, double cols) {
    clock_.work(own, kSolve, 8 * rows * cols);
    clock_.send(key(Kind::Aux, y, b), own, o_.home(y), rows);
  });
  clock_.run();
  clock_.deliver();
}

// Sum of the root vector on all processes; then the tiles down and up.
void Replay::solve_root() {
  const int n = r_.context().st.root_size, tile = r_.context().opt.root_tile;
  clock_.reduce(sizeof(cplx) * double(n));
  for (bool up : {false, true})
    for (int a = 0; a < n; a += tile) {
      const double width = std::min(tile, n - a), rows = up ? a + width : n - a;
      clock_.work(a / tile % procs_, kSolve, 8 * width * rows);
      clock_.run();
      clock_.broadcast(rows);
    }
}

// Build, LU, solve.  The build has the measured time of tree, lists and owner map: each process does this work.
using Stages = std::array<Result, 3>;
Stages replay(const Record& r, int procs, const Machine& m) {
  const auto start = [&] { return Replay(r, procs, m); };
  Stages s = {start().build(), start().factor(), start().solve()};
  s[0].time += r.context().st.t_symbolic;
  return s;
}

// Rate of each phase: its work in the record / its measured time.
PerPhase fit(const Record& r) {
  Machine unit;
  unit.rate.fill(1);
  const Stats& q = r.context().st;
  PerPhase time{}, rate{};
  time[kSample] = q.t_sample, time[kId] = q.t_id, time[kBlock] = q.t_coup + q.t_near, time[kRecomp] = q.t_recomp;
  time[kProduct] = q.t_gram + q.t_panel + q.t_update, time[kPivot] = q.t_pivot, time[kLevel] = q.t_level;
  time[kRoot] = q.t_root, time[kSolve] = r.t_solve;
  for (const Result& s : replay(r, 1, unit))
    for (int f = 0; f < kPhases; f++) rate[f] += s.work[f];
  for (int f = 0; f < kPhases; f++) rate[f] = rate[f] > 0 ? rate[f] / time[f] : 1;
  return rate;
}

// 1, 2, 4, ..., last; also if last is no power of 2.
std::vector<int> powers(int last) {
  std::vector<int> v;
  for (std::int64_t i = 1; i < last; i *= 2) v.push_back(int(i));
  v.push_back(last);
  return v;
}

// The pairs P x t of the rows, first the least P t.
std::vector<std::array<int, 2>> pairs(int pmax, int tmax) {
  std::vector<std::array<int, 2>> v;
  for (int p : powers(pmax))
    for (int t : powers(tmax)) v.push_back({p, t});
  const auto cores = [](const std::array<int, 2>& a) { return std::int64_t{a[0]} * a[1]; };
  std::stable_sort(v.begin(), v.end(), [&](const auto& a, const auto& b) { return cores(a) < cores(b); });
  return v;
}

// First part of a row: the run (model false) or the model.
void print_times(const Record& r, bool model, int procs, int threads, double build, double factor, double solve) {
  std::printf("{\"case\":\"%s\",\"N\":%d,\"k\":%g,\"eps\":%g,\"model\":%d,\"P\":%d,\"t\":%d,", r.problem.name.c_str(),
              r.kernel->size(), r.problem.k, r.context().opt.eps, model, procs, threads);
  std::printf("\"t_build\":%.4f,\"t_factor\":%.4f,\"t_solve\":%.5f,", build, factor, solve);
}

void print_run(const Record& r, const PerPhase& rate) {
  const Stats& q = r.context().st;
  print_times(r, false, 1, 1, r.t_build, q.t_factor, r.t_solve);
  std::printf("\"n_root\":%d,\"MB_factor\":%.1f,\"gflops\":%.2f,\"c1\":%.0f}\n", q.root_size,
              q.b_factor / 1e6, rate[kProduct] / 1e9, rate[kProduct] / rate[kPivot]);
}

// one: the model for P = 1, t = 1.
void print_model(const Record& r, int procs, int threads, const Stages& s, const Stages& one) {
  const auto& [build, lu, solve] = s;
  print_times(r, true, procs, threads, build.time, lu.time, solve.time);
  std::printf("\"speedup_build\":%.2f,\"speedup_factor\":%.2f,\"speedup_solve\":%.2f,", one[0].time / build.time,
              one[1].time / lu.time, one[2].time / solve.time);
  std::printf("\"MB_msg_build\":%.2f,\"MB_msg_factor\":%.2f,\"MB_msg_solve\":%.3f,", build.bytes / 1e6, lu.bytes / 1e6,
              solve.bytes / 1e6);
  std::printf("\"msgs_build\":%.0f,\"msgs_factor\":%.0f,\"msgs_solve\":%.0f}\n", build.messages, lu.messages,
              solve.messages);
}

void help() {
  std::printf("ph2_replay: build, LU and solve with P = 1, t = 1, then model times for P processes with t threads\n");
  args::print_options(kOptions);
  std::printf(
      "1 JSON line for the run (model 0), then 1 line for each pair P x t (model 1), first the least P t.\n"
      "keys: as ph2_run (nrhs 1), and\n"
      "  speedup_*      time of the model for P = 1, t = 1 / time of the model\n"
      "  gflops         rate of the products in the LU (1e9/s)\n"
      "  c1             time of step K1 at this rate, in flops / n^3\n");
}

int run(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "help") {
    help();
    return 0;
  }
  const args::Values v = args::parse(argc, argv, kOptions);
  const auto real = [&](const char* name) { return args::number(name, v.at(name), 0.0); };
  const auto count = [&](const char* name) { return args::number<int>(name, v.at(name), 1); };
  const Problem problem{v.at("case"), count("n"), real("k")};
  const double entry = real("entry");
  Machine m{{}, real("alpha"), real("beta"), 1};
  const auto rows = pairs(count("pmax"), count("threads"));

  Record r = record(problem, args::solver_options(v));
  m.rate = fit(r);
  print_run(r, m.rate);
  if (entry > 0) m.rate[kSample] = m.rate[kBlock] = 1 / entry;
  const Stages one = replay(r, 1, m);
  for (const auto& [procs, threads] : rows) {
    if (procs > r.context().tree.count(r.context().tree.depth)) continue;  // a process without a leaf
    m.threads = threads;
    print_model(r, procs, threads, replay(r, procs, m), one);
  }
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  int level, code = 2;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &level);
  try {
    code = run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ph2_replay: %s (ph2_replay help: options)\n", e.what());
  }
  MPI_Finalize();
  return code;
}
