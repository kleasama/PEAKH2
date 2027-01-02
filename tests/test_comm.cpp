// Ownership map (any process count, 1 process is sufficient) and the block exchange.
#include <omp.h>

#include <algorithm>
#include <climits>
#include <map>
#include <numeric>
#include <set>

#include "check.hpp"
#include "comm.hpp"
#include "kernel_point.hpp"

using namespace ph2;

namespace {
struct Setup {
  Tree t;
  Lists l;
  Setup(int n, int nleaf) {
    t = build_tree(ellipsoid(n, {1, 0.6, 0.2}).x, nleaf, 0.3);
    l = build_lists(t, 2);
  }
};
std::vector<double> weights(const Setup& s, int cut) {
  std::vector<double> w(1 << cut, 0.0);
  for (int x = s.t.first(s.t.depth); x < s.t.nodes(); x++)
    for (int y : s.l.near[x]) w[(x >> (s.t.depth - cut)) - (1 << cut)] += double(s.t.size(x)) * s.t.size(y);
  const double mean = std::accumulate(w.begin(), w.end(), 0.0) / double(w.size());
  for (double& v : w) v += mean;  // far field and LU
  return w;
}
// Smallest maximum weight of a cut of w into at most p contiguous runs (dynamic programme).
double bottleneck(const std::vector<double>& w, int p) {
  const int n = int(w.size());
  std::vector<double> best(n + 1, 1e300);
  best[0] = 0;
  for (int k = 0; k < p; k++) {
    auto next = best;
    for (int e = 1; e <= n; e++) {
      double s = 0;
      for (int b = e - 1; b >= 0; b--) s += w[b], next[e] = std::min(next[e], std::max(best[b], s));
    }
    best = next;
  }
  return best[n];
}
template <class T = double>
Matrix<T> stamp(int m, int n, int tag) {
  Matrix<T> a(m, n);
  for (std::int64_t i = 0; i < a.size(); i++) a.data()[i] = {T(tag), T(i)};
  return a;
}
template <class T>
bool same(const Matrix<T>& a, const Matrix<T>& b) {
  return a.rows() == b.rows() && a.cols() == b.cols() && std::equal(a.data(), a.data() + a.size(), b.data());
}
}  // namespace

TEST(partition_is_contiguous_and_optimal) {
  const Setup s(900, 8);
  for (int p : {1, 2, 3, 5, 7, 12, 16, 61}) {  // 61: some runs end early, 1 box for each later process
    const Owner o = build_owner(s.t, s.l, p);
    CHECK(o.cut_rank.front() == 0 && o.cut_rank.back() == p - 1);
    const auto w = weights(s, o.cut);
    std::vector<double> load(p, 0.0);
    for (std::size_t i = 0; i < w.size(); i++) {
      if (i) CHECK(o.cut_rank[i] - o.cut_rank[i - 1] == 0 || o.cut_rank[i] - o.cut_rank[i - 1] == 1);
      load[o.cut_rank[i]] += w[i];
    }
    CHECK_LE(*std::max_element(load.begin(), load.end()), bottleneck(w, p) * (1 + 1e-12));
  }
}

// With the near-field size alone as weight, the largest number of boxes is 1.5 times the mean.
TEST(no_process_has_many_more_boxes_than_the_mean) {
  const Setup s(16000, 20);
  for (int p : {16, 32, 64}) {
    const Owner o = build_owner(s.t, s.l, p);
    std::vector<int> boxes(p, 0);
    for (int r : o.cut_rank) boxes[r]++;
    CHECK_LE(*std::max_element(boxes.begin(), boxes.end()), 1.25 * double(o.cut_rank.size()) / p);
  }
}

TEST(owner_is_in_the_group_of_the_row_box) {
  const Setup s(900, 8);
  for (int p : {1, 3, 8, 13}) {
    const Owner o = build_owner(s.t, s.l, p);
    for (int x = 1; x < s.t.nodes(); x++) {
      std::set<int> below, used;  // processes of the leaves below x; owners of the blocks of row x
      const int d = s.t.depth - level_of(x), f = s.t.first(level_of(x));
      for (int y = x << d; y < (x + 1) << d; y++) below.insert(o.home(y));
      for (int y = f; y < 2 * f; y++) used.insert(o.own(x, y));
      CHECK(std::includes(below.begin(), below.end(), used.begin(), used.end()));
      if (f >= int(below.size())) CHECK(used == below);  // the group shares the blocks of a coarse row
      for (int r = 0; r < p; r++) CHECK(o.in_group(r, x) == (below.count(r) > 0));
    }
  }
}

TEST(more_processes_than_leaves) {
  const Setup s(30, 8);
  const Owner o = build_owner(s.t, s.l, 11);
  std::set<int> used;
  for (int x = s.t.first(s.t.depth); x < s.t.nodes(); x++) used.insert(o.home(x));
  CHECK(int(used.size()) == s.t.count(s.t.depth) && *used.rbegin() < 11);
}

TEST(keys_are_unique) {
  std::set<std::uint64_t> k;
  const std::vector<int> v = {0, 1, 2, 1 << 14, (1 << 29) - 1};
  for (int i = int(Kind::Near); i <= int(Kind::Aux); i++)
    for (int x : v)
      for (int y : v) {
        const std::uint64_t q = key(Kind(i), x, y);
        CHECK(kind_of(q) == Kind(i) && x_of(q) == x && y_of(q) == y);
        k.insert(q);
      }
  CHECK(k.size() == (std::size_t(Kind::Aux) + 1) * v.size() * v.size());
}

TEST(a_missing_block_is_an_error_with_its_name) {
  const auto k = key(Kind::Near, 5, 7);
  BlockMap<double> m;
  m[k] = Mat(2, 3);
  at(m, k) = Mat(4, 3);
  CHECK(at(std::as_const(m), k).rows() == 4);
  const auto text = [&](Kind kind, int x, int y) -> std::string {
    try {
      at(m, key(kind, x, y));
    } catch (const std::logic_error& e) {
      return e.what();
    }
    return "";
  };
  CHECK(text(Kind::Aux, 5, 7) == "block Aux (5, 7) is missing");
  // The names come from the enum itself: a wrong order in the table of at() fails.
#define NAMED(k) {Kind::k, #k}
  const std::map<Kind, std::string> names = {
      NAMED(Near),  NAMED(Fill),  NAMED(Coup),  NAMED(GramR), NAMED(GramC),
      NAMED(Tr),    NAMED(Us),    NAMED(Gs),    NAMED(Tc),    NAMED(Vs),
      NAMED(Hs),    NAMED(G),     NAMED(H),     NAMED(SkelR), NAMED(SkelC),
      NAMED(Chunk), NAMED(WorkR), NAMED(WorkC), NAMED(Vec),   NAMED(Aux)};
#undef NAMED
  CHECK(names.size() == std::size_t(Kind::Aux) + 1);
  for (const auto& [kind, name] : names) CHECK(text(kind, 7, 5) == "block " + name + " (7, 5) is missing");
  CHECK(m.size() == 1);
}

TEST(exchange_all_to_all_with_empty_blocks) {
  const int me = check::rank(), p = check::procs();
  // Block (s, d, i) from s to d.  The shapes include 0 x 0, 0 x n and m x 0.
  const auto shape = [](int s, int d, int i) { return std::pair((s + i) % 3, (d + 2 * i) % 4); };
  const auto id = [&](int s, int d, int i) { return key(Kind::Near, s * p + d, i); };
  BlockMap<double> mine, got;
  Exchange ex(MPI_COMM_WORLD);
  std::int64_t entries = 0;
  for (int twice = 0; twice < 2; twice++)  // repeated items are sent 1 time
    for (int q = 0; q < p * p * 12; q++) {
      const int e = me % 2 ? p * p * 12 - 1 - q : q;  // the order of the calls is free
      const int s = e / 12 / p, d = e / 12 % p, i = e % 12;
      ex.add(id(s, d, i), s, d);
      if (s != me || twice) continue;
      const auto [m, n] = shape(s, d, i);
      mine[id(s, d, i)] = stamp(m, n, 100 * s + d);
      if (d != me) entries += 1 + m * n;
    }
  CommStats st;
  const auto get = [&](std::uint64_t k) -> const Mat& { return mine.at(k); };
  ex.run(get, got, st);
  CHECK(int(got.size()) == 12 * (p - 1));  // no own copies
  for (int s = 0; s < p; s++)
    for (int i = 0; i < 12 && s != me; i++) {
      const auto [m, n] = shape(s, me, i);
      const auto it = got.find(id(s, me, i));
      CHECK(it != got.end() && same(it->second, stamp(m, n, 100 * s + me)));
    }
  CHECK(st.messages == p - 1 && st.bytes == 16 * entries && (st.seconds > 0) == (p > 1));
  // A source map that is moved into the call is empty after it.
  got.clear();
  const std::size_t held = mine.size();
  for (int s = 0; s < p; s++)
    for (int d = 0; d < p; d++) ex.add(id(s, d, 5), s, d);
  ex.run(std::move(mine), got, st);
  CHECK(held > 0 && (p == 1 || mine.empty()) && int(got.size()) == p - 1);
  for (int s = 0; s < p; s++) {
    const auto [m, n] = shape(s, me, 5);
    if (s != me) CHECK(same(got.at(id(s, me, 5)), stamp(m, n, 100 * s + me)));
  }
  st.messages -= p - 1;
  got.clear();
  ex.run(get, got, st);  // the item list is empty again
  CHECK(got.empty() && st.messages == p - 1);
}

TEST(exchange_with_local_item_lists_and_large_messages) {
  // Ring: each process knows only its own 2 items.  2.3 MB: above the eager limit of MPI.
  const int me = check::rank(), p = check::procs(), next = (me + 1) % p, prev = (me + p - 1) % p;
  const Mat big = stamp(400, 360, me);
  BlockMap<double> got;
  CommStats st;
  Exchange ex(MPI_COMM_WORLD);
  ex.add(key(Kind::Fill, me), me, next);
  ex.add(key(Kind::Fill, prev), prev, me);
  ex.run([&](std::uint64_t) -> const Mat& { return big; }, got, st);
  CHECK(got.size() == (p > 1 ? 1u : 0u));
  if (p > 1) CHECK(same(got[key(Kind::Fill, prev)], stamp(400, 360, prev)));
}

// Many blocks for each pair of processes, below, at and above the size that travels alone (4096 entries).  The 2 sides
// add the items in another order.  A fast process is in the next exchange while the others receive.
TEST_BOTH(exchanges_in_turn_with_small_and_large_blocks) {
  const int me = check::rank(), p = check::procs(), blocks = 40;
  const std::vector<std::pair<int, int>> shapes = {{0, 0}, {64, 64}, {1, 1}, {65, 63}, {17, 241}, {0, 5000}, {4096, 1}};
  const auto block = [&](int turn, int s, int i) {
    const auto [m, n] = shapes[(turn + s + i) % shapes.size()];
    return stamp<T>(m, n, 100 * (3 * s + turn) + i);
  };
  CommStats st;
  std::int64_t entries = 0;
  for (int turn = 0; turn < 3; turn++) {
    std::vector<Matrix<T>> mine;
    for (int i = 0; i < blocks; i++) entries += (p - 1) * (1 + mine.emplace_back(block(turn, me, i)).size());
    Exchange ex(MPI_COMM_WORLD);
    for (int j = 0; j < blocks * p * p; j++) {
      const int q = me % 2 ? j : blocks * p * p - 1 - j;
      ex.add(key(Kind::G, q / p / p, q % p), q % p, q / p % p);
    }
    BlockMap<T> got;
    ex.run([&](std::uint64_t k) -> const Matrix<T>& { return mine[x_of(k)]; }, got, st);
    CHECK(int(got.size()) == blocks * (p - 1));
    for (const auto& [k, m] : got) CHECK(same(m, block(turn, y_of(k), x_of(k))));
  }
  CHECK(st.messages == 3 * (p - 1) && st.bytes == 2 * std::int64_t(sizeof(T)) * entries);
}

// Block i goes from s to s + i.  Each process sends its own block i and gets another block i in the same map.  A send
// reads the blocks above 4096 entries until its end.
TEST(exchange_in_one_map_keeps_the_sources) {
  const int me = check::rank(), p = check::procs();
  const auto block = [](int s, int i) { return stamp(100 * (s + 1), 10 * (i + 1), 100 * s + i); };
  BlockMap<double> m;
  Exchange ex(MPI_COMM_WORLD);
  for (int i = 0; i < 8; i++) {
    m[key(Kind::Vec, i)] = block(me, i);
    for (int s = 0; s < p; s++) ex.add(key(Kind::Vec, i), s, (s + i) % p);
  }
  CommStats st;
  ex.run(m, m, st);
  for (int i = 0; i < 8; i++) CHECK(same(at(m, key(Kind::Vec, i)), block((me + 8 * p - i) % p, i)));
}

// The top panels of the LU go to most of the processes: copies would be the largest part of its memory.
TEST(a_block_for_all_processes_is_not_copied) {
  const int me = check::rank(), p = check::procs();
  const Mat b = me ? Mat() : stamp(500, 100, 7);
  BlockMap<double> got;
  CommStats st;
  Exchange ex(MPI_COMM_WORLD);
  for (int d = 0; d < p; d++) ex.add(key(Kind::G, 1), 0, d);
  const auto base = mem::current();
  mem::reset_peak();
  ex.run([&](std::uint64_t) -> const Mat& { return b; }, got, st);
  if (me == 0) CHECK_LE(double(mem::peak() - base) / 16, p);  // the headers
  else CHECK(same(got[key(Kind::G, 1)], stamp(500, 100, 7)));
}

// A spent map, as the weight terms of the recompression: the small sources are free before the receive, so the peak has
// 2 copies in place of 3.  The large sources stay until they are sent: a new block could take their place.
TEST(a_spent_map_keeps_only_its_large_blocks_for_the_send) {
  const int me = check::rank(), p = check::procs(), next = (me + 1) % p, prev = (me + p - 1) % p;
  const auto block = [](int s, int i) { return i < 100 ? stamp(10, 100, 200 * s + i) : stamp(50, 100, 200 * s + i); };
  BlockMap<double> mine, got;
  Exchange ex(MPI_COMM_WORLD);
  for (int i = 0; i < 120; i++) {
    mine[key(Kind::Aux, me, i)] = block(me, i);
    ex.add(key(Kind::Aux, me, i), me, next);
    ex.add(key(Kind::Aux, prev, i), prev, me);
  }
  CommStats st;
  const auto base = mem::current();
  mem::reset_peak();
  ex.run(std::move(mine), got, st);
  CHECK_LE(double(mem::peak() - base) / 16, 2.1 * 100 * 1000 + 20 * 5000);
  CHECK(mine.empty());
  for (int i = 0; i < 120 && p > 1; i++) CHECK(same(at(got, key(Kind::Aux, prev, i)), block(prev, i)));
}

// All phase times are sums over many scopes.
TEST(a_timer_adds_the_time_of_each_scope) {
  const double begin = omp_get_wtime();
  double sum = 1;
  for (int scope = 0; scope < 2; scope++) {
    const Timer timer{sum};
    while (omp_get_wtime() - timer.start < 1e-3) {}
  }
  CHECK_LE(1 + 1.999e-3, sum);
  CHECK_LE(sum, 1 + 1e-9 + (omp_get_wtime() - begin));
}

// Each of t threads adds n scopes of 1 s: together n s, and no part is lost.
TEST(timers_of_parallel_tasks_add_up_to_the_time_of_the_step) {
  const int n = 100000;
  const double begin = omp_get_wtime();
  double sum = 0;
#pragma omp parallel num_threads(4)
  for (int i = 0; i < n; i++) Timer{sum, omp_get_wtime() - 1};
  CHECK_LE(n - 1e-3, sum);
  CHECK_LE(sum, n + 1e-3 + (omp_get_wtime() - begin));
}

TEST(exchange_rejects_a_message_above_the_count_limit) {
  if (check::procs() == 1 || check::rank() != 0) return;
  const Mat b(4095, 1);  // with its header 2^12 entries of the packed part
  Exchange ex(MPI_COMM_WORLD);
  for (int i = 0; i < 1 << 19; i++) ex.add(key(Kind::Near, i), 0, 1);
  BlockMap<double> got;
  CommStats st;
  CHECK_THROWS(ex.run([&](std::uint64_t) -> const Mat& { return b; }, got, st), std::runtime_error);
  CHECK(st.messages == 0);
}

// The 2 item lists have different lengths: an error, not data at a wrong place.
TEST(exchange_rejects_a_message_with_other_blocks) {
  const int me = check::rank();
  if (check::procs() == 1 || me > 1) return;
  const std::vector<Mat> blocks = {Mat(3, 0), stamp(3, 1, 2), stamp(3, 2, 2)};
  const auto error = [&](const std::vector<int>& sent, const std::vector<int>& expected) -> std::string {
    Exchange ex(MPI_COMM_WORLD);
    for (int i : me ? expected : sent) ex.add(key(Kind::Near, i), 0, 1);
    BlockMap<double> got;
    CommStats st;
    try {
      ex.run([&](std::uint64_t k) -> const Mat& { return blocks[x_of(k)]; }, got, st);
    } catch (const std::runtime_error& e) {
      return e.what();
    }
    return "";
  };
  const std::string text = me ? "Exchange: process 0 sent other blocks than expected" : "";
  CHECK(error({1, 2}, {1}) == text);
  CHECK(error({1, 2}, {0, 1, 2}) == text);
  CHECK(error({0}, {0, 1, 2}) == text);  // the message is shorter than the headers
  CHECK(error({0, 1, 2}, {0, 1, 2}) == "");
}

TEST(an_error_before_the_exchange_sends_nothing) {
  const int me = check::rank();
  if (check::procs() < 3) return;
  MPI_Comm c;
  MPI_Comm_dup(MPI_COMM_WORLD, &c);
  if (me == 0) {
    const Mat m = stamp(4, 4, 0);
    Exchange ex(c);
    ex.add(key(Kind::Near, 1), 0, 1);
    ex.add(key(Kind::Near, 2), 0, 2);
    BlockMap<double> got;
    CommStats st;
    const auto get = [&](std::uint64_t k) -> const Mat& {
      if (k == key(Kind::Near, 2)) throw std::runtime_error("block is missing");
      return m;
    };
    CHECK_THROWS(ex.run(get, got, st), std::runtime_error);
    CHECK(st.messages == 0 && st.bytes == 0);
    MPI_Send(nullptr, 0, MPI_INT, 1, 5, c);
  } else if (me == 1) {
    MPI_Recv(nullptr, 0, MPI_INT, 0, 5, c, MPI_STATUS_IGNORE);
    int open = 0;  // a message to process 1 would be here before the empty one
    MPI_Iprobe(0, MPI_ANY_TAG, c, &open, MPI_STATUS_IGNORE);
    CHECK(!open);
  }
  MPI_Comm_free(&c);
}

TEST_BOTH(integers_survive_the_block_format) {
  const std::vector<int> v = {0, -1, 7, (1 << 24) + 1, INT_MAX, INT_MIN};
  CHECK(unpack_ints(pack_ints<T>(v)) == v && unpack_ints(pack_ints<T>({})).empty());
}

TEST(share_max_collects_the_entries_of_all_processes) {
  const int me = check::rank(), p = check::procs();
  std::vector<int> v(p + 1, -1);
  v[me] = 10 * me;
  share_max(MPI_COMM_WORLD, v);
  for (int i = 0; i < p; i++) CHECK(v[i] == 10 * i);
  CHECK(v[p] == -1);
}

TEST(a_value_that_differs_on_1_process) {
  const int me = check::rank(), p = check::procs();
  CHECK(equal_on_all(MPI_COMM_WORLD, 7) && equal_on_all(MPI_COMM_WORLD, 0) && equal_on_all(MPI_COMM_WORLD, ~0ull));
  for (int odd : {0, p - 1})
    for (std::uint64_t v : {6, 8}) CHECK(equal_on_all(MPI_COMM_WORLD, me == odd ? v : 7) == (p == 1));
}

TEST_BOTH(share_sum_and_share_from_in_small_chunks) {
  const int me = check::rank(), p = check::procs();
  for (std::int64_t chunk : {1, 5, 35, 36, 1 << 28})
    for (const auto& [m, n] : {std::pair(7, 5), {0, 3}}) {
      Matrix<T> a = stamp<T>(m, n, me + 1), b = me == p - 1 ? stamp<T>(m, n, 9) : Matrix<T>(m, n);
      share_sum(MPI_COMM_WORLD, a, chunk);
      for (std::int64_t i = 0; i < a.size(); i++) CHECK(a.data()[i] == std::complex<T>(T(p * (p + 1) / 2), T(p * i)));
      share_from(MPI_COMM_WORLD, p - 1, b, chunk);
      CHECK(same(b, stamp<T>(m, n, 9)));
      std::vector<double> v(std::size_t(m * n), me), last(v.size(), p - 1);
      share_from(MPI_COMM_WORLD, p - 1, v, chunk);
      CHECK(v == last);
    }
}
