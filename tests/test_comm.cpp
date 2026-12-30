// Ownership map (any process count, 1 process is sufficient) and the block exchange.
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
    TreeOptions o;
    o.nleaf = nleaf;
    t = build_tree(ellipsoid(n, {1, 0.6, 0.2}).x, o);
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
Mat stamp(int m, int n, int tag) {
  Mat a(m, n);
  for (std::int64_t i = 0; i < a.size(); i++) a.data()[i] = cplx(tag, double(i));
  return a;
}
bool same(const Mat& a, const Mat& b) {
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
  BlockMap m;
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
      NAMED(Hs),    NAMED(G),     NAMED(H),     NAMED(SkelU), NAMED(SkelV),
      NAMED(Chunk), NAMED(WorkU), NAMED(WorkV), NAMED(Vec),   NAMED(Aux)};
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
  BlockMap mine, got;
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
  BlockMap got;
  CommStats st;
  Exchange ex(MPI_COMM_WORLD);
  ex.add(key(Kind::Fill, me), me, next);
  ex.add(key(Kind::Fill, prev), prev, me);
  ex.run([&](std::uint64_t) -> const Mat& { return big; }, got, st);
  CHECK(got.size() == (p > 1 ? 1u : 0u));
  if (p > 1) CHECK(same(got[key(Kind::Fill, prev)], stamp(400, 360, prev)));
}

// Block i goes from s to s + i.  Each process sends its own block i and gets another block i in the same map.
TEST(exchange_in_one_map_packs_all_sources_first) {
  const int me = check::rank(), p = check::procs();
  const auto block = [](int s, int i) { return stamp(s + 1, i + 1, 100 * s + i); };
  BlockMap m;
  Exchange ex(MPI_COMM_WORLD);
  for (int i = 0; i < 8; i++) {
    m[key(Kind::Vec, i)] = block(me, i);
    for (int s = 0; s < p; s++) ex.add(key(Kind::Vec, i), s, (s + i) % p);
  }
  CommStats st;
  ex.run(m, m, st);
  for (int i = 0; i < 8; i++) CHECK(same(at(m, key(Kind::Vec, i)), block((me + 8 * p - i) % p, i)));
}

// All phase times are sums over many scopes.
TEST(a_timer_adds_the_time_of_each_scope) {
  const double begin = MPI_Wtime();
  double sum = 1;
  for (int scope = 0; scope < 2; scope++) {
    const Timer timer{sum};
    while (MPI_Wtime() - timer.start < 1e-3) {}
  }
  CHECK_LE(1 + 1.999e-3, sum);
  CHECK_LE(sum, 1 + 1e-9 + (MPI_Wtime() - begin));
}

TEST(exchange_rejects_a_message_above_the_count_limit) {
  if (check::procs() == 1 || check::rank() != 0) return;
  const Mat b(1024, 1024);
  Exchange ex(MPI_COMM_WORLD);
  for (int i = 0; i < 2048; i++) ex.add(key(Kind::Near, i), 0, 1);
  BlockMap got;
  CommStats st;
  CHECK_THROWS(ex.run([&](std::uint64_t) -> const Mat& { return b; }, got, st), std::runtime_error);
  CHECK(st.messages == 0);
}

// The item lists of the sender and of the receiver differ: an error, not data at a wrong place.
TEST(exchange_rejects_a_message_with_other_blocks) {
  const int me = check::rank();
  if (check::procs() == 1 || me > 1) return;
  const std::vector<Mat> blocks = {Mat(3, 0), stamp(3, 1, 2), stamp(3, 2, 2)};
  const auto error = [&](const std::vector<int>& sent, const std::vector<int>& expected) -> std::string {
    Exchange ex(MPI_COMM_WORLD);
    for (int i : me ? expected : sent) ex.add(key(Kind::Near, i), 0, 1);
    BlockMap got;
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
    BlockMap got;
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

TEST(integers_survive_the_block_format) {
  const std::vector<int> v = {0, -1, 7, INT_MAX, INT_MIN};
  CHECK(unpack_ints(pack_ints(v)) == v && unpack_ints(pack_ints({})).empty());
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

TEST(share_sum_and_share_from_in_small_chunks) {
  const int me = check::rank(), p = check::procs();
  for (std::int64_t chunk : {1, 5, 35, 36, 1 << 28})
    for (const auto& [m, n] : {std::pair(7, 5), {0, 3}}) {
      Mat a = stamp(m, n, me + 1), b = me == p - 1 ? stamp(m, n, 9) : Mat(m, n);
      share_sum(MPI_COMM_WORLD, a, chunk);
      for (std::int64_t i = 0; i < a.size(); i++) CHECK(a.data()[i] == cplx(p * (p + 1) / 2, double(p * i)));
      share_from(MPI_COMM_WORLD, p - 1, b, chunk);
      CHECK(same(b, stamp(m, n, 9)));
    }
}
