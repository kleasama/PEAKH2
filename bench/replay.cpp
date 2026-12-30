// Scaling model: build and factor on 1 process with a trace, then replay the waves for many processes.
// Every task and message gets a cost; the wave clocks follow the real message graph.
// The run with 1 thread gives 1 rate for each phase and the time of tree and lists, which each process builds.
// Not in the model: memory bandwidth, network load.  (sec:replay, tab:replaycost)
#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>

#include "args.hpp"
#include "cases.hpp"
#include "solver.hpp"

using namespace ph2;

namespace {
const std::vector<args::Option> kOptions = {
    {"case", "ellipsoid", "a case of ph2_run with the default weight and distance"},
    {"n", "64000", "size of the case, as in ph2_run"},
    {"k", "1", "wave number (1/m)"},
    {"pmax", "256", "largest number of processes; the model takes 1, 2, 4, ..."},
    {"threads", "1", "threads of 1 process"},
    {"alpha", "2e-6", "time of a message without data (s)"},
    {"beta", "1e-10", "time of 1 byte (s)"},
    {"entry", "0", "> 0: time of 1 matrix entry (s); 0: the measured time"},
};

// Phases with their unit of work.
enum Phase {
  kSample,   // build: entries of the samples
  kId,       //   n m k of the row IDs
  kBlock,    //   entries of coupling and near blocks
  kRecomp,   //   flops
  kProduct,  // LU: flops of K0, K2, K3
  kPivot,    //   n^3 of K1
  kLevel,    //   entries of the parent blocks
  kPhases
};
using PerPhase = std::array<double, kPhases>;

struct Machine {
  PerPhase rate;               // work per second of 1 thread
  double root = 1;             // flop/s of the root LU
  double alpha = 0, beta = 0;  // s per message, s per byte
  double tile = 8e6;           // flops of a tile: a product is not split below this
  int threads = 1;
};

// Clock of each process.  A wave: local work (list-schedule bound), then messages.  big: the longest chain of a
// task, which is a part `chain` of its work, because the threads split a large box.  (eq:wave)
struct Clock {
  const Machine& m;
  std::vector<double> t, sum, big;
  std::map<std::pair<int, int>, double> msg;
  PerPhase total{};  // work
  double bytes = 0, count = 0;
  Clock(int p, const Machine& mm) : m(mm), t(p), sum(p), big(p) {}
  void work(int p, double amount, Phase f, double chain = 1) {
    const double s = amount / m.rate[f];
    total[f] += amount;
    sum[p] += s;
    big[p] = std::max(big[p], s * chain);
  }
  void product(int p, double flops) { work(p, flops, kProduct, std::min(1.0, m.tile / flops)); }
  void send(int a, int b, double by) {
    if (a != b) msg[{a, b}] += by;
  }
  void run() {
    for (std::size_t p = 0; p < t.size(); p++) {
      t[p] += std::max(big[p], sum[p] / m.threads + big[p] * (1 - 1.0 / m.threads) * 0.5);
      sum[p] = big[p] = 0;
    }
  }
  void deliver() {
    std::vector<double> snd(t.size()), rcv(t.size()), at(t.size());
    for (const auto& [e, b] : msg) {
      snd[e.first] += m.alpha + b * m.beta;
      rcv[e.second] += m.alpha + b * m.beta;
      bytes += b;
      count++;
    }
    for (const auto& [e, b] : msg) at[e.second] = std::max(at[e.second], t[e.first] + snd[e.first]);
    for (std::size_t p = 0; p < t.size(); p++) t[p] = std::max(t[p] + std::max(snd[p], rcv[p]), at[p]);
    msg.clear();
  }
  void barrier(double by) {
    const double c = *std::max_element(t.begin(), t.end()) +
                     2 * std::ceil(std::log2(double(t.size()))) * (m.alpha + by * m.beta);
    if (t.size() > 1) std::fill(t.begin(), t.end(), c);
  }
};

double root_time(double n, int p, const Machine& m, double nb) {
  if (n == 0) return 0;
  const double lg = std::ceil(std::log2(double(p))), r = m.root * m.threads;
  return 8.0 / 3 * n * n * n / (r * p) + (p > 1 ? 4 * n * n * nb / r : 0) + n / nb * lg * m.alpha +
         8 * n * n * lg * m.beta;
}

struct Result {
  double time, bytes, messages;
  PerPhase total;
};
// LU: the waves of fig:round.
Result replay(const Context& c, const Rss& f, int p, const Machine& m) {
  const Tree& t = c.tree;
  const Lists& ls = c.lists;
  const Owner o = build_owner(t, ls, p);
  Clock w(p, m);
  std::vector<int> n = f.active();
  const std::vector<int>& k = f.kept();
  std::unordered_map<std::uint64_t, char> fill;
  const double z = sizeof(cplx);
  std::map<int, std::vector<std::array<int, 3>>> upd;  // per pivot box
  for (const auto& u : f.trace()) upd[u[0]].push_back(u);
  for (int l = t.depth; l >= ls.top; l--) {
    for (const auto& boxes : colour_level(t, ls, l)) {
      for (int b : boxes)
        for (int x : ls.ring[b])
          for (bool row : {true, false}) {
            if (!fill.count(row ? key(Kind::Fill, b, x) : key(Kind::Fill, x, b))) continue;
            const int a = row ? o.own(b, x) : o.own(x, b);
            w.product(a, 8.0 * n[b] * n[b] * n[x]);
            w.send(a, o.home(b), z * n[b] * (n[b] + 1) / 2);
          }
      w.run();
      w.deliver();
      for (int b : boxes) {
        const double nb = n[b];
        // Measured chain of 1 box (row and column basis in parallel; QR and eigenvalues are serial).
        w.work(o.home(b), nb * nb * nb, kPivot, std::min(0.6, 0.2 + 37.0 / nb));
      }
      w.run();
      for (int b : boxes) {
        const double nb = n[b], kb = k[b], r = nb - kb;
        std::map<std::pair<int, int>, bool> to;  // (process, side) needs the full record
        for (int y : ls.near[b])
          if (y != b) to[{o.own(b, y), 0}] = true, to[{o.own(y, b), 1}] = true;
        for (int x : ls.ring[b]) to.insert({{o.own(b, x), 0}, false}), to.insert({{o.own(x, b), 1}, false});
        for (const auto& [e, full] : to) w.send(o.home(b), e.first, z * (nb * kb + (full ? r * nb + kb * r : 0)));
      }
      w.deliver();
      for (int b : boxes) {
        const double nb = n[b], kb = k[b], r = nb - kb;
        for (int y : ls.near[b])
          if (y != b)
            for (int a : {o.own(b, y), o.own(y, b)}) w.product(a, 8 * n[y] * (nb * nb + kb * r));
        for (int x : ls.ring[b])
          for (bool row : {true, false})
            if (fill.count(row ? key(Kind::Fill, b, x) : key(Kind::Fill, x, b)))
              w.product(row ? o.own(b, x) : o.own(x, b), 8.0 * nb * kb * n[x]);
      }
      w.run();
      for (int b : boxes) {
        const double r = n[b] - k[b];
        for (int y : ls.near[b]) {
          if (y == b) continue;
          std::vector<int> gh, gg;
          for (int x : ls.near[b])
            if (x != b) gh.push_back(o.own(x, y)), gg.push_back(o.own(y, x));
          for (auto* v : {&gh, &gg}) {
            std::sort(v->begin(), v->end());
            v->erase(std::unique(v->begin(), v->end()), v->end());
          }
          for (int q : gh) w.send(o.own(b, y), q, z * r * n[y]);
          for (int q : gg) w.send(o.own(y, b), q, z * r * n[y]);
        }
      }
      w.deliver();
      for (int b : boxes)
        for (const auto& u : upd[b]) {
          w.product(o.own(u[1], u[2]), 8.0 * n[u[1]] * n[u[2]] * (n[b] - k[b]));
          if (!ls.is_near(u[1], u[2])) fill[key(Kind::Fill, u[1], u[2])] = 1;
        }
      w.run();
      // From here the box has its skeleton size.
      for (int b : boxes) n[b] = k[b];
    }
    w.barrier(4.0 * t.nodes());
    std::unordered_map<std::uint64_t, char> up;
    for (int x = t.first(l) / 2; l > ls.top && x < t.first(l); x++)
      for (const auto* v : {&ls.near[x], &ls.ring[x]})
        for (int y : *v) {
          bool any = false;
          for (int a : {2 * x, 2 * x + 1})
            for (int b : {2 * y, 2 * y + 1}) {
              const bool have = ls.is_near(a, b) || fill.count(key(Kind::Fill, a, b));
              any = any || have;
              if (have || !ls.is_near(a, b)) w.send(o.own(a, b), o.own(x, y), have ? z * k[a] * k[b] : 0);
            }
          if (any && v == &ls.ring[x]) up[key(Kind::Fill, x, y)] = 1;
          if (any) w.work(o.own(x, y), double(k[2 * x] + k[2 * x + 1]) * (k[2 * y] + k[2 * y + 1]), kLevel);
        }
    w.deliver();
    w.run();
    fill.swap(up);
  }
  const double root = root_time(c.st.root_size, p, m, c.opt.root_tile);
  return {*std::max_element(w.t.begin(), w.t.end()) + root, w.bytes, w.count, w.total};
}

// Build: per level samples (tiles go round the group) and ID at home; couplings, recompression, near blocks.
// m = f max(2 n, n + 64) columns for n candidates; f fits the entries of the run.
Result replay_build(const Context& c, const H2& h, int p, const Machine& m, double f) {
  const Tree& t = c.tree;
  const Lists& ls = c.lists;
  const Owner o = build_owner(t, ls, p);
  Clock w(p, m);
  const double z = sizeof(cplx);
  const auto rank = [&](int s, int x) { return double((s ? h.sv : h.su)[x].size()); };
  for (int l = t.depth; l >= ls.top; l--) {
    for (int pass : {0, 1}) {
      for (int x = t.first(l); x < 2 * t.first(l); x++)
        for (int s : {0, 1}) {
          const double n = l == t.depth ? t.size(x) : rank(s, 2 * x) + rank(s, 2 * x + 1);
          const double cols = f * std::max(2 * n, n + 64);
          const auto [a, b] = o.group(x);
          if (pass) w.work(o.home(x), n * cols * rank(s, x), kId);
          for (int i = 0; !pass && i * 64 < cols; i++) {
            const double e = n * std::min(64.0, cols - i * 64);
            w.work(a + i % (b - a + 1), e, kSample);
            w.send(a + i % (b - a + 1), o.home(x), z * e);
          }
        }
      w.run();
      w.deliver();
    }
    w.barrier(4.0 * t.count(l));
  }
  for (int l = ls.top; l <= t.depth; l++)
    for (int x = t.first(l); x < 2 * t.first(l); x++)
      for (int y : ls.far[x]) w.work(o.own(x, y), rank(0, x) * rank(1, y), kBlock);
  w.run();
  for (int l = ls.top; l <= t.depth; l++) {
    for (int x = t.first(l); x < 2 * t.first(l); x++)
      for (int y : ls.far[x]) {
        const double a = rank(0, x), b = rank(1, y);
        const int q = o.own(x, y);
        w.work(q, 8 * a * b * (a + b), kRecomp);
        w.send(o.home(x), q, z * a * a / 2);
        w.send(o.home(y), q, z * b * b / 2);
      }
    w.deliver();
    w.run();
    for (int x = t.first(l); x < 2 * t.first(l); x++)
      for (int y : ls.far[x]) {
        w.send(o.own(x, y), o.home(x), z * rank(0, x) * rank(0, x) / 2);
        w.send(o.own(x, y), o.home(y), z * rank(1, y) * rank(1, y) / 2);
      }
    w.deliver();
    for (int x = t.first(l); x < 2 * t.first(l); x++)
      for (int s : {0, 1}) w.work(o.home(x), 100 * std::pow(rank(s, x), 3), kRecomp);  // QR, eigenvalues, products
    w.run();
  }
  for (int x = t.first(t.depth); x < t.nodes(); x++)
    for (int y : ls.near[x]) w.work(o.own(x, y), double(t.size(x)) * t.size(y), kBlock);
  w.run();
  return {*std::max_element(w.t.begin(), w.t.end()), w.bytes, w.count, w.total};
}

int run(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "help") {
    std::printf("ph2_replay: build and factor on 1 process, then model times for more processes\n");
    args::print_options(kOptions);
    return 0;
  }
  const args::Values v = args::parse(argc, argv, kOptions);
  const auto real = [&](const char* name) { return args::number(name, v.at(name), 0.0); };
  const auto count = [&](const char* name) { return args::number<int>(name, v.at(name), 1); };
  const double k = real("k"), entry = real("entry"), alpha = real("alpha"), beta = real("beta");
  const int pmax = count("pmax"), threads = count("threads");
  const std::unique_ptr<Kernel> kernel = bench::make_kernel({v.at("case"), count("n"), k});
  Options o = args::solver_options(v);
  o.trace = true;
  omp_set_num_threads(1);  // the rates are for 1 thread
  Solver s(*kernel, o, MPI_COMM_SELF);  // the model needs the full trace on 1 process
  const double t0 = MPI_Wtime();
  s.build();
  const double tb = MPI_Wtime() - t0;
  s.factor();
  const Context& c = s.context();
  const Stats& q = c.st;
  Machine m;
  m.rate.fill(1);  // the first replay counts the work; then rate = work / measured time
  const PerPhase lu = replay(c, s.rss(), 1, m).total, build = replay_build(c, s.h2(), 1, m, 1).total;
  const auto rate = [](double work, double time) { return work > 0 ? work / time : 1; };
  const double f = build[kSample] > 0 ? (double(q.entries) - build[kBlock]) / build[kSample] : 1;
  m.rate[kSample] = rate(build[kSample] * f, q.t_sample);
  m.rate[kId] = rate(build[kId] * f, q.t_id);
  m.rate[kBlock] = rate(build[kBlock], q.t_coup + q.t_near);
  m.rate[kRecomp] = rate(build[kRecomp], q.t_recomp);
  if (entry > 0) m.rate[kSample] = m.rate[kBlock] = 1 / entry;
  m.rate[kProduct] = rate(lu[kProduct], q.t_gram + q.t_panel + q.t_update);
  m.rate[kPivot] = rate(lu[kPivot], q.t_pivot);
  m.rate[kLevel] = rate(lu[kLevel], q.t_level);
  m.root = 8.0 / 3 * std::pow(double(q.root_size), 3) / q.t_root;
  std::printf("{\"case\":\"%s\",\"N\":%d,\"k\":%g,\"eps\":%g,\"t_build\":%.3f,\"t_factor\":%.3f,", v.at("case").c_str(),
              kernel->size(), k, o.eps, tb, q.t_factor);
  std::printf("\"f_sample\":%.2f,\"gflops\":%.2f,\"c1\":%.0f,\"root\":%d,\"MB_factor\":%.0f,\"rows\":[", f,
              m.rate[kProduct] / 1e9, m.rate[kProduct] / m.rate[kPivot], q.root_size, q.b_factor / 1e6);
  m.alpha = alpha, m.beta = beta, m.threads = threads;
  bool first = true;
  for (int p = 1; p <= pmax && p <= c.tree.first(c.tree.depth); p *= 2) {
    const Result r = replay(c, s.rss(), p, m);
    Result g = replay_build(c, s.h2(), p, m, f);
    g.time += q.t_symbolic;
    std::printf("%s{\"P\":%d,\"t\":%d,\"build_s\":%.4f,\"factor_s\":%.4f,\"MB_build\":%.1f,\"MB_factor\":%.1f,"
                "\"messages\":%.0f}", first ? "" : ",", p, m.threads, g.time, r.time, g.bytes / 1e6, r.bytes / 1e6,
                g.messages + r.messages);
    first = false;
  }
  std::printf("]}\n");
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
