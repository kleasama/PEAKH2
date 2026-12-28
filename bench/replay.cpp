// Scaling model: factor on 1 process with a trace, then replay the colour rounds for many processes.
// Every task and message of Rss::eliminate gets a cost; the wave clocks follow the real message graph.
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

#include "solver.hpp"

using namespace ph2;

namespace {
struct Machine {
  double rate;               // flop/s of 1 thread, measured in this run
  double alpha, beta;        // s per message, s per byte
  double task = 1e-6;        // s per task
  int threads;
};

// Clock of each process.  A wave: local work (list-schedule bound), then messages.
struct Clock {
  const Machine& m;
  std::vector<double> t, sum, big, out, in;
  std::map<std::pair<int, int>, double> msg;
  double bytes = 0, count = 0;
  Clock(int p, const Machine& mm) : m(mm), t(p), sum(p), big(p) {}
  void work(int p, double flops) {
    const double s = flops / m.rate + m.task;
    sum[p] += s;
    big[p] = std::max(big[p], s);
  }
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
  const double lg = std::ceil(std::log2(double(p)));
  return 8.0 / 3 * n * n * n / (m.rate * m.threads * p) + 4 * n * n * nb / (m.rate * m.threads) +
         n / nb * lg * m.alpha + 8 * n * n * lg * m.beta;
}

double replay(const Context& c, const Rss& f, int p, const Machine& m, double* bytes, double* msgs) {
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
            w.work(a, 8.0 * n[b] * n[b] * n[x]);
            w.send(a, o.home(b), z * n[b] * (n[b] + 1) / 2);
          }
      w.run();
      w.deliver();
      for (int b : boxes) {
        const double nb = n[b], r = nb - k[b];
        w.work(o.home(b), 60 * nb * nb * nb + 8 * r * r * nb);  // 2 QR, 2 products with the Gram, LU, solves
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
            for (int a : {o.own(b, y), o.own(y, b)}) w.work(a, 8 * n[y] * (nb * nb + kb * r));
        for (int x : ls.ring[b])
          for (bool row : {true, false})
            if (fill.count(row ? key(Kind::Fill, b, x) : key(Kind::Fill, x, b)))
              w.work(row ? o.own(b, x) : o.own(x, b), 8.0 * nb * kb * n[x]);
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
          w.work(o.own(u[1], u[2]), 8.0 * n[u[1]] * n[u[2]] * (n[b] - k[b]));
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
        }
    w.deliver();
    fill.swap(up);
  }
  *bytes = w.bytes;
  *msgs = w.count;
  return *std::max_element(w.t.begin(), w.t.end()) + root_time(c.st.root_size, p, m, 96);
}
}  // namespace

int main(int argc, char** argv) {
  int lvl;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &lvl);
  std::map<std::string, double> a = {{"n", 64000}, {"k", 1}, {"eps", 1e-4}, {"eta", 2}, {"nleaf", 50}, {"threads", 1},
                                     {"alpha", 2e-6}, {"beta", 1e-10}, {"pmax", 256}};
  for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = std::atof(argv[i + 1]);
  PointKernel ker(ellipsoid(int(a["n"]), {1, 0.6, 0.35}), a["k"]);
  Options o;
  o.eps = a["eps"], o.eta = a["eta"], o.nleaf = int(a["nleaf"]), o.trace = true;
  Solver s(ker, o);
  s.build();
  s.factor();
  const Context& c = s.context();
  // Rate: total model flops of 1 process against the measured time with this thread count.
  Machine m{1e9, a["alpha"], a["beta"], 1e-6, omp_get_max_threads()};
  double by, ms;
  double lo = 1e8, hi = 1e12;
  for (int i = 0; i < 60; i++) {
    m.rate = std::sqrt(lo * hi);
    (replay(c, s.rss(), 1, m, &by, &ms) > c.st.t_factor ? lo : hi) = m.rate;
  }
  std::printf("{\"N\":%d,\"k\":%g,\"eps\":%g,\"t_factor\":%.3f,\"rate\":%.3e,\"threads_run\":%d,\"root\":%d,\"rows\":[", ker.size(),
              a["k"], o.eps, c.st.t_factor, m.rate, m.threads, c.st.root_size);
  m.threads = int(a["threads"]);
  bool first = true;
  for (int p = 1; p <= int(a["pmax"]) && p <= c.tree.first(c.tree.depth); p *= 2) {
    const double t = replay(c, s.rss(), p, m, &by, &ms);
    std::printf("%s{\"P\":%d,\"t\":%d,\"model_s\":%.4f,\"MB\":%.1f,\"messages\":%.0f}", first ? "" : ",", p, m.threads, t, by / 1e6, ms);
    first = false;
  }
  std::printf("]}\n");
  MPI_Finalize();
}
