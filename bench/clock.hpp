// Clocks of P processes with t threads that do given tasks and send given messages.  (tab:replaycost)
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <vector>

#include "dense.hpp"

namespace bench {

// Phases of the solver with their unit of work.
enum Phase {
  kSample,   // build: entries of the samples
  kId,       //   n m k of the row IDs
  kBlock,    //   entries of coupling and near blocks
  kRecomp,   //   flops
  kProduct,  // LU: flops of K0, K2, K3
  kPivot,    //   n^3 of K1
  kLevel,    //   entries of the parent blocks
  kRoot,     //   flops of the root
  kSolve,    // solve: flops
  kPhases
};
using PerPhase = std::array<double, kPhases>;

struct Machine {
  PerPhase rate{};                    // work per second of 1 thread
  double latency = 0, byte_time = 0;  // s for each message, s for each byte
  int threads = 1;
};

struct Result {
  double time = 0, bytes = 0, messages = 0;
  PerPhase work{};
};

// A step of the solver is a set of tasks, then run(), or a set of items, then deliver().
class Clock {
 public:
  Clock(int procs, const Machine& m) : m_(m), t_(procs), sum_(procs), chain_(procs) {}

  // chain: the part of the task that the threads cannot share.
  void work(int p, Phase f, double amount, double chain = 1) {
    const double s = amount / m_.rate[f];
    total_.work[f] += amount;
    sum_[p] += s;
    chain_[p] = std::max(chain_[p], s * chain);
  }
  void product(int p, double flops) {
    constexpr double tile = 8e6;  // flops: a product is not split below this
    work(p, kProduct, flops, std::min(1.0, tile / flops));
  }
  // List-schedule bound for the tasks of each process.  (eq:wave)
  void run() {
    for (std::size_t p = 0; p < t_.size(); p++) {
      t_[p] += std::max(chain_[p], sum_[p] / m_.threads + chain_[p] * (1 - 1.0 / m_.threads) * 0.5);
      sum_[p] = chain_[p] = 0;
    }
  }

  // Item of a message, as in ph2::Exchange::add: equal items travel 1 time.
  void send(std::uint64_t item, int from, int to, double words) {
    if (from != to) items_.push_back({from, to, item, words});
  }
  // As ph2::Exchange::run: 1 message for each pair of processes, with 1 more word for each item.
  void deliver() {
    std::sort(items_.begin(), items_.end());
    items_.erase(std::unique(items_.begin(), items_.end()), items_.end());
    std::vector<double> out(t_.size()), in(t_.size()), last(t_.size());
    std::vector<std::array<int, 2>> pairs;
    for (std::size_t a = 0; a < items_.size();) {
      const int from = std::get<0>(items_[a]), to = std::get<1>(items_[a]);
      double bytes = 0;
      for (; a < items_.size() && std::get<0>(items_[a]) == from && std::get<1>(items_[a]) == to; a++)
        bytes += sizeof(ph2::cplx) * (1 + std::get<3>(items_[a]));
      out[from] += m_.latency + bytes * m_.byte_time;
      in[to] += m_.latency + bytes * m_.byte_time;
      total_.bytes += bytes, total_.messages++;
      pairs.push_back({from, to});
    }
    for (const auto& [from, to] : pairs) last[to] = std::max(last[to], t_[from] + out[from]);
    for (std::size_t p = 0; p < t_.size(); p++) t_[p] = std::max(t_[p] + std::max(out[p], in[p]), last[p]);
    items_.clear();
  }

  void broadcast(double words) {
    if (t_.size() == 1) return;
    to_all(sizeof(ph2::cplx) * words);
    total_.bytes += sizeof(ph2::cplx) * words, total_.messages++;
  }
  // Sum or maximum over all processes; as to_all not in the counters of the solver.
  void reduce(double bytes) { to_all(bytes), to_all(bytes); }
  // From 1 process to all, or back.  Tree; a long block goes as parts through a ring, each byte 2 times.
  void to_all(double bytes) {
    const double depth = std::ceil(std::log2(double(t_.size())));
    const double end = *std::max_element(t_.begin(), t_.end()) + depth * m_.latency +
                       std::min(depth, 2.0) * bytes * m_.byte_time;
    std::fill(t_.begin(), t_.end(), end);
  }

  Result result() const {
    Result r = total_;
    r.time = *std::max_element(t_.begin(), t_.end());
    return r;
  }

 private:
  const Machine& m_;
  std::vector<double> t_, sum_, chain_;  // clock; time of all tasks and longest chain of the step
  std::vector<std::tuple<int, int, std::uint64_t, double>> items_;  // from, to, key, words
  Result total_;
};

}  // namespace bench
