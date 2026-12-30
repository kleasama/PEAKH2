// Clocks of the scaling model against times by hand.
#include "../bench/clock.hpp"
#include "check.hpp"

using namespace bench;

namespace {
Machine machine(int threads) {
  Machine m;
  m.rate.fill(1e6), m.latency = 1, m.byte_time = 1.0 / 16, m.threads = threads;
  return m;
}
}  // namespace

// 8 processes: 3 latencies, and each of the 1600 bytes 2 times.
TEST(long_broadcast_costs_each_byte_2_times) {
  const Machine m = machine(1);
  Clock c(8, m);
  c.broadcast(100);
  CHECK_LE(std::abs(c.result().time - 203), 1e-9);
  CHECK(c.result().messages == 1 && c.result().bytes == 1600);
}

// 32 s of work in tiles of 8 s on 4 threads: 8 s + 3/8 of a tile.
TEST(threads_share_a_large_product) {
  const Machine m = machine(4);
  Clock c(2, m);
  c.product(1, 32e6);
  c.run();
  CHECK_LE(std::abs(c.result().time - 11), 1e-9);
}
