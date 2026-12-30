// Root LU: against LAPACK, for each tile size and process count.
#include <algorithm>

#include "check.hpp"
#include "data.hpp"
#include "root.hpp"

using namespace ref;

namespace {
// Zero diagonal and rows of different size: the LU must exchange rows between the tiles.
Mat matrix(int n) {
  Mat a = random(n, n, 1);
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) a(i, j) *= 1 + 10 * (i % 7);
    a(i, i) = 0;
  }
  return a;
}
Mat solve(MPI_Comm c, const Mat& a, const Mat& b, int tile) {
  RootLu f(c, a.rows(), tile);
  // Blocks that cross the tile limits, in 2 halves: add() must sum.
  const int n = a.rows(), s = 11;
  for (int half = 0; half < 2; half++)
    for (int i = 0; i < n; i += s)
      for (int j = 0; j < n; j += s) {
        Mat p = a.block(i, j, std::min(s, n - i), std::min(s, n - j));
        for (std::int64_t q = 0; q < p.size(); q++) p.data()[q] *= 0.5;
        f.add(i, j, p);
      }
  CommStats st;
  f.factor(st);
  // Each panel leaves its home 1 time.
  int procs;
  MPI_Comm_size(c, &procs);
  std::int64_t sent[2] = {st.bytes, st.messages}, panels = 0;
  MPI_Allreduce(MPI_IN_PLACE, sent, 2, MPI_INT64_T, MPI_SUM, c);
  for (int k = 0; k < f.tiles() && procs > 1; k++) panels += 16LL * f.width(k) * (n - f.begin(k));
  CHECK(sent[0] == panels && sent[1] == (procs > 1 ? f.tiles() : 0));
  CHECK((st.seconds > 0) == (procs > 1));
  Mat x = b;
  f.solve(x, st);
  return x;
}
}  // namespace

TEST(solution_agrees_with_lapack) {
  for (const auto& [n, tile] : {std::pair(20, 1), {60, 7}, {60, 16}, {60, 60}, {60, 96}}) {
    const Mat a = matrix(n), b = random(n, 3, 2);
    Mat f = a, ref = b;
    std::vector<int> p;
    lu(f, p);
    lu_solve(f, p, ref);
    CHECK_LE(rel_diff(solve(MPI_COMM_WORLD, a, b, tile), ref), 1e-11);
  }
}

TEST(root_lu_has_the_same_bits_as_on_one_process) {
  const Mat a = matrix(75), b = random(75, 2, 3);
  for (int tile : {8, 20}) CHECK(abs_diff(solve(MPI_COMM_WORLD, a, b, tile), solve(MPI_COMM_SELF, a, b, tile)) == 0);
}

TEST(tiles_are_shared_evenly) {
  RootLu f(MPI_COMM_WORLD, 100, 6);  // the last tile has 4 columns
  CHECK(f.tiles() == 17);
  std::int64_t sum = f.bytes(), top = sum;
  MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &top, 1, MPI_INT64_T, MPI_MAX, MPI_COMM_WORLD);
  CHECK(sum == 100 * 100 * 16);
  CHECK_LE(double(top), double(sum) / check::procs() + 6 * 100 * 16);
}

TEST(homes_are_the_owners_of_the_columns) {
  const RootLu f(MPI_COMM_WORLD, 100, 6);
  for (const auto& [j, n] : {std::pair(0, 6), {0, 7}, {5, 2}, {6, 6}, {11, 1}, {17, 32}, {90, 10}, {30, 0}, {100, 0}}) {
    std::vector<int> want;  // 1 value for each tile
    for (int c = j; c < j + n; c++)
      if (c == j || c % 6 == 0) want.push_back(c / 6 % check::procs());
    CHECK(f.processes_of(j, n) == want);
  }
}

TEST(factor_needs_the_memory_of_2_panels) {
  if (check::procs() > 1) return;
  const int n = 300, tile = 60;
  RootLu f(MPI_COMM_SELF, n, tile);
  f.add(0, 0, matrix(n));
  CommStats st;
  const auto base = mem::current();
  CHECK(f.bytes() == 16 * n * n);
  mem::reset_peak();
  f.factor(st);
  CHECK(mem::peak() - base <= 2 * 16 * n * tile);
  CHECK(mem::current() == base);
}

TEST(singular_matrix_throws_on_all_processes) {
  Mat a = random(20, 20, 4);
  for (int i = 0; i < 20; i++) a(i, 13) = 0;
  RootLu f(MPI_COMM_WORLD, 20, 5);
  f.add(0, 0, a);
  CommStats st;
  CHECK_THROWS(f.factor(st), CollectiveError);
}

// No pivot is exactly 0: only the ratio shows the fault.
TEST(pivot_ratio_shows_a_nearly_singular_matrix) {
  for (double size : {1.0, 1e-3})
    for (double v : {1e-3, 1e-17}) {
      Mat a(20, 20);
      for (int i = 0; i < 20; i++) a(i, i) = size;
      a(7, 7) = v * size;
      a(12, 7) = v * size / 2;
      a(3, 3) = 4 * size;  // largest pivot
      RootLu f(MPI_COMM_WORLD, 20, 5);
      f.add(0, 0, a);
      CommStats st;
      f.factor(st);
      CHECK_LE(std::abs(4 * f.pivot_ratio() / v - 1), 1e-12);
    }
}

TEST(empty_root) {
  RootLu f(MPI_COMM_WORLD, 0, 32);
  CommStats st;
  Mat b(0, 2);
  f.factor(st);
  f.solve(b, st);
  CHECK(f.pivot_ratio() == 1);
  CHECK(f.tiles() == 0 && f.bytes() == 0 && b.cols() == 2);
}
