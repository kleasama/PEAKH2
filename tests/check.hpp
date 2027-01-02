// Minimal MPI-aware test harness: TEST(name) { CHECK(...); }.  A failure on any process fails the program.
#pragma once
#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <exception>
#include <functional>
#include <string>
#include <vector>

namespace check {
struct Case {
  const char* name;
  std::function<void()> f;
};
inline std::vector<Case>& cases() {
  static std::vector<Case> v;
  return v;
}
inline int& failures() {
  static int n = 0;
  return n;
}
inline int rank() {
  int r;
  MPI_Comm_rank(MPI_COMM_WORLD, &r);
  return r;
}
inline int procs() {
  int p;
  MPI_Comm_size(MPI_COMM_WORLD, &p);
  return p;
}
// Value in scientific notation, for the messages: std::to_string prints 0.000000 below 1e-6.
inline std::string sci(double v) {
  char s[32];
  std::snprintf(s, sizeof s, "%.3e", v);
  return s;
}
inline void fail(const char* file, int line, const std::string& what) {
  std::printf("[%d] %s:%d: %s\n", rank(), file, line, what.c_str());
  std::fflush(stdout);
  failures()++;
}
struct Add {
  Add(const char* n, std::function<void()> f) { cases().push_back({n, std::move(f)}); }
};
}  // namespace check

#define TEST(name)                                    \
  static void test_##name();                          \
  static const check::Add add_##name(#name, test_##name); \
  static void test_##name()
// 2 cases, name and name_single: the body with T = double and with T = float.
#define TEST_BOTH(name)                                                                                            \
  template <class T>                                                                                               \
  static void test_##name();                                                                                       \
  static const check::Add add_##name(#name, test_##name<double>), add_s_##name(#name "_single", test_##name<float>); \
  template <class T>                                                                                               \
  static void test_##name()
#define CHECK(c) \
  do { if (!(c)) check::fail(__FILE__, __LINE__, #c); } while (0)
#define CHECK_LE(a, b)                                                                                             \
  do {                                                                                                             \
    const double va = (a), vb = (b);                                                                               \
    if (!(va <= vb)) check::fail(__FILE__, __LINE__, #a " = " + check::sci(va) + " > " + check::sci(vb));          \
  } while (0)
#define CHECK_THROWS(expr, type)                                                \
  do {                                                                          \
    bool ok = false;                                                            \
    try { (void)(expr); } catch (const type&) { ok = true; }                    \
    if (!ok) check::fail(__FILE__, __LINE__, #expr " does not throw " #type);   \
  } while (0)

int main(int argc, char** argv) {
  int lvl;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &lvl);
  const std::string only = argc > 1 ? argv[1] : "";
  int run = 0;
  for (const auto& c : check::cases()) {
    if (!only.empty() && only != c.name) continue;
    run++;
    const int before = check::failures();
    try { c.f(); } catch (const std::exception& e) {
      check::fail(c.name, 0, std::string("exception: ") + e.what());
      MPI_Abort(MPI_COMM_WORLD, 1);  // the other processes can wait for this one
    }
    int d = check::failures() - before;
    MPI_Allreduce(MPI_IN_PLACE, &d, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (check::rank() == 0) std::printf("%s %s\n", d ? "FAIL" : "ok  ", c.name);
  }
  if (run == 0 && check::rank() == 0) std::printf("no case %s\n", only.c_str());
  int bad = check::failures();
  MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  MPI_Finalize();
  return bad || run == 0;
}
