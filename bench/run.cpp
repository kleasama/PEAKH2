// Benchmark driver: build, factor, solve 1 case; process 0 prints 1 JSON line (keys: README).
#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

#include "solver.hpp"

using namespace ph2;

namespace {
using Args = std::map<std::string, std::string>;

// Name, default, text for the user.
struct Option { const char *name, *value, *text; };
constexpr Option kOptions[] = {
    {"case", "ellipsoid", "sphere, ellipsoid, first, plates; with PEAKMOM also rwg, rwg_plate"},
    {"n", "8000", "unknowns; rwg: edge divisions of the icosahedron (N = 30 n^2); rwg_plate: divisions of a side"},
    {"k", "1", "wave number (1/m)"},
    {"eps", "1e-4", "tolerance"},
    {"alpha", "0.5", "rwg: weight of the EFIE in the CFIE"},
    {"nrhs", "1", "right-hand sides"},
    {"dense", "0", "1: also the error against dense LU"},
    {"eta", "2", "admissibility"},
    {"nleaf", "50", "largest leaf size"},
    {"gap", "0", "Options::gap"},
    {"sample", "1", "Options::sample"},
    {"id", "20", "Options::id_factor"},
    {"guard", "2e-5", "Options::guard"},
    {"root", "96", "Options::root_tile"},
    {"screen", "200", "Options::screen"},
    {"check", "16", "Options::check"},
    {"equilibrate", "1", "Options::equilibrate"},
};

[[noreturn]] void stop(int rank, const std::string& why) {
  if (rank == 0) {
    std::fprintf(stderr, "ph2_run: %s\noptions, as pairs of name and value:\n", why.c_str());
    for (const Option& o : kOptions) std::fprintf(stderr, "  %-12s %-10s %s\n", o.name, o.value, o.text);
  }
  MPI_Finalize();
  std::exit(2);
}

Args parse(int argc, char** argv, int rank) {
  Args a;
  for (const Option& o : kOptions) a[o.name] = o.value;
  for (int i = 1; i < argc; i += 2) {
    if (!a.count(argv[i])) stop(rank, std::string("unknown option ") + argv[i]);
    if (i + 1 == argc) stop(rank, std::string("no value for ") + argv[i]);
    a[argv[i]] = argv[i + 1];
  }
  return a;
}

std::unique_ptr<Kernel> make_kernel(const std::string& name, int n, double k, [[maybe_unused]] double alpha) {
  if (name == "sphere") return std::make_unique<PointKernel>(ellipsoid(n, {1, 1, 1}), k);
  if (name == "ellipsoid") return std::make_unique<PointKernel>(ellipsoid(n, {1, 0.6, 0.35}), k);
  if (name == "first") return std::make_unique<PointKernel>(ellipsoid(n, {1, 0.6, 0.35}), k, true);
  if (name == "plates") return std::make_unique<PointKernel>(two_plates(n, 0.1), k);
#ifdef PEAKH2_WITH_PEAKMOM
  if (name == "rwg") return std::make_unique<RwgKernel>(icosphere(n, {1, 1, 1}), k, alpha);
  if (name == "rwg_plate") return std::make_unique<RwgKernel>(plate(n, n, 1, 1), k, 1.0);
#endif
  throw std::invalid_argument("unknown case " + name);
}

// Relative error of x (process 0) against dense LU with all threads.
double dense_error(const Kernel& a, const Mat& b, Mat x) {
  std::vector<int> all(a.size()), piv;
  for (int i = 0; i < a.size(); i++) all[i] = i;
  Mat f(a.size(), a.size()), d = b;
  a.block(all, all, f);
  set_blas_threads(omp_get_max_threads());
  lu(f, piv);
  lu_solve(f, piv, d);
  set_blas_threads(1);
  for (std::int64_t i = 0; i < d.size(); i++) x.data()[i] -= d.data()[i];
  return x.norm() / d.norm();
}

// Memory of this process in the view of the system (bytes): VmRSS now, VmHWM largest; 0 if not Linux.
double process_memory(const std::string& key) {
  std::ifstream f("/proc/self/status");
  for (std::string w; f >> w;)
    if (double kib; w == key + ":" && f >> kib) return kib * 1024;
  return 0;
}

double now() {
  MPI_Barrier(MPI_COMM_WORLD);
  return MPI_Wtime();
}
}  // namespace

int main(int argc, char** argv) {
  int level, rank, procs;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &level);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &procs);
  Args arg = parse(argc, argv, rank);
  const auto num = [&](const char* k) { return std::atof(arg[k].c_str()); };

  Options o;
  o.eps = num("eps");
  o.eta = num("eta");
  o.nleaf = int(num("nleaf"));
  o.gap = num("gap");
  o.sample = num("sample");
  o.id_factor = num("id");
  o.guard = num("guard");
  o.root_tile = int(num("root"));
  o.screen = num("screen");
  o.check = int(num("check"));
  o.equilibrate = num("equilibrate") > 0;
  std::unique_ptr<Kernel> a;
  std::unique_ptr<Solver> solver;
  double t0 = 0;
  try {
    together(MPI_COMM_WORLD, [&] { a = make_kernel(arg["case"], int(num("n")), num("k"), num("alpha")); });
    t0 = now();
    solver = std::make_unique<Solver>(*a, o);
  } catch (const std::exception& e) {
    stop(rank, e.what());
  }
  Solver& s = *solver;
  s.build();
  const double t1 = now();
  s.factor();
  const double t2 = now();
  const double rss = process_memory("VmRSS");
  Mat b(a->size(), int(num("nrhs")));
  for (int j = 0; j < b.cols(); j++)
    for (int i = 0; i < b.rows(); i++) b(i, j) = std::polar(1.0, 0.7 * i * (j + 1));
  const Mat bl = s.scatter(b);
  const double t3 = now();
  const Mat xl = s.solve(bl);
  const double t4 = now();
  const double residual = s.sampled_residual(xl, bl, 200), high = process_memory("VmHWM");
  double error = -1;
  if (num("dense") > 0) {
    Mat x = s.gather(xl);
    if (rank == 0) error = dense_error(*a, b, std::move(x));
  }

  const Stats& q = s.context().st;
  const Tree& tree = s.context().tree;
  const auto& kept = s.rss().kept();
  struct Out { const char* name; double value; MPI_Op op; const char* form; };
  std::vector<Out> out = {
      {"N", double(a->size()), MPI_MAX, "%.0f"},
      {"k", num("k"), MPI_MAX, "%g"},
      {"eps", o.eps, MPI_MAX, "%g"},
      {"eta", o.eta, MPI_MAX, "%g"},
      {"P", double(procs), MPI_MAX, "%.0f"},
      {"t", double(omp_get_max_threads()), MPI_MAX, "%.0f"},
      {"t_build", t1 - t0, MPI_MAX, "%.3f"},
      {"t_factor", t2 - t1, MPI_MAX, "%.3f"},
      {"t_solve", t4 - t3, MPI_MAX, "%.4f"},
      {"residual", residual, MPI_MAX, "%.3e"},
      {"error", error, MPI_MAX, "%.3e"},
      {"n_root", double(q.root_size), MPI_MAX, "%.0f"},
      {"kmax", double(*std::max_element(kept.begin(), kept.end())), MPI_MAX, "%.0f"},
      {"added", double(q.fill_added), MPI_MAX, "%.0f"},
      {"guarded", double(q.guarded), MPI_MAX, "%.0f"},
      {"min_pivot", q.min_pivot, MPI_MAX, "%.1e"},
      {"root_pivot", q.root_pivot, MPI_MAX, "%.1e"},
      {"resampled", double(q.resampled), MPI_MAX, "%.0f"},
      {"depth", double(tree.depth), MPI_MAX, "%.0f"},
      {"top", double(s.context().lists.top), MPI_MAX, "%.0f"},
      {"MB_h2", q.b_h2 / 1e6, MPI_SUM, "%.1f"},
      {"MB_factor", q.b_factor / 1e6, MPI_SUM, "%.1f"},
      {"MB_peak_sum", q.b_peak / 1e6, MPI_SUM, "%.1f"},
      {"MB_peak_max", q.b_peak / 1e6, MPI_MAX, "%.1f"},
      {"MB_rss_max", high / 1e6, MPI_MAX, "%.1f"},
      {"MB_rss_factor", rss / 1e6, MPI_MAX, "%.1f"},
      {"entries", double(q.entries), MPI_SUM, "%.3e"},
      {"MB_msg_build", q.c_build.bytes / 1e6, MPI_SUM, "%.2f"},
      {"MB_msg_factor", q.c_factor.bytes / 1e6, MPI_SUM, "%.2f"},
      {"MB_msg_solve", q.c_solve.bytes / 1e6, MPI_SUM, "%.3f"},
      {"msgs_factor", double(q.c_factor.messages), MPI_SUM, "%.0f"},
      {"s_comm_build", q.c_build.seconds, MPI_MAX, "%.3f"},
      {"s_comm_factor", q.c_factor.seconds, MPI_MAX, "%.3f"},
      {"updates", double(q.updates), MPI_SUM, "%.0f"},
      {"skipped", double(q.skipped), MPI_SUM, "%.0f"},
      {"symbolic", q.t_symbolic, MPI_MAX, "%.3f"},
      {"sample", q.t_sample, MPI_MAX, "%.3f"},
      {"id", q.t_id, MPI_MAX, "%.3f"},
      {"coup", q.t_coup, MPI_MAX, "%.3f"},
      {"near", q.t_near, MPI_MAX, "%.3f"},
      {"recomp", q.t_recomp, MPI_MAX, "%.3f"},
      {"gram", q.t_gram, MPI_MAX, "%.3f"},
      {"pivot", q.t_pivot, MPI_MAX, "%.3f"},
      {"panel", q.t_panel, MPI_MAX, "%.3f"},
      {"update", q.t_update, MPI_MAX, "%.3f"},
      {"level", q.t_level, MPI_MAX, "%.3f"},
      {"rootlu", q.t_root, MPI_MAX, "%.4f"},
  };
  for (Out& e : out) MPI_Allreduce(MPI_IN_PLACE, &e.value, 1, MPI_DOUBLE, e.op, MPI_COMM_WORLD);
  if (rank == 0) {
    std::printf("{\"case\":\"%s\"", arg["case"].c_str());
    for (const Out& e : out) std::printf(",\"%s\":", e.name), std::printf(e.form, e.value);
    std::printf("}\n");
  }
  solver.reset();  // before MPI_Finalize
  MPI_Finalize();
}
