// Benchmark driver: build, factor, solve 1 case; process 0 prints 1 JSON line ("ph2_run help": options and keys).
#include <omp.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "args.hpp"
#include "cases.hpp"
#include "mie.hpp"
#include "solver.hpp"
#include "threads.hpp"

using namespace ph2;

namespace {
const std::vector<args::Option> kOptions = {
    {"case", "ellipsoid",
     "point kernels: sphere, ellipsoid, first (first kind), plates; with PEAKMOM: rwg (sphere), rwg_plate, rwg_cube"},
    {"n", "8000",
     "points; rwg: edge divisions of the icosahedron (N = 30 n^2); rwg_plate: divisions of a side; "
     "rwg_cube: divisions of an edge (N = 18 n^2)"},
    {"k", "1", "wave number (1/m); largest semi-axis 1 m, side of a plate, edge of the cube 1 m"},
    {"alpha", "0.5", "rwg, rwg_cube: 1 EFIE, 0 MFIE, between: CFIE"},
    {"distance", "0.1", "plates: distance of the 2 plates (m)"},
    {"nrhs", "1", "right-hand sides"},
    {"precision", "double", "of the blocks and the factors: double or single"},
    {"dense", "0", "1: also the error against dense LU on process 0"},
};

struct Input {
  bench::Problem problem;
  Options options;
  int nrhs = 1;
  std::string precision;
  bool dense = false;
  std::unique_ptr<Kernel> kernel;
};

Input read(int argc, char** argv) {
  const args::Values v = args::parse(argc, argv, kOptions);
  const auto real = [&](const char* name) { return args::number(name, v.at(name)); };
  Input in;
  in.problem = {v.at("case"), args::number<int>("n", v.at("n"), 1), real("k"), real("alpha"), real("distance")};
  in.options = args::solver_options(v);
  in.nrhs = args::number<int>("nrhs", v.at("nrhs"), 1);
  in.precision = v.at("precision");
  if (in.precision != "double" && in.precision != "single") throw std::invalid_argument("precision: double or single");
  in.dense = args::number<bool>("dense", v.at("dense"));
  in.kernel = bench::make_kernel(in.problem);
  return in;
}

// Values of 1 run on this process.
struct Run {
  int n = 0, procs = 1, kmax = 0;
  double t_build = 0, t_factor = 0, t_solve = 0;
  double residual = 0, condition = 0, error = -1, mie = -1;
  double rss = 0, rss_after_lu = 0;        // bytes
  double peak_build = 0, peak_factor = 0;  // bytes: largest memory until the end of the build, of the LU
  Stats st;
  std::uint64_t x_hash = 0;
};

// Key of the JSON line.  A number is the largest value or the sum over the processes.
struct Output {
  const char* name;
  std::variant<double, std::string> value;
  const char* form;
  const char* text;
  MPI_Op op = MPI_MAX;
};

std::vector<Output> outputs(const Input& in, const Run& r) {
  const Stats& q = r.st;
  char hash[17];
  std::snprintf(hash, sizeof hash, "%016llx", static_cast<unsigned long long>(r.x_hash));
  constexpr double MB = 1e6;
  // Part of 1 process; the sum over the processes is the saving.  Peak 0: not known.  (eq:saving)
  const auto saved = [&](double peak) { return peak > 0 ? 100 * (1.0 / r.procs - peak / (16.0 * r.n * r.n)) : NAN; };
  return {
      {"case", in.problem.name, "\"%s\"", "name of the problem"},
      {"N", double(r.n), "%.0f", "unknowns"},
      {"k", in.problem.k, "%g", "wave number (1/m)"},
      {"precision", in.precision, "\"%s\"", "of the blocks and the factors"},
      {"eps", in.options.eps, "%g", "tolerance"},
      {"eta", in.options.eta, "%g", "admissibility"},
      {"P", double(r.procs), "%.0f", "processes"},
      {"t", double(omp_get_max_threads()), "%.0f", "threads of 1 process"},
      {"t_build", r.t_build, "%.3f", "time of the build: tree, H2-matrix, recompression (s)"},
      {"t_factor", r.t_factor, "%.3f", "time of the LU (s)"},
      {"t_solve", r.t_solve, "%.4f", "time of 1 solve with nrhs columns (s)"},
      {"residual", r.residual, "%.3e", "relative residual on 200 rows of A, largest value of the columns"},
      {"error", r.error, "%.3e", "relative error of x against dense LU; -1: not computed (dense 0)"},
      {"mie", r.mie, "%.3e", "case rwg, k > 0: relative error of the far field against the Mie series; else -1"},
      {"x_hash", std::string(hash), "\"%s\"", "hash of the bits of x: equal for each P and t on 1 CPU type"},
      {"n_root", double(q.root_size), "%.0f", "size of the dense root matrix"},
      {"kmax", double(r.kmax), "%.0f", "largest skeleton of a box"},
      {"weak_pivots", double(q.weak_pivots), "%.0f", "boxes with weak pivots; these directions go to the skeleton"},
      {"min_pivot", q.min_pivot, "%.1e", "smallest pivot ratio of the boxes"},
      {"condition", r.condition, "%.1e", "estimate of s |(D A D)^-1|; eps x condition >= 1: no digit of x is safe"},
      {"resampled", double(q.resampled), "%.0f", "failed tests of an ID; rows and columns count apart"},
      {"MB_h2", q.b_h2 / MB, "%.1f", "H2-matrix, all processes", MPI_SUM},
      {"MB_factor", q.b_factor / MB, "%.1f", "factors, all processes", MPI_SUM},
      {"MB_peak_sum", q.b_peak / MB, "%.1f", "largest matrix data of each process, sum", MPI_SUM},
      {"MB_peak_max", q.b_peak / MB, "%.1f", "largest matrix data of 1 process"},
      {"MB_rss_max", r.rss / MB, "%.1f", "largest memory of 1 process in the view of the system"},
      {"MB_rss_factor", r.rss_after_lu / MB, "%.1f", "the same memory after the LU"},
      {"saved_build", saved(r.peak_build), "%.1f",
       "100 (1 - peak memory of all processes, with libraries and MPI, until the end of the build / 16 N^2 bytes) (%)",
       MPI_SUM},
      {"saved_factor", saved(r.peak_factor), "%.1f", "the same until the end of the LU (%)", MPI_SUM},
      {"entries", double(q.entries), "%.3e", "evaluated matrix entries", MPI_SUM},
      {"MB_msg_build", q.c_build.bytes / MB, "%.2f", "messages of the build", MPI_SUM},
      {"MB_msg_factor", q.c_factor.bytes / MB, "%.2f", "messages of the LU", MPI_SUM},
      {"MB_msg_solve", q.c_solve.bytes / MB, "%.3f", "messages of the solve", MPI_SUM},
      {"msgs_build", double(q.c_build.messages), "%.0f", "build: messages, 1 for each partner in an exchange", MPI_SUM},
      {"msgs_factor", double(q.c_factor.messages), "%.0f", "LU: messages, 1 for each partner in an exchange", MPI_SUM},
      {"msgs_solve", double(q.c_solve.messages), "%.0f", "solve: messages, 1 for each partner in an exchange", MPI_SUM},
      {"s_comm_factor", q.c_factor.seconds, "%.3f", "time of the LU in messages, with the wait (s)"},
      {"updates", double(q.updates), "%.0f", "Schur updates", MPI_SUM},
      {"skipped", double(q.skipped), "%.0f", "Schur updates below the limit of the option screen", MPI_SUM},
      {"symbolic", q.t_symbolic, "%.3f", "build: tree, lists, owner map (s)"},
      {"sample", q.t_sample, "%.3f", "build: far-field samples (s)"},
      {"id", q.t_id, "%.3f", "build: interpolative decompositions (s)"},
      {"coup", q.t_coup, "%.3f", "build: coupling blocks (s)"},
      {"near", q.t_near, "%.3f", "build: near blocks (s)"},
      {"recomp", q.t_recomp, "%.3f", "build: recompression (s)"},
      {"gram", q.t_gram, "%.3f", "LU: Grams of the fill, step K0 (s)"},
      {"pivot", q.t_pivot, "%.3f", "LU: basis change and pivot block, step K1 (s)"},
      {"panel", q.t_panel, "%.3f", "LU: panels, step K2 (s)"},
      {"update", q.t_update, "%.3f", "LU: Schur updates, step K3 (s)"},
      {"level", q.t_level, "%.3f", "LU: level changes (s)"},
      {"rootlu", q.t_root, "%.4f", "LU: dense root (s)"},
  };
}

void help() {
  std::printf("ph2_run: build, factor and solve 1 case; 1 JSON line for each run\n");
  args::print_options(kOptions);
  std::printf("keys of the JSON line:\n");
  for (const Output& o : outputs({}, {})) std::printf("  %-14s %s\n", o.name, o.text);
}

void print_line(std::vector<Output> out, int rank) {
  std::string line;
  for (Output& o : out) {
    char s[80];
    if (double* v = std::get_if<double>(&o.value)) {
      MPI_Allreduce(MPI_IN_PLACE, v, 1, MPI_DOUBLE, o.op, MPI_COMM_WORLD);
      std::snprintf(s, sizeof s, std::isfinite(*v) ? o.form : "null", *v);
    } else {
      std::snprintf(s, sizeof s, o.form, std::get<std::string>(o.value).c_str());
    }
    line += (line.empty() ? "{\"" : ",\"") + std::string(o.name) + "\":" + s;
  }
  if (rank == 0) std::printf("%s}\n", line.c_str());
}

// Entries exp(0.7 i (j + 1) sqrt(-1)) of the DoFs i: no smooth function on the surface.
Mat right_hand_sides(const std::vector<int>& dofs, int count) {
  Mat b(int(dofs.size()), count);
  for (int j = 0; j < count; j++)
    for (int i = 0; i < b.rows(); i++) b(i, j) = std::polar(1.0, 0.7 * dofs[i] * (j + 1));
  return b;
}

// Relative error of x (process 0) against dense LU with all threads.
double dense_error(const Kernel& a, Mat x) {
  std::vector<int> all(a.size()), piv;
  std::iota(all.begin(), all.end(), 0);
  Mat f(a.size(), a.size()), b = right_hand_sides(all, x.cols());
  a.block(all, all, f);
  set_blas_threads(omp_get_max_threads());
  lu(f, piv);
  lu_solve(f, piv, b);
  set_blas_threads(1);
  for (std::int64_t i = 0; i < b.size(); i++) x.data()[i] -= b.data()[i];
  return x.norm() / b.norm();
}

// FNV-1a over the bits of x.  0 and -0 count as equal: the sum in Solver::gather can change the sign of a zero.
std::uint64_t hash(const Mat& x) {
  std::uint64_t h = 0xcbf29ce484222325;
  for (std::int64_t i = 0; i < x.size(); i++)
    for (double v : {x.data()[i].real(), x.data()[i].imag()})
      for (auto bits = std::bit_cast<std::array<unsigned char, 8>>(v + 0.0); unsigned char c : bits)
        h = (h ^ c) * 0x100000001b3;
  return h;
}

// Memory of this process in the view of the system (bytes): VmRSS now, VmHWM largest; 0 if not Linux.
double process_memory(const std::string& key) {
  std::ifstream f("/proc/self/status");
  for (std::string w; f >> w;)
    if (double kib; w == key + ":" && f >> kib) return kib * 1024;
  return 0;
}

// Time after all processes are here.
double common_time() {
  MPI_Barrier(MPI_COMM_WORLD);
  return MPI_Wtime();
}

// t0: time before the constructor of s.
template <Precision T>
Run measure(Solver<T>& s, const Input& in, double t0, int rank) {
  Run r;
  r.n = in.kernel->size();
  MPI_Comm_size(MPI_COMM_WORLD, &r.procs);
  s.build();
  const double t1 = common_time();
  r.peak_build = process_memory("VmHWM");
  s.factor();
  const double t2 = common_time();
  r.peak_factor = process_memory("VmHWM");
  r.t_build = t1 - t0, r.t_factor = t2 - t1;
  r.rss_after_lu = process_memory("VmRSS");
  const Local b{right_hand_sides(s.dofs(), in.nrhs)};
  const double t3 = common_time();
  const Local xl = s.solve(b);
  r.t_solve = common_time() - t3;
  r.residual = s.sampled_residual(xl, b, 200);
  r.rss = process_memory("VmHWM");
  r.st = s.context().st;
  r.kmax = *std::max_element(s.rss().factors().kept.begin(), s.rss().factors().kept.end());
  // The checks below are not in the times, the memory and the counters.  gather() gives the full vector.
  r.condition = s.condition_estimate();
  const Mat x = s.gather(xl);
  r.x_hash = hash(x);
  if (in.dense && rank == 0) r.error = dense_error(*in.kernel, x);
#ifdef PEAKH2_WITH_PEAKMOM
  if (in.problem.name == "rwg" && in.problem.k > 0) {
    const auto& a = dynamic_cast<const RwgKernel&>(*in.kernel);
    const Mat w = s.gather(s.solve(Local{a.plane_wave({1, 0, 0}, {0, 0, 1}, s.dofs())}));
    if (rank == 0) r.mie = bench::mie_error(a, w, in.problem.k);
  }
#endif
  return r;
}

// The constructor of the solver checks the options.  The result does the rest of the run.
template <Precision T>
std::function<Run()> start(const Input& in, int rank) {
  const double t0 = common_time();
  const auto s = std::make_shared<Solver<T>>(*in.kernel, in.options);
  return [=, &in] { return measure(*s, in, t0, rank); };
}

// Exit code of the program.
int run(int argc, char** argv) {
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (argc > 1 && std::string(argv[1]) == "help") {
    if (rank == 0) help();
    return 0;
  }
  Input in;
  std::function<Run()> measure_all;
  try {
    together(MPI_COMM_WORLD, [&] { in = read(argc, argv); });
    measure_all = in.precision == "double" ? start<double>(in, rank) : start<float>(in, rank);
  } catch (const std::exception& e) {  // on all processes
    if (rank == 0) std::fprintf(stderr, "ph2_run: %s (ph2_run help: options and keys)\n", e.what());
    return 2;
  }
  print_line(outputs(in, measure_all()), rank);
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  int level;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &level);
  const int code = run(argc, argv);  // the solver ends before MPI_Finalize
  MPI_Finalize();
  return code;
}
