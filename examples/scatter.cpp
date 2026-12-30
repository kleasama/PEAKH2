// Radar cross section of a closed PEC body.  OFF mesh: vertices in m, shared by the triangles; normals outward.
// mpirun -n 4 ph2_scatter <mesh.off> <k (1/m)> [weight of the EFIE: 0.5] [eps: 1e-4]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>

#include "../bench/args.hpp"
#include "kernel_rwg.hpp"
#include "solver.hpp"

namespace {
ph2::Mesh read_off(const std::string& name) {
  std::ifstream f(name);
  if (!f) throw std::runtime_error(name + ": cannot open");
  std::string head;
  int nv = 0, nt = 0, ne = 0, sides = 0;
  if (!(f >> head >> nv >> nt >> ne) || head != "OFF")
    throw std::runtime_error(name + ": not an OFF file (line 1: OFF, line 2: 3 counts; no comments)");
  ph2::Mesh m{std::vector<double>(3 * std::size_t(nv)), std::vector<int>(3 * std::size_t(nt))};
  for (double& x : m.v) f >> x;
  if (!f) throw std::runtime_error(name + ": a vertex has not 3 numbers");
  for (std::size_t t = 0; t < m.t.size(); t += 3) {
    f >> sides >> m.t[t] >> m.t[t + 1] >> m.t[t + 2];
    if (!f || sides != 3) throw std::runtime_error(name + ": face " + std::to_string(t / 3) + " has not 3 vertices");
    f.ignore(std::numeric_limits<std::streamsize>::max(), '\n');  // a colour can follow
  }
  return m;
}

double longest_edge(const ph2::Mesh& m) {
  double edge = 0;
  for (std::size_t t = 0; t < m.t.size(); t += 3)
    for (int i = 0; i < 3; i++) {
      const double *a = &m.v[3 * std::size_t(m.t[t + i])], *b = &m.v[3 * std::size_t(m.t[t + (i + 1) % 3])];
      edge = std::max(edge, std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]));
    }
  return edge;
}

void run(int argc, char** argv) {
  double k = 0;
  ph2::Options o;
  std::unique_ptr<ph2::RwgKernel> a;
  ph2::Mat wave;
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  ph2::together(MPI_COMM_WORLD, [&] {
    if (argc < 3) throw std::invalid_argument("usage: ph2_scatter <mesh.off> <k> [weight of the EFIE] [eps]");
    k = args::number("k", argv[2]);
    if (k <= 0) throw std::invalid_argument(std::string("k ") + argv[2] + ": not above 0");
    if (argc > 4) o.eps = args::number("eps", argv[4]);
    const ph2::Mesh m = read_off(argv[1]);
    a = std::make_unique<ph2::RwgKernel>(m, k, argc > 3 ? args::number("weight", argv[3]) : 0.5);
    wave = a->plane_wave({1, 0, 0}, {0, 0, 1});  // E = x exp(i k z), 1 V/m
    const double edge = longest_edge(m) * k / (2 * std::numbers::pi);
    if (rank == 0) std::printf("longest edge %.3f wavelengths; for a good result at most 0.1\n", edge);
    std::fflush(stdout);  // before a long run
  });
  ph2::Solver s(*a, o);
  s.build();
  s.factor();
  const ph2::Local b = s.scatter(wave);
  const ph2::Local x = s.solve(b);
  const ph2::Mat full = s.gather(x);
  const double residual = s.sampled_residual(x, b, 200);
  if (rank) return;
  std::printf("N %d, eps %g, residual %.1e\n\ntheta (deg)  RCS (dBsm), phi = 0\n", a->size(), o.eps, residual);
  // E(r) = i k zeta / (4 pi) far_moment exp(i k r) / r, so RCS = 4 pi r^2 |E|^2 = (k zeta)^2 / (4 pi) |far_moment|^2.
  const double factor = std::pow(k * 376.730313668, 2) / (4 * std::numbers::pi);
  for (int degree = 0; degree <= 180; degree += 15) {
    const double t = degree * std::numbers::pi / 180, ct = std::cos(t), st = std::sin(t);
    const ph2::cplx moment = a->far_moment(full, {ct, 0, -st}, {st, 0, ct});  // E_theta in the direction (st, 0, ct)
    std::printf("%11d  %10.2f\n", degree, 10 * std::log10(factor * std::norm(moment)));
  }
}
}  // namespace

int main(int argc, char** argv) {
  int level, code = 0;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &level);
  try {
    run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ph2_scatter: %s\n", e.what());
    code = 2;
  }
  MPI_Finalize();
  return code;
}
