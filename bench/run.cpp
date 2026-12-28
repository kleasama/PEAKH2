// Benchmark driver: build, factor, solve; prints 1 JSON line on process 0.
#include <omp.h>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

#include "solver.hpp"

using namespace ph2;

int main(int argc, char** argv) {
  int lvl;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &lvl);
  int rank, procs;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &procs);
  std::map<std::string, std::string> arg = {{"case", "ellipsoid"}, {"n", "8000"}, {"k", "1"}, {"eps", "1e-4"},
                                            {"eta", "2"}, {"nleaf", "50"}, {"alpha", "0.5"}, {"gap", "0"},
                                            {"nrhs", "1"}, {"dense", "0"}, {"sample", "1"}, {"id", "20"}, {"guard", "2e-5"}, {"root", "96"}, {"screen", "200"}, {"check", "16"}, {"equilibrate", "1"}};
  for (int i = 1; i + 1 < argc; i += 2) {
    if (!arg.count(argv[i])) {
      if (rank == 0) std::fprintf(stderr, "unknown option %s\n", argv[i]);
      MPI_Abort(MPI_COMM_WORLD, 2);
    }
    arg[argv[i]] = argv[i + 1];
  }
  const auto num = [&](const char* k) { return std::atof(arg[k].c_str()); };
  std::unique_ptr<Kernel> a;
  const int n = int(num("n"));
  const std::string cs = arg["case"];
  if (cs == "sphere") a = std::make_unique<PointKernel>(ellipsoid(n, {1, 1, 1}), num("k"));
  else if (cs == "ellipsoid") a = std::make_unique<PointKernel>(ellipsoid(n, {1, 0.6, 0.35}), num("k"));
  else if (cs == "first") a = std::make_unique<PointKernel>(ellipsoid(n, {1, 0.6, 0.35}), num("k"), true);
  else if (cs == "plates") a = std::make_unique<PointKernel>(two_plates(n, 0.1), num("k"));
#ifdef PEAKH2_WITH_PEAKMOM
  else if (cs == "rwg") a = std::make_unique<RwgKernel>(icosphere(n, {1, 1, 1}), num("k"), num("alpha"));
  else if (cs == "rwg_plate") a = std::make_unique<RwgKernel>(plate(n, n, 1, 1), num("k"), 1.0);
#endif
  else MPI_Abort(MPI_COMM_WORLD, 2);
  Options o;
  o.eps = num("eps"), o.eta = num("eta"), o.nleaf = int(num("nleaf")), o.gap = num("gap");
  o.sample = num("sample"), o.id_factor = num("id"), o.guard = num("guard"), o.root_tile = int(num("root")), o.screen = num("screen"), o.check = int(num("check")), o.equilibrate = num("equilibrate") > 0;
  double t[4];
  MPI_Barrier(MPI_COMM_WORLD);
  t[0] = MPI_Wtime();
  Solver s(*a, o);
  s.build();
  MPI_Barrier(MPI_COMM_WORLD);
  t[1] = MPI_Wtime();
  s.factor();
  MPI_Barrier(MPI_COMM_WORLD);
  t[2] = MPI_Wtime();
  const int nr = int(num("nrhs"));
  Mat b(a->size(), nr);
  for (int j = 0; j < nr; j++)
    for (int i = 0; i < b.rows(); i++) b(i, j) = std::polar(1.0, 0.7 * i * (j + 1));
  const Mat bl = s.scatter(b), xl = s.solve(bl);
  MPI_Barrier(MPI_COMM_WORLD);
  t[3] = MPI_Wtime();
  const double res = s.sampled_residual(xl, bl, 200);
  double err = -1;
  if (num("dense") > 0) {
    Mat x = s.gather(xl), d = b;
    if (rank == 0) {
      std::vector<int> all(a->size()), ip;
      for (int i = 0; i < a->size(); i++) all[i] = i;
      Mat f(a->size(), a->size());
      a->block(all, all, f);
      set_blas_threads(omp_get_max_threads());
      lu(f, ip);
      lu_solve(f, ip, d);
      set_blas_threads(1);
      const double nd = d.norm();
      for (std::int64_t i = 0; i < d.size(); i++) x.data()[i] -= d.data()[i];
      err = x.norm() / nd;
    }
  }
  const Stats& q = s.context().st;
  double v[] = {double(q.b_h2), double(q.b_factor), double(q.b_peak), double(q.entries), double(q.c_build.bytes),
                double(q.c_factor.bytes), double(q.c_solve.bytes), double(q.c_factor.messages), double(q.updates), double(q.skipped)};
  double m[] = {double(q.b_peak), q.c_factor.seconds, q.c_build.seconds, q.t_symbolic, q.t_sample, q.t_id, q.t_coup, q.t_near,
                q.t_recomp, q.t_gram, q.t_pivot, q.t_panel, q.t_update, q.t_level, q.t_root};
  MPI_Allreduce(MPI_IN_PLACE, v, 10, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, m, 15, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (rank == 0) {
    int mk = 0;
    for (int k : s.rss().kept()) mk = std::max(mk, k);
    std::printf("{\"case\":\"%s\",\"N\":%d,\"k\":%g,\"eps\":%g,\"eta\":%g,\"P\":%d,\"t\":%d,\"t_build\":%.3f,\"t_factor\":%.3f,"
                "\"t_solve\":%.4f,\"residual\":%.3e,\"error\":%.3e,\"root\":%d,\"kmax\":%d,\"added\":%d,\"guarded\":%d,"
                "\"min_pivot\":%.1e,\"root_pivot\":%.1e,\"resampled\":%d,\"depth\":%d,\"top\":%d,",
                cs.c_str(), a->size(), num("k"), o.eps, o.eta, procs, omp_get_max_threads(), t[1] - t[0], t[2] - t[1],
                t[3] - t[2], res, err, q.root_size, mk, q.fill_added, q.guarded, q.min_pivot, q.root_pivot, q.resampled, s.context().tree.depth,
                s.context().lists.top);
    std::printf("\"MB_h2\":%.1f,\"MB_factor\":%.1f,\"MB_peak_sum\":%.1f,\"MB_peak_max\":%.1f,\"entries\":%.3e,"
                "\"MB_msg_build\":%.2f,\"MB_msg_factor\":%.2f,\"MB_msg_solve\":%.3f,\"msgs_factor\":%.0f,"
                "\"s_comm_factor\":%.3f,\"s_comm_build\":%.3f,\"updates\":%.0f,\"skipped\":%.0f,",
                v[0] / 1e6, v[1] / 1e6, v[2] / 1e6, m[0] / 1e6, v[3], v[4] / 1e6, v[5] / 1e6, v[6] / 1e6, v[7], m[1], m[2], v[8], v[9]);
    std::printf("\"symbolic\":%.3f,\"sample\":%.3f,\"id\":%.3f,\"coup\":%.3f,\"near\":%.3f,\"recomp\":%.3f,\"gram\":%.3f,"
                "\"pivot\":%.3f,\"panel\":%.3f,\"update\":%.3f,\"level\":%.3f,\"rootlu\":%.3f}\n",
                m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12], m[13], m[14]);
  }
  MPI_Finalize();
}
