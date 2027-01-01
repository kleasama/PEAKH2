// The loops that must be parallel.  A loop that runs in order gives the same bits, so no other suite finds it.
// This file takes the place of src/threads.cpp: it notes the body of each loop with more than 1 task.
#include <cxxabi.h>

#include <algorithm>
#include <cstdlib>
#include <typeindex>
#include <unordered_set>

#include "solver_ref.hpp"
#include "threads.hpp"

using namespace ref;

namespace {
std::unordered_set<std::type_index> bodies;
}  // namespace

namespace ph2 {
void pfor(std::int64_t n, const std::function<void(std::int64_t)>& f) {
  if (n > 1) bodies.insert(f.target_type());
  for (std::int64_t i = 0; i < n; i++) f(i);
}
void pdo(int rows, const std::vector<std::function<void()>>& f) {
  if (rows > 64 && f.size() > 1) bodies.insert(f[0].target_type());
  for (const auto& g : f) g();
}
void set_blas_threads(int) {}
}  // namespace ph2

namespace {
// Number of noted bodies from a function, largest value of the processes.  The type of a lambda names its function.
int noted(const std::string& function) {
  int n = int(std::count_if(bodies.begin(), bodies.end(), [&](std::type_index body) {
    char* name = abi::__cxa_demangle(body.name(), nullptr, nullptr, nullptr);
    const std::string text = name;
    std::free(name);
    return text.find("::" + function + "(") != std::string::npos;
  }));
  MPI_Allreduce(MPI_IN_PLACE, &n, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  return n;
}
}  // namespace

TEST(each_loop_has_several_tasks) {
  const auto a = body(4000);
  Options o = options(1e-6, 100);
  o.root_tile = 16, o.keep_h2 = true;
  Solver s(*a, o);
  s.build();
  s.factor();
  const Local b = s.scatter(rhs(a->size(), 2)), x = s.solve(b);
  s.apply(b);
  s.sampled_residual(x, b, 50);
  const int n = 200;
  Mat f = Mat::identity(n), left(n, 2000), right(2000, n);
  std::vector<int> p;
  lu(f, p);
  lu_left_lower(f, p, left), lu_right_upper(f, right);
  const Mat h = pack_herm(f);
  mul(f, f), sum_herm(n, {&h});
  std::vector<std::pair<const char*, int>> loops = {
      {"gemm", 1}, {"sum_herm", 1}, {"lu_left_lower", 1}, {"lu_right_upper", 1},
      {"build_tree", 1}, {"for_runs", 1},
      {"Exchange::receive", 1}, {"stack_children", 1}, {"split_to_children", 1},
      {"fill_near", 1}, {"couplings", 1}, {"scaling_step", 1}, {"equilibrate", 2}, {"diagonal_blocks", 1},
      {"spread_points", 1}, {"sample_tiles", 2}, {"id_level", 1},
      {"basis_grams", 1}, {"grams_at_owners", 1}, {"unpack", 1}, {"remote_terms", 1}, {"parent_terms", 1},
      {"weights", 1}, {"truncate", 1}, {"project_couplings", 1},
      {"up_sweep", 1}, {"far_products", 1}, {"down_sweep", 1}, {"add_near", 1},
      {"take_bases", 1}, {"form_grams", 1}, {"extend_and_pivot", 2}, {"eliminate_box", 1}, {"form_panels", 1},
      {"find_panels", 1}, {"schur_update", 1}, {"update_row", 1}, {"assemble_parents", 1}, {"send_child_blocks", 1},
      {"assemble_root", 2}, {"RootLu::factor", 1},
      {"form_products", 1}, {"subtract_products", 1}, {"Rss::forward", 1}, {"Rss::backward", 2},
      {"sampled_residual", 1}};
#ifdef PEAKH2_WITH_PEAKMOM
  const RwgKernel r(icosphere(5, {1, 1, 1}), 2, 0.5);
  r.far_field(r.plane_wave({1, 0, 0}, {0, 0, 1}), {1, 0, 0}, {0, 0, 1});
  loops.insert(loops.end(), {{"moments", 1}, {"plane_wave", 1}, {"far_field", 1}});
#endif
  for (const auto& [function, count] : loops)
    if (const int n = noted(function); n < count)
      check::fail(function, 0, std::to_string(n) + " parallel loops, not " + std::to_string(count));
}
