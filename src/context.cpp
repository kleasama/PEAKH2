#include "context.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ph2 {

Context::Context(const Kernel& k, const Options& o, MPI_Comm user) : a(k), opt(o) {
  const double t0 = MPI_Wtime();
  MPI_Comm_size(user, &procs);
  together(user, [&] { set_up(); });
  MPI_Comm_dup(user, &comm);
  MPI_Comm_rank(comm, &rank);
  st.t_symbolic = MPI_Wtime() - t0;
}
void Context::set_up() {
  const Options& o = opt;
  const auto need = [](bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(what);
  };
  need(o.eps > 0 && o.eps < 1, "Options: eps");
  need(o.eta > 0, "Options: eta");
  need(o.nleaf >= 1, "Options: nleaf");
  need(o.id_factor >= 1, "Options: id_factor");
  need(o.sample > 0, "Options: sample");
  need(o.check >= 0, "Options: check");
  need(o.gap >= 0, "Options: gap");
  need(o.guard >= 1e-12 && o.guard <= 1, "Options: guard");
  need(o.screen >= 0, "Options: screen");
  need(o.root_tile >= 1, "Options: root_tile");
  const auto p = a.points();
  need(std::int64_t(p.size()) == 3 * std::int64_t(a.size()), "Kernel: points() needs 3 x size() numbers");
  need(std::all_of(p.begin(), p.end(), [](double v) { return std::isfinite(v); }), "Kernel: a point is not finite");
  tree = build_tree(p, {o.nleaf, o.gap});
  need(tree.nodes() < 1 << 29, "Context: too many boxes");
  lists = build_lists(tree, o.eta);
  owner = build_owner(tree, lists, procs);
  scale.assign(tree.n, 1.0);
}
Context::~Context() {
  int over = 0;
  MPI_Finalized(&over);
  if (!over && comm != MPI_COMM_NULL) MPI_Comm_free(&comm);
}
std::vector<int> Context::homes(int level) const {
  std::vector<int> v;
  for (int x = tree.first(level); x < 2 * tree.first(level); x++)
    if (mine(x)) v.push_back(x);
  return v;
}
std::vector<int> Context::groups(int level) const {
  std::vector<int> v;
  for (int x = tree.first(level); x < 2 * tree.first(level); x++)
    if (owner.in_group(rank, x)) v.push_back(x);
  return v;
}
std::pair<int, int> Context::local_range() const {
  const auto h = homes(tree.depth);
  if (h.empty()) return {0, 0};
  return {tree.beg[h.front()], tree.end[h.back()]};
}
Mat Context::entries(const std::vector<int>& rows, const std::vector<int>& cols, bool scaled) const {
  std::vector<int> r(rows.size()), q(cols.size());
  for (std::size_t i = 0; i < r.size(); i++) r[i] = tree.perm[rows[i]];
  for (std::size_t i = 0; i < q.size(); i++) q[i] = tree.perm[cols[i]];
  Mat m(int(r.size()), int(q.size()));
  if (m.empty()) return m;
  (memory ? *memory : a).block(r, q, m);
  for (int j = 0; j < m.cols(); j++)
    for (int i = 0; i < m.rows(); i++) {
      if (!std::isfinite(m(i, j).real()) || !std::isfinite(m(i, j).imag()))
        throw std::runtime_error("entry (" + std::to_string(r[i]) + ", " + std::to_string(q[j]) + ") is not finite");
      if (scaled) m(i, j) *= scale[rows[i]] * scale[cols[j]];
    }
  return m;
}

}  // namespace ph2
