#include "context.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <string>

#include "threads.hpp"

namespace ph2 {

namespace {
// Hash of the data that each process makes from its own options and points, and that must be equal.  Not of the
// coordinates: their last bits can depend on the type of the CPU.  far_nearest reads them, so an equal hash does not
// prove that all messages match.
std::uint64_t input_hash(const Options& o, const Tree& t, const Lists& l) {
  std::uint64_t h = 0;
  const auto add = [&](std::uint64_t v) {
    h = (h ^ v) * 0x9e3779b97f4a7c15u;
    h ^= h >> 32;
  };
  // All fields: a new option does not compile without a name here.
  const auto& [eps, eta, nleaf, id_factor, sample, check, gap, equilibrate, guard, screen, root_tile, keep_h2,
               trace] = o;
  for (double v : {eps, eta, double(nleaf), id_factor, sample, double(check), gap, double(equilibrate), guard, screen,
                   double(root_tile), double(keep_h2), double(trace)})
    add(std::bit_cast<std::uint64_t>(v));
  for (const auto* v : {&t.perm, &t.end})
    for (int i : *v) add(std::uint64_t(i));
  for (const auto& near : l.near) {
    add(near.size());
    for (int y : near) add(std::uint64_t(y));
  }
  return h;
}
}  // namespace

Context::Context(const Kernel& k, const Options& o, MPI_Comm user) : a(k), opt(o) {
  const Timer timer{st.t_symbolic};
  MPI_Comm_size(user, &procs);
  together(user, [&] { set_up(); });
  if (!equal_on_all(user, input_hash(opt, tree, lists)))
    throw std::invalid_argument("Solver: the options or the points of the processes differ");
  MPI_Comm_dup(user, &comm);
  MPI_Comm_rank(comm, &rank);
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
  d.assign(tree.n, 1.0);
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
      if (scaled) m(i, j) *= d[rows[i]] * d[cols[j]];
    }
  return m;
}

void stack_children(Context& c, int level, std::vector<Mat>& x) {
  Exchange ex(c.comm);
  BlockMap got;
  for (int p : c.groups(level))
    for (int ch : {2 * p, 2 * p + 1}) ex.add(key(Kind::Vec, ch), c.owner.home(ch), c.owner.home(p));
  ex.run([&](std::uint64_t k) -> const Mat& { return x[x_of(k)]; }, got, c.st.c_solve);
  const auto child = [&](int ch) -> const Mat& { return c.mine(ch) ? x[ch] : at(got, key(Kind::Vec, ch)); };
  pfor_each(c.homes(level), [&](int p) { x[p] = vcat(child(2 * p), child(2 * p + 1)); });
}
void split_to_children(Context& c, int level, const std::vector<int>& rows, std::vector<Mat>& x) {
  Exchange ex(c.comm);
  BlockMap part;
  std::vector<BlockTask> tasks;  // {parent, child}
  for (int p : c.groups(level))
    for (int ch : {2 * p, 2 * p + 1}) {
      const auto k = key(Kind::Vec, ch);
      ex.add(k, c.owner.home(p), c.owner.home(ch));
      if (c.mine(p)) tasks.push_back({p, ch, &part[k]});
    }
  pfor_each(tasks, [&](const BlockTask& task) {
    const auto [p, ch, out] = task;
    *out = x[p].block(ch % 2 ? rows[2 * p] : 0, 0, rows[ch], x[p].cols());
  });
  ex.run(part, part, c.st.c_solve);
  for (int ch : c.homes(level + 1)) x[ch] = std::move(at(part, key(Kind::Vec, ch)));
}

}  // namespace ph2
