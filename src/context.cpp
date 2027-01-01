#include "context.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "threads.hpp"

namespace ph2 {

namespace {
void need(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(what);
}
void check(const Options& o) {
  need(o.eps > 0 && o.eps < 1, "Options: eps must be > 0 and < 1");
  need(o.eta > 0, "Options: eta must be > 0");
  need(o.nleaf >= 1, "Options: nleaf must be >= 1");
  need(o.id_factor >= 1, "Options: id_factor must be >= 1");
  need(o.sample > 0, "Options: sample must be > 0");
  need(o.test_columns >= 0, "Options: test_columns must be >= 0");
  need(o.gap >= 0, "Options: gap must be >= 0");
  need(o.guard >= 1e-8 && o.guard <= 1, "Options: guard must be >= 1e-8 and <= 1");
  need(o.screen >= 0, "Options: screen must be >= 0");
  need(o.root_tile >= 1, "Options: root_tile must be >= 1");
}
void check(const std::vector<double>& points, int n) {
  need(std::int64_t(points.size()) == 3 * std::int64_t(n), "Kernel: points() needs 3 x size() numbers");
  need(std::all_of(points.begin(), points.end(), [](double v) { return std::isfinite(v); }),
       "Kernel: a point is not finite");
}
// All options and the number of points.
std::vector<double> numbers(const Options& o, int n) {
  // A new option does not compile without a name here.
  const auto& [eps, eta, nleaf, id_factor, sample, test_columns, gap, equilibrate, guard, screen, root_tile, keep_h2,
               trace] = o;
  return {eps, eta, double(nleaf), id_factor, sample, double(test_columns), gap, double(equilibrate), guard, screen,
          double(root_tile), double(keep_h2), double(trace), double(n)};
}
// True if x and y differ by rounding only: at most 1e-9 of the size of the body x.  3 x n coordinates.
bool same_points(const std::vector<double>& x, const std::vector<double>& y) {
  double size = 0, most = 0;
  for (std::size_t i = 0; i < x.size(); i++) {
    size = std::max(size, std::abs(x[i] - x[i % 3]));
    most = std::max(most, std::abs(x[i] - y[i]));
  }
  return most <= 1e-9 * size;
}
// Checks the input of all processes.  Gives the points of process 0.
std::vector<double> common_points(const Kernel& a, const Options& o, MPI_Comm c) {
  std::vector<double> own, points;
  together(c, [&] {
    check(o);
    own = a.points();
    check(own, a.size());
    points = own;
  });
  // The flag of process 0 is true, so equal flags are all true.
  const auto agree = [&](bool same) {
    if (!equal_on_all(c, same))
      throw std::invalid_argument("Solver: the options or the points of the processes differ");
  };
  const auto mine = numbers(o, a.size());
  auto first = mine;
  share_from(c, 0, first);
  agree(first == mine);
  share_from(c, 0, points);
  agree(same_points(points, own));
  return points;
}
void need_finite(const Mat& m, const std::vector<int>& rows, const std::vector<int>& cols) {
  for (int j = 0; j < m.cols(); j++)
    for (int i = 0; i < m.rows(); i++)
      if (!std::isfinite(m(i, j).real()) || !std::isfinite(m(i, j).imag()))
        throw std::runtime_error("entry (" + std::to_string(rows[i]) + ", " + std::to_string(cols[j]) +
                                 ") is not finite");
}
}  // namespace

Context::Context(const Kernel& k, const Options& o, MPI_Comm user) : a(k), opt(o) {
  const Timer timer{st.t_symbolic};
  MPI_Comm_size(user, &procs);
  const auto points = common_points(a, opt, user);
  together(user, [&] {
    tree = build_tree(points, opt.nleaf, opt.gap);
    need(tree.nodes() < 1 << 29, "Context: too many boxes");
    lists = build_lists(tree, opt.eta);
    owner = build_owner(tree, lists, procs);
    d.assign(tree.n, 1.0);
  });
  MPI_Comm_dup(user, &comm);
  MPI_Comm_set_errhandler(comm, MPI_ERRORS_ARE_FATAL);  // the caller can have MPI_ERRORS_RETURN, as mpi4py does
  MPI_Comm_rank(comm, &rank);
}
Context::~Context() { MPI_Comm_free(&comm); }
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
Mat Context::entries(const std::vector<int>& rows, const std::vector<int>& cols) const {
  return std::move(entries({rows, cols}, {})[0]);
}
Mat Context::raw_entries(const std::vector<int>& rows, const std::vector<int>& cols) const {
  return std::move(raw_entries({rows, cols}, {})[0]);
}
std::array<Mat, 2> Context::entries(const Where& there, const Where& back) const {
  std::array<Mat, 2> z = raw_entries(there, back);
  for (const auto& [w, m] : {std::pair(&there, &z[0]), std::pair(&back, &z[1])})
    for (int j = 0; j < m->cols(); j++)
      for (int i = 0; i < m->rows(); i++) (*m)(i, j) *= d[w->rows[i]] * d[w->cols[j]];
  return z;
}
std::array<Mat, 2> Context::raw_entries(const Where& there, const Where& back) const {
  const auto dofs = [&](std::vector<int> v) {
    for (int& i : v) i = tree.perm[i];
    return v;
  };
  const Where r{dofs(there.rows), dofs(there.cols)}, q{dofs(back.rows), dofs(back.cols)};
  std::array<Mat, 2> z = {Mat(int(r.rows.size()), int(r.cols.size())), Mat(int(q.rows.size()), int(q.cols.size()))};
  if (z[0].empty() && z[1].empty()) return z;
  (memory ? *memory : a).both({r.rows, r.cols, z[0]}, {q.rows, q.cols, z[1]});
  need_finite(z[0], r.rows, r.cols), need_finite(z[1], q.rows, q.cols);
  return z;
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
  for (int p : c.homes(level)) x[p] = Mat();
  ex.run(part, part, c.st.c_solve);
  for (int ch : c.homes(level + 1)) x[ch] = std::move(at(part, key(Kind::Vec, ch)));
}

}  // namespace ph2
