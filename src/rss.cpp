// Solve with the factors of the RS-S LU.  (alg:solve)
#include "rss.hpp"

#include <algorithm>
#include <utility>

namespace ph2 {

// The state of 1 solve.
template <Precision T>
struct Rss<T>::Sweep {
  const int cols;  // right-hand sides
  // [box], at home, s also at the home of the parent.  s: right-hand side of the active part, after the unknowns of the
  // box only the skeleton part; backward: solution of the skeleton part.  y: redundant part.  x: solution, active part.
  std::vector<Matrix<T>> s, y, x;
  // Of 1 sweep:
  bool back = false;
  std::vector<std::size_t> next;  // [box]: its first step that is not complete
  std::vector<int> solved;        // [box]: the task of its unknowns if there is 1 process, else -1
  BlockMap<T> received, products;    // from other processes, for 1 colour: vectors, key (Vec, q); key (Aux, p, q)

  // The vector of box q of a colour, and the boxes of a colour.
  const Matrix<T>& vector(int colour, int q) const {
    const auto it = received.find(key(Kind::Vec, q));
    return it != received.end() ? it->second : (!back ? y : colour < 0 ? s : x)[q];
  }
  const std::vector<int>& boxes(const Level& lv, int colour) const {
    return lv.colours[back ? lv.colours.size() - 1 - colour : colour];
  }
};

template <Precision T> Rss<T>::Rss(Context& c, H2<T>& h) : c_(c), f_(factorise(c, h)), colour_(c.tree.nodes()) {
  steps_.fill(std::vector<std::vector<Step>>(c.tree.nodes()));
  for (const Level& lv : f_.levels) {
    const int colours = int(lv.colours.size());
    for (int i = 0; i < colours; i++)
      for (int p : lv.colours[i]) colour_[p] = i;
    for (int p : c.homes(lv.level))
      for (bool back : {false, true}) {
        std::vector<Step>& steps = steps_[back][p];
        for (int q : c.lists.near[p]) {
          const int colour = !back ? colour_[q] : colour_[q] < colour_[p] ? -1 : colours - 1 - colour_[q];
          const BlockMap<T>& blocks = back ? lv.h : lv.g;
          const auto it = blocks.find(key(back ? Kind::H : Kind::G, p, q));
          steps.push_back({q, colour, it == blocks.end() ? nullptr : &it->second});
        }
        std::stable_sort(steps.begin(), steps.end(), [](const Step& a, const Step& b) { return a.colour < b.colour; });
      }
  }
}

template <Precision T> void Rss<T>::solve(Matrix<T>& b) const {
  const Tree& t = c_.tree;
  const int off = c_.local_range().first;
  const auto leaves = c_.homes(t.depth);
  const std::vector<Matrix<T>> none(t.nodes());
  Sweep w{b.cols(), none, none, none, false, {}, {}, {}, {}};
  pfor_each(leaves, [&](int p) { w.s[p] = b.block(t.beg[p] - off, 0, t.size(p), b.cols()); });
  sweep(w);
  solve_root(w);
  w.back = true;
  sweep(w);
  const std::vector<Matrix<T>>& x = f_.levels.empty() ? w.s : w.x;  // without levels the root is the whole matrix
  pfor_each(leaves, [&](int p) { b.set(t.beg[p] - off, 0, x[p]); });
}

// Forward: from the leaf level to the root, colours in ascending order.  Backward: the reverse order.
// 1 process: a task for each box up to its unknowns; forward a second one for the other products.  (sec:solvetasks)
template <Precision T> void Rss<T>::sweep(Sweep& w) const {
  struct Task {
    int box, colour;
    std::array<int, 2> before;  // these tasks end before it starts
  };
  std::vector<Task> tasks;
  const auto add = [&](const Task& t) {
    tasks.push_back(t);
    return int(tasks.size()) - 1;
  };
  std::vector<int> last(2 * c_.tree.nodes(), -1);  // [box]: forward: its second task
  w.next.assign(c_.tree.nodes(), 0);
  w.solved.assign(c_.tree.nodes(), -1);
  const int levels = int(f_.levels.size());
  for (int l = 0; l < levels; l++) {
    const Level& lv = f_.levels[w.back ? levels - 1 - l : l];
    const int colours = int(lv.colours.size());
    if (c_.procs > 1) {
      sweep_level(w, lv);
      continue;
    }
    for (int i = 0; i < colours; i++)
      for (int p : w.boxes(lv, i))
        w.solved[p] = w.back ? add({p, i - 1, {w.solved[p / 2], -1}}) : add({p, i - 1, {last[2 * p], last[2 * p + 1]}});
    if (w.back) continue;
    for (int p : c_.homes(lv.level)) last[p] = add({p, colours, {w.solved[p], -1}});
  }
  pfor_in_order(int(tasks.size()), [&](int i, const Wait& wait) {
    for (int j : tasks[i].before) wait(j);
    advance(w, tasks[i].box, tasks[i].colour, wait);
  });
}

// Several processes: after each colour all boxes subtract its products, because the other processes wait for them.
template <Precision T> void Rss<T>::sweep_level(Sweep& w, const Level& lv) const {
  const auto boxes = c_.homes(lv.level);
  const bool leaves = lv.level == c_.tree.depth;
  if (!w.back && !leaves) send_children(c_, lv.level, true, w.s);
  for (int i = -1; i < int(lv.colours.size()); i++) {
    send_products(w, lv, i);
    pfor_each(boxes, [&](int p) { advance(w, p, i, [](int) {}); });
  }
  if (w.back && !leaves) send_children(c_, lv.level, false, w.s);
}

// The next steps of box p: the products with the vectors up to this colour, and its unknowns if its colour is the next
// one.  Forward: s(p) -= G(p, q) y(q).  Backward: y(p) -= H(p, q) v(q), v: s or x.
template <Precision T> void Rss<T>::advance(Sweep& w, int p, int colour, const Wait& wait) const {
  const std::vector<Step>& steps = steps_[w.back][p];
  std::size_t& i = w.next[p];
  if (!w.back && i == 0 && w.s[p].empty() && 2 * p < c_.tree.nodes()) w.s[p] = vcat(w.s[2 * p], w.s[2 * p + 1]);
  Matrix<T> product;
  for (; i < steps.size() && steps[i].colour <= colour + (steps[i].q == p); i++) {
    const auto& [q, of, block] = steps[i];
    if (q == p) {
      solve_box(w, p);
      continue;
    }
    Matrix<T>& target = (w.back ? w.y : w.s)[p];
    if (block) {
      wait(w.solved[of < 0 ? q / 2 : q]);
      if (product.empty() || product.rows() != target.rows()) product = Matrix<T>(target.rows(), w.cols);
      gemm('N', 'N', 1.0, *block, w.vector(of, q), 0.0, product);
    } else {
      product = std::move(at(w.products, key(Kind::Aux, p, q)));
    }
    for (std::int64_t e = 0; e < target.size(); e++) target.data()[e] -= product.data()[e];
  }
}

// Forward: y = T^r s, s <- U^* s - G_S y.  Backward: y <- y - H_S s, x = V s + T^c y.  (eq:forward, eq:backward-sweep)
template <Precision T> void Rss<T>::solve_box(Sweep& w, int p) const {
  const Pivot<T>& f = f_.pivot[p];
  Matrix<T> &s = w.s[p], &y = w.y[p], &x = w.x[p];
  if (!w.back) {
    y = mul(f.tr, s);
    s = mul(f.us, s, 'C');
    gemm('N', 'N', -1.0, f.gs, y, 1.0, s);
    return;
  }
  gemm('N', 'N', -1.0, f.hs, s, 1.0, y);
  x = mul(f.vs, s);
  gemm('N', 'N', 1.0, f.tc, y, 1.0, x);
  y = Matrix<T>();
  if (2 * p >= c_.tree.nodes()) return;
  const int k = f_.kept[2 * p];
  w.s[2 * p] = x.block(0, 0, k, w.cols);
  w.s[2 * p + 1] = x.block(k, 0, x.rows() - k, w.cols);
}

// Messages for the products B(q, p) v(p) of a colour, B: G or H: v(p) goes to the owner of B, and the product to
// home(q) if this is another process.
template <Precision T> void Rss<T>::send_products(Sweep& w, const Level& lv, int colour) const {
  const Owner& o = c_.owner;
  Exchange segments(c_.comm), products(c_.comm);
  BlockMap<T> sent;
  std::vector<BlockTask<T>> tasks;
  const auto add = [&](const std::vector<int>& boxes) {
    for (int p : boxes)
      for (int q : c_.lists.near[p]) {
        if (q == p || (w.back && (colour_[p] < colour_[q]) != (colour < 0))) continue;
        const int own = o.own(q, p);
        const auto k = key(Kind::Aux, q, p);
        segments.add(key(Kind::Vec, p), o.home(p), own);
        products.add(k, own, o.home(q));
        if (own == c_.rank && !c_.mine(q)) tasks.push_back({q, p, &sent[k]});
      }
  };
  if (colour >= 0) add(w.boxes(lv, colour));
  else if (w.back) for (const auto& boxes : lv.colours) add(boxes);
  w.received.clear(), w.products.clear();
  const auto get = [&](std::uint64_t k) -> const Matrix<T>& { return w.vector(colour, x_of(k)); };
  segments.run(get, w.received, c_.st.c_solve);
  pfor_each(tasks, [&](const BlockTask<T>& t) {
    *t.out = mul(at(w.back ? lv.h : lv.g, key(w.back ? Kind::H : Kind::G, t.x, t.y)), w.vector(colour, t.y));
  });
  products.run(std::move(sent), w.products, c_.st.c_solve);
}

// Every process holds the full root vector.
template <Precision T> void Rss<T>::solve_root(Sweep& w) const {
  const int first = c_.tree.first(f_.root_level);
  const auto boxes = c_.homes(f_.root_level);
  Matrix<T> z(f_.root->size(), w.cols);
  for (int p : boxes) z.set(f_.root_begin[p - first], 0, w.s[p]);
  share_sum(c_.comm, z);
  f_.root->solve(z, c_.st.c_solve);
  for (int p : boxes) w.s[p] = z.block(f_.root_begin[p - first], 0, f_.kept[p], w.cols);
}

template class Rss<float>;
template class Rss<double>;

}  // namespace ph2
