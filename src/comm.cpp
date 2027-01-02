#include "comm.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <numeric>
#include <string>

#include "threads.hpp"

namespace ph2 {

std::pair<int, int> Owner::group(int x) const {
  const int l = level_of(x);
  if (l >= cut) {
    const int r = cut_rank[(x >> (l - cut)) - (1 << cut)];
    return {r, r};
  }
  const int s = cut - l, a = (x << s) - (1 << cut), b = ((x + 1) << s) - 1 - (1 << cut);
  return {cut_rank[a], cut_rank[b]};
}
int Owner::own(int x, int y) const {
  const auto [a, b] = group(x);
  return a + y % (b - a + 1);
}
bool Owner::in_group(int rank, int x) const {
  const auto [a, b] = group(x);
  return a <= rank && rank <= b;
}

Owner build_owner(const Tree& t, const Lists& l, int procs) {
  Owner o;
  if (procs > 1) {
    while ((1 << o.cut) < procs) o.cut++;
    o.cut = std::min(t.depth, o.cut + 2);
  }
  const int nb = 1 << o.cut, f = t.first(t.depth);
  std::vector<double> w(nb, 0.0);
  for (int x = f; x < 2 * f; x++)
    for (int y : l.near[x]) w[(x - f) >> (t.depth - o.cut)] += double(t.size(x)) * t.size(y);
  const double mean = std::accumulate(w.begin(), w.end(), 0.0) / nb;
  for (double& v : w) v += mean;  // far field and LU: almost equal for all boxes  (eq:cutweight)
  // Contiguous runs with the smallest maximum weight (bisection on the bottleneck).  (sec:ownership)
  const auto runs = [&](double cap) {
    std::vector<int> r(nb);
    double s = 0;
    int p = 0;
    for (int i = 0; i < nb; i++) {
      const bool must = nb - i <= procs - 1 - p;  // keep 1 box for each later process
      if (i > 0 && (s + w[i] > cap || must)) p++, s = 0;
      s += w[i];
      r[i] = p;
    }
    return r;
  };
  double lo = *std::max_element(w.begin(), w.end()), hi = std::accumulate(w.begin(), w.end(), 0.0);
  for (int it = 0; it < 60; it++) {
    const double mid = 0.5 * (lo + hi);
    (runs(mid).back() < procs ? hi : lo) = mid;
  }
  o.cut_rank = runs(hi);
  return o;
}

std::uint64_t key(Kind k, int x, int y) {
  return std::uint64_t(k) << 58 | std::uint64_t(x) << 29 | std::uint64_t(y);
}

namespace {
constexpr int kTag = 71;  // of all messages of Exchange
constexpr std::int64_t kLarge = 1 << 12;  // entries (64 or 32 KB): from this size a block travels alone, without a copy
template <class T> bool large(const Matrix<T>& m) { return m.size() >= kLarge; }
template <class T>
MPI_Datatype entry_type() { return std::same_as<T, double> ? MPI_C_DOUBLE_COMPLEX : MPI_C_FLOAT_COMPLEX; }
constexpr const char* kKindName[] = {"Near", "Fill", "Coup", "GramR", "GramC", "Tr", "Us", "Gs", "Tc", "Vs",
                                     "Hs", "G", "H", "SkelR", "SkelC", "Chunk", "WorkR", "WorkC", "Vec", "Aux"};
static_assert(std::size(kKindName) == std::size_t(Kind::Aux) + 1);
}  // namespace

template <Precision T> const Matrix<T>& at(const BlockMap<T>& m, std::uint64_t k) {
  const auto it = m.find(k);
  if (it == m.end())
    throw std::logic_error(std::string("block ") + kKindName[int(kind_of(k))] + " (" + std::to_string(x_of(k)) + ", " +
                           std::to_string(y_of(k)) + ") is missing");
  return it->second;
}
template <Precision T> Matrix<T>& at(BlockMap<T>& m, std::uint64_t k) {
  return const_cast<Matrix<T>&>(at(std::as_const(m), k));
}

void guarded(MPI_Comm c, const std::function<void()>& f) {
  int procs, rank;
  MPI_Comm_size(c, &procs);
  MPI_Comm_rank(c, &rank);
  const auto end = [&](const char* what) {
    std::fprintf(stderr, "peakh2: process %d: %s\n", rank, what);
    std::fflush(stderr);
    MPI_Abort(c, 1);
  };
  try {
    f();
  } catch (const CollectiveError&) {
    throw;
  } catch (const std::exception& e) {
    if (procs == 1) throw;
    end(e.what());
  } catch (...) {
    if (procs == 1) throw;
    end("unknown error");
  }
}

void together(MPI_Comm c, const std::function<void()>& f) {
  int rank;
  MPI_Comm_rank(c, &rank);
  std::exception_ptr err;
  char text[256] = "unknown error";
  try {
    f();
  } catch (const std::exception& e) {
    err = std::current_exception();
    std::snprintf(text, sizeof text, "%s", e.what());
  } catch (...) {
    err = std::current_exception();
  }
  int bad = err ? rank : -1;  // the last process with an error
  MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, c);
  if (bad < 0) return;
  MPI_Bcast(text, sizeof text, MPI_CHAR, bad, c);
  if (err) std::rethrow_exception(err);
  throw CollectiveError("process " + std::to_string(bad) + ": " + text);
}

Exchange::Exchange(MPI_Comm c) : comm_(c) {
  MPI_Comm_rank(c, &rank_);
  MPI_Comm_size(c, &size_);
}
void Exchange::add(std::uint64_t k, int src, int dst) {
  if (src == dst) return;
  if (src == rank_) out_.emplace_back(dst, k);
  if (dst == rank_) in_.emplace_back(src, k);
}

// 1 message for each destination, its blocks in key order.
template <Precision T> std::vector<Exchange::Message<T>> Exchange::messages(const Get<T>& get) const {
  std::vector<Message<T>> all;
  for (std::size_t a = 0, b; a < out_.size(); a = b) {
    Message<T>& m = all.emplace_back(Message<T>{out_[a].first, {}, {}});
    std::vector<const Matrix<T>*> blocks;
    std::int64_t len = 0, longest = 0;
    for (b = a; b < out_.size() && out_[b].first == m.to; b++) {
      const Matrix<T>& x = *blocks.emplace_back(&get(out_[b].second));
      len += 1 + (large(x) ? 0 : x.size());
      longest = std::max(longest, x.size());
    }
    if (std::max(len, longest) > INT_MAX) throw std::runtime_error("Exchange: message above 2^31 - 1 entries");
    m.packed = Matrix<T>(int(len), 1, false);
    std::complex<T> *head = m.packed.data(), *data = head + blocks.size();
    for (const Matrix<T>* x : blocks) {
      *head++ = {T(x->rows()), T(x->cols())};  // exact in single below 2^24
      if (large(*x)) m.large.push_back(x);
      else data = std::copy_n(x->data(), x->size(), data);
    }
  }
  return all;
}

// Receives the items in_[begin .. end - 1], which are all from 1 process, to block[begin .. end - 1].  The large blocks
// arrive with `open`.  A length that is not the sum of the headers shows that the sender has other items.
template <Precision T>
void Exchange::receive(std::size_t begin, std::size_t end, std::vector<Matrix<T>>& block,
                       std::vector<MPI_Request>& open) const {
  const int from = in_[begin].first;
  MPI_Status s;
  int len = 0;
  MPI_Probe(from, kTag, comm_, &s);
  MPI_Get_count(&s, entry_type<T>(), &len);
  Matrix<T> packed(len, 1, false);
  MPI_Recv(packed.data(), len, entry_type<T>(), from, kTag, comm_, MPI_STATUS_IGNORE);
  std::vector<const std::complex<T>*> data(end - begin);
  const std::complex<T>* head = packed.data();
  std::int64_t used = std::int64_t(data.size());  // the headers, then the small blocks
  for (std::size_t i = 0; i < data.size() && used <= len; i++) {
    const std::int64_t size = std::int64_t(head[i].real()) * std::int64_t(head[i].imag());
    data[i] = head + used;
    if (size < kLarge) used += size;
  }
  if (used != len)
    throw std::runtime_error("Exchange: process " + std::to_string(from) + " sent other blocks than expected");
  pfor(std::int64_t(data.size()), [&](std::int64_t i) {
    Matrix<T> m(int(head[i].real()), int(head[i].imag()), false);
    if (!large(m)) std::copy_n(data[i], m.size(), m.data());
    block[begin + i] = std::move(m);
  });
  for (std::size_t i = begin; i < end; i++)
    if (Matrix<T>& m = block[i]; large(m))
      MPI_Irecv(m.data(), int(m.size()), entry_type<T>(), from, kTag, comm_, &open.emplace_back());
}

// MPI keeps the order of the messages from 1 process, both sides have the same sorted items, and each receive names
// its source.  So 1 tag is sufficient, also if the sender is already in its next exchange.
template <Precision T>
void Exchange::run(const Get<T>& get, BlockMap<T>& into, CommStats& st, BlockMap<T>* spent) {
  if (size_ == 1) return;
  const Timer timer{st.seconds};
  for (auto* v : {&out_, &in_}) {
    std::sort(v->begin(), v->end());
    v->erase(std::unique(v->begin(), v->end()), v->end());
  }
  // The errors of the sender are in messages(), before the first MPI_Isend: an active send must keep its blocks.
  const std::vector<Message<T>> sent = messages<T>(get);
  if (spent) std::erase_if(*spent, [](const auto& block) { return !large(block.second); });
  std::vector<MPI_Request> open;
  for (const Message<T>& m : sent) {
    const auto send = [&](const Matrix<T>& x) {
      MPI_Isend(x.data(), int(x.size()), entry_type<T>(), m.to, kTag, comm_, &open.emplace_back());
      st.bytes += x.size() * std::int64_t(sizeof(std::complex<T>));
    };
    send(m.packed);
    for (const Matrix<T>* x : m.large) send(*x);
    st.messages++;
  }
  std::vector<Matrix<T>> block(in_.size());
  for (std::size_t a = 0, b; a < in_.size(); a = b) {
    for (b = a; b < in_.size() && in_[b].first == in_[a].first; b++) {}
    receive(a, b, block, open);
  }
  MPI_Waitall(int(open.size()), open.data(), MPI_STATUSES_IGNORE);
  for (std::size_t i = 0; i < in_.size(); i++) into[in_[i].second] = std::move(block[i]);
  out_.clear();
  in_.clear();
}
template <Precision T> Matrix<T> pack_ints(const std::vector<int>& v) {
  Matrix<T> m(int(v.size()), 1, false);
  for (std::size_t i = 0; i < v.size(); i++) m(int(i), 0) = int_entry<T>(v[i]);
  return m;
}
template <Precision T> std::vector<int> unpack_ints(const Matrix<T>& m) {
  std::vector<int> v(m.rows());
  for (int i = 0; i < m.rows(); i++) v[i] = to_int(m(i, 0));
  return v;
}
bool equal_on_all(MPI_Comm c, std::uint64_t v) {
  std::uint64_t largest[2] = {v, ~v};  // the largest ~v is ~ of the smallest v
  MPI_Allreduce(MPI_IN_PLACE, largest, 2, MPI_UINT64_T, MPI_MAX, c);
  return largest[0] == ~largest[1];
}
void share_max(MPI_Comm c, std::vector<int>& v) {
  MPI_Allreduce(MPI_IN_PLACE, v.data(), int(v.size()), MPI_INT, MPI_MAX, c);
}

template <Precision T> void share_sum(MPI_Comm c, Matrix<T>& m, std::int64_t chunk) {
  for (std::int64_t i = 0; i < m.size(); i += chunk)
    MPI_Allreduce(MPI_IN_PLACE, m.data() + i, int(std::min(chunk, m.size() - i)), entry_type<T>(), MPI_SUM, c);
}
template <Precision T> void share_from(MPI_Comm c, int root, Matrix<T>& m, std::int64_t chunk) {
  for (std::int64_t i = 0; i < m.size(); i += chunk)
    MPI_Bcast(m.data() + i, int(std::min(chunk, m.size() - i)), entry_type<T>(), root, c);
}
void share_from(MPI_Comm c, int root, std::vector<double>& v, std::int64_t chunk) {
  const auto n = std::int64_t(v.size());
  for (std::int64_t i = 0; i < n; i += chunk)
    MPI_Bcast(v.data() + i, int(std::min(chunk, n - i)), MPI_DOUBLE, root, c);
}

#define PH2_INSTANTIATE(T)                                                             \
  template const Matrix<T>& at(const BlockMap<T>&, std::uint64_t);                     \
  template Matrix<T>& at(BlockMap<T>&, std::uint64_t);                                 \
  template void Exchange::run(const Get<T>&, BlockMap<T>&, CommStats&, BlockMap<T>*);  \
  template Matrix<T> pack_ints(const std::vector<int>&);                               \
  template std::vector<int> unpack_ints(const Matrix<T>&);                             \
  template void share_sum(MPI_Comm, Matrix<T>&, std::int64_t);                         \
  template void share_from(MPI_Comm, int, Matrix<T>&, std::int64_t);
PH2_INSTANTIATE(float)
PH2_INSTANTIATE(double)

}  // namespace ph2
