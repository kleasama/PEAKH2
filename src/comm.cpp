#include "comm.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <numeric>
#include <string>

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
  o.procs = procs;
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
constexpr const char* kKindName[] = {"Near", "Fill", "Coup", "GramR", "GramC", "Tr", "Us", "Gs", "Tc", "Vs",
                                     "Hs", "G", "H", "SkelU", "SkelV", "Chunk", "WorkU", "WorkV", "Vec", "Aux"};
static_assert(std::size(kKindName) == std::size_t(Kind::Aux) + 1);
}  // namespace

const Mat& at(const BlockMap& m, std::uint64_t k) {
  const auto it = m.find(k);
  if (it == m.end())
    throw std::logic_error(std::string("block ") + kKindName[int(kind_of(k))] + " (" + std::to_string(x_of(k)) + ", " +
                           std::to_string(y_of(k)) + ") is missing");
  return it->second;
}
Mat& at(BlockMap& m, std::uint64_t k) { return const_cast<Mat&>(at(std::as_const(m), k)); }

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
  std::exception_ptr err;
  try {
    f();
  } catch (...) {
    err = std::current_exception();
  }
  int bad = err != nullptr;
  MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, c);
  if (err) std::rethrow_exception(err);
  if (bad) throw CollectiveError("error on another process");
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

void Exchange::run(const std::function<const Mat&(std::uint64_t)>& get, BlockMap& into, CommStats& st, BlockMap* spent) {
  if (size_ == 1) return;
  const double t0 = MPI_Wtime();
  for (auto* v : {&out_, &in_}) {
    std::sort(v->begin(), v->end());
    v->erase(std::unique(v->begin(), v->end()), v->end());
  }
  // Message: per block 1 header (rows, cols), then all data, both in key order.
  // All statements that can throw are before the first MPI_Isend: an active send must keep its buffer.
  std::vector<Mat> buf;
  std::vector<int> to;
  struct Copy {
    const Mat* from;
    cplx *head, *data;
  };
  std::vector<Copy> pack;
  constexpr int tag = 71;
  for (std::size_t a = 0, b; a < out_.size(); a = b) {
    std::int64_t len = 0;
    const std::size_t first = pack.size();
    for (b = a; b < out_.size() && out_[b].first == out_[a].first; b++) {
      pack.push_back({&get(out_[b].second), nullptr, nullptr});
      len += 1 + pack.back().from->size();
    }
    if (len > INT_MAX) throw std::runtime_error("Exchange: message above 2^31 - 1 entries");
    buf.emplace_back(int(len), 1, false);
    to.push_back(out_[a].first);
    cplx *h = buf.back().data(), *d = h + (b - a);
    for (std::size_t i = first; i < pack.size(); i++) {
      pack[i].head = h++, pack[i].data = d;
      d += pack[i].from->size();
    }
  }
  pfor(std::int64_t(pack.size()), [&](std::int64_t i) {
    const Mat& m = *pack[i].from;
    *pack[i].head = cplx(m.rows(), m.cols());
    if (!m.empty()) std::copy_n(m.data(), m.size(), pack[i].data);
  });
  if (spent) spent->clear();
  std::vector<MPI_Request> req(buf.size());
  for (std::size_t i = 0; i < buf.size(); i++) {
    MPI_Isend(buf[i].data(), buf[i].rows(), MPI_C_DOUBLE_COMPLEX, to[i], tag, comm_, &req[i]);
    st.messages++;
    st.bytes += buf[i].size() * std::int64_t(sizeof(cplx));
  }
  for (std::size_t a = 0, b; a < in_.size(); a = b) {
    for (b = a; b < in_.size() && in_[b].first == in_[a].first; b++) {}
    MPI_Status s;
    int len = 0;
    MPI_Probe(in_[a].first, tag, comm_, &s);
    MPI_Get_count(&s, MPI_C_DOUBLE_COMPLEX, &len);
    Mat r(len, 1, false);
    MPI_Recv(r.data(), len, MPI_C_DOUBLE_COMPLEX, in_[a].first, tag, comm_, MPI_STATUS_IGNORE);
    std::vector<std::pair<Mat*, const cplx*>> part(b - a);
    const cplx *h = r.data(), *d = h + (b - a);
    for (std::size_t i = a; i < b; i++) {
      part[i - a] = {&into[in_[i].second], d};
      d += std::int64_t(h[i - a].real()) * std::int64_t(h[i - a].imag());
    }
    pfor(std::int64_t(part.size()), [&](std::int64_t i) {
      Mat m(int(h[i].real()), int(h[i].imag()), false);
      if (!m.empty()) std::copy_n(part[i].second, m.size(), m.data());
      *part[i].first = std::move(m);
    });
  }
  MPI_Waitall(int(req.size()), req.data(), MPI_STATUSES_IGNORE);
  st.rounds++;
  st.seconds += MPI_Wtime() - t0;
  out_.clear();
  in_.clear();
}

Mat pack_ints(const std::vector<int>& v) {
  Mat m(int(v.size()), 1, false);
  for (std::size_t i = 0; i < v.size(); i++) m(int(i), 0) = double(v[i]);
  return m;
}
std::vector<int> unpack_ints(const Mat& m) {
  std::vector<int> v(m.rows());
  for (int i = 0; i < m.rows(); i++) v[i] = int(m(i, 0).real());
  return v;
}
void share_max(MPI_Comm c, std::vector<int>& v) {
  MPI_Allreduce(MPI_IN_PLACE, v.data(), int(v.size()), MPI_INT, MPI_MAX, c);
}

void share_sum(MPI_Comm c, Mat& m, std::int64_t chunk) {
  for (std::int64_t i = 0; i < m.size(); i += chunk)
    MPI_Allreduce(MPI_IN_PLACE, m.data() + i, int(2 * std::min(chunk, m.size() - i)), MPI_DOUBLE, MPI_SUM, c);
}
void share_from(MPI_Comm c, int root, Mat& m, std::int64_t chunk) {
  for (std::int64_t i = 0; i < m.size(); i += chunk)
    MPI_Bcast(m.data() + i, int(std::min(chunk, m.size() - i)), MPI_C_DOUBLE_COMPLEX, root, c);
}

}  // namespace ph2
