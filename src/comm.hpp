// Ownership map and the one exchange primitive of the solver.
#pragma once
#include <mpi.h>
#include <omp.h>

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "dense.hpp"
#include "tree.hpp"

namespace ph2 {

// Owner of box rows and blocks.  Level >= cut: the process of the cut-level ancestor of the row box.
// Level < cut: the blocks of row x go round robin to the processes below x (its group).  (eq:cut, eq:own)
struct Owner {
  int cut = 0;
  std::vector<int> cut_rank;  // process of each cut-level box, ascending
  int own(int x, int y) const;
  int home(int x) const { return own(x, x); }
  std::pair<int, int> group(int x) const;  // first and last process
  bool in_group(int rank, int x) const;
};
Owner build_owner(const Tree& t, const Lists& l, int procs);

enum class Kind : std::uint64_t {
  Near, Fill, Coup, GramR, GramC, Tr, Us, Gs, Tc, Vs, Hs, G, H, SkelR, SkelC, Chunk, WorkR, WorkC, Vec, Aux
};
// Key of block (x, y): kind (6 bits), x, y (29 bits each); and its parts.  (eq:key, tab:kinds)
std::uint64_t key(Kind k, int x, int y = 0);
inline Kind kind_of(std::uint64_t k) { return Kind(k >> 58); }
inline int x_of(std::uint64_t k) { return int(k >> 29 & 0x1fffffff); }
inline int y_of(std::uint64_t k) { return int(k & 0x1fffffff); }

template <Precision T> using BlockMap = std::unordered_map<std::uint64_t, Matrix<T>>;
// Block k of the map.  A missing block is a fault of the program: std::logic_error with kind, x and y.
template <Precision T> const Matrix<T>& at(const BlockMap<T>& m, std::uint64_t k);
template <Precision T> Matrix<T>& at(BlockMap<T>& m, std::uint64_t k);
// 1 task of a parallel loop: it fills the block (x, y).
template <Precision T>
struct BlockTask {
  int x, y;
  Matrix<T>* out;
};

// Error that every process of the communicator throws.
struct CollectiveError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Runs f.  An error on 1 of several processes prints a message and ends the job, because the others wait for
// the messages of this one.  CollectiveError, and any error on 1 process, goes to the caller.
void guarded(MPI_Comm c, const std::function<void()>& f);
// Runs f, a function without MPI calls.  An error on 1 process is an error on all: the others throw CollectiveError
// with the text of this error.
void together(MPI_Comm c, const std::function<void()>& f);

struct CommStats {
  std::int64_t bytes = 0, messages = 0;  // 1 message for each destination of an exchange, 1 for a broadcast
  double seconds = 0;
};
// Adds the time of its scope to a counter.  In a task of a parallel region: 1/t of it, so that the tasks of t threads
// add up to about the time of the step.
struct Timer {
  double& sum;
  double start = omp_get_wtime();
  ~Timer() {
    const double part = (omp_get_wtime() - start) / omp_get_num_threads();
#pragma omp atomic
    sum += part;
  }
};

// A set of block copies.  Each process adds the same items (or at least all items it sends or
// receives); own copies are dropped.  run() sends the blocks and clears the set.  The map of the results sets the
// precision of the message.  (alg:exchange)
class Exchange {
 public:
  template <Precision T> using Get = std::function<const Matrix<T>&(std::uint64_t)>;
  explicit Exchange(MPI_Comm c);
  void add(std::uint64_t k, int src, int dst);
  // The blocks go into `into` after the end of all sends.  So `into` can be the map of the sources.
  template <Precision T>
  void run(const std::type_identity_t<Get<T>>& get, BlockMap<T>& into, CommStats& st) {
    run<T>(get, into, st, nullptr);
  }
  template <Precision T> void run(const BlockMap<T>& from, BlockMap<T>& into, CommStats& st) {
    run<T>([&](std::uint64_t k) -> const Matrix<T>& { return at(from, k); }, into, st, nullptr);
  }
  // Frees the sources, the packed ones before the receive.
  template <Precision T> void run(BlockMap<T>&& from, BlockMap<T>& into, CommStats& st) {
    run<T>([&](std::uint64_t k) -> const Matrix<T>& { return at(from, k); }, into, st, &from);
    from.clear();
  }

 private:
  template <Precision T>
  struct Message {
    int to;
    Matrix<T> packed;  // 1 header (rows, cols) for each block, then the small blocks
    std::vector<const Matrix<T>*> large;
  };
  template <Precision T> void run(const Get<T>& get, BlockMap<T>& into, CommStats& st, BlockMap<T>* spent);
  template <Precision T> std::vector<Message<T>> messages(const Get<T>& get) const;
  template <Precision T>
  void receive(std::size_t begin, std::size_t end, std::vector<Matrix<T>>& block, std::vector<MPI_Request>& open) const;

  MPI_Comm comm_;
  int rank_ = 0, size_ = 1;
  std::vector<std::pair<int, std::uint64_t>> out_, in_;  // {other process, key}
};

// An integer as 1 entry.  A float holds only 24 bits, so each part gets 16 of the 32 bits.
template <Precision T> std::complex<T> int_entry(int v) { return {T(v >> 16), T(v & 0xffff)}; }
template <Precision T> int to_int(std::complex<T> v) { return int(v.real()) * 65536 + int(v.imag()); }
template <Precision T> Matrix<T> pack_ints(const std::vector<int>& v);
template <Precision T> std::vector<int> unpack_ints(const Matrix<T>& m);

// True if all processes give the same value.  All processes get the same answer.
bool equal_on_all(MPI_Comm c, std::uint64_t v);
// Element-wise maximum over the processes: shares per-node integers (unset entries are -1 or 0).
void share_max(MPI_Comm c, std::vector<int>& v);
// Sum and broadcast of a block of any size, `chunk` entries per call (MPI counts are 32-bit); broadcast of a vector
// with equal size on all processes.
template <Precision T> void share_sum(MPI_Comm c, Matrix<T>& m, std::int64_t chunk = 1 << 28);
template <Precision T> void share_from(MPI_Comm c, int root, Matrix<T>& m, std::int64_t chunk = 1 << 28);
void share_from(MPI_Comm c, int root, std::vector<double>& v, std::int64_t chunk = 1 << 28);

}  // namespace ph2
