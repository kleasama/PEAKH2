// Ownership map and the one exchange primitive of the solver.
#pragma once
#include <mpi.h>
#include <omp.h>

#include <cstdint>
#include <functional>
#include <stdexcept>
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

using BlockMap = std::unordered_map<std::uint64_t, Mat>;
// Block k of the map.  A missing block is a fault of the program: std::logic_error with kind, x and y.
const Mat& at(const BlockMap& m, std::uint64_t k);
Mat& at(BlockMap& m, std::uint64_t k);
// 1 task of a parallel loop: it fills the block (x, y).
struct BlockTask {
  int x, y;
  Mat* out;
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
// receives); own copies are dropped.  run() sends the blocks and clears the set.  (alg:exchange)
class Exchange {
 public:
  using Get = std::function<const Mat&(std::uint64_t)>;
  explicit Exchange(MPI_Comm c);
  void add(std::uint64_t k, int src, int dst);
  // The blocks go into `into` after the end of all sends.  So `into` can be the map of the sources.
  void run(const Get& get, BlockMap& into, CommStats& st) { run(get, into, st, nullptr); }
  void run(const BlockMap& from, BlockMap& into, CommStats& st);
  void run(BlockMap&& from, BlockMap& into, CommStats& st);  // frees the sources, the packed ones before the receive

 private:
  struct Message {
    int to;
    Mat packed;  // 1 header (rows, cols) for each block, then the small blocks
    std::vector<const Mat*> large;
  };
  void run(const Get& get, BlockMap& into, CommStats& st, BlockMap* spent);
  std::vector<Message> messages(const Get& get) const;
  void receive(std::size_t begin, std::size_t end, std::vector<Mat>& block, std::vector<MPI_Request>& open) const;

  MPI_Comm comm_;
  int rank_ = 0, size_ = 1;
  std::vector<std::pair<int, std::uint64_t>> out_, in_;  // {other process, key}
};

Mat pack_ints(const std::vector<int>& v);
std::vector<int> unpack_ints(const Mat& m);

// True if all processes give the same value.  All processes get the same answer.
bool equal_on_all(MPI_Comm c, std::uint64_t v);
// Element-wise maximum over the processes: shares per-node integers (unset entries are -1 or 0).
void share_max(MPI_Comm c, std::vector<int>& v);
// Sum and broadcast of a block of any size, `chunk` entries per call (MPI counts are 32-bit); broadcast of a vector
// with equal size on all processes.
void share_sum(MPI_Comm c, Mat& m, std::int64_t chunk = 1 << 28);
void share_from(MPI_Comm c, int root, Mat& m, std::int64_t chunk = 1 << 28);
void share_from(MPI_Comm c, int root, std::vector<double>& v, std::int64_t chunk = 1 << 28);

}  // namespace ph2
