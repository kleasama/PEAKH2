// Block partition of the H2-matrix as TikZ macros (docs/fig/blocks.tex): \nearblk{row}{col}{rows}{cols} for
// each leaf near block, \farblk{row}{col}{rows}{cols}{rank} for each far block; positions in tree order.
#include <algorithm>
#include <cstdio>

#include "cases.hpp"
#include "solver.hpp"

int main(int argc, char** argv) {
  int level = 0;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &level);
  {
    const auto a = bench::make_kernel({"ellipsoid", 1000, 5});
    ph2::Options o;
    o.eps = 1e-4;
    o.nleaf = 50;
    o.eta = 2;
    ph2::Solver s(*a, o, MPI_COMM_SELF);
    s.build();
    const ph2::Tree& t = s.context().tree;
    const ph2::Lists& l = s.context().lists;
    std::printf("%% build/release/ph2_blocks > docs/fig/blocks.tex\n");
    for (int x = 1; x < t.nodes(); x++) {
      for (int y : l.far[x])
        std::printf("\\farblk{%d}{%d}{%d}{%d}{%d}\n", t.beg[x], t.beg[y], t.size(x), t.size(y),
                    std::min(s.h2().rank[ph2::kRow][x], s.h2().rank[ph2::kCol][y]));
      if (x < t.first(t.depth)) continue;
      for (int y : l.near[x])
        std::printf("\\nearblk{%d}{%d}{%d}{%d}\n", t.beg[x], t.beg[y], t.size(x), t.size(y));
    }
  }
  MPI_Finalize();
}
